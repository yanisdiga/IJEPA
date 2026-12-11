# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
#

import argparse
import random
import copy
import logging
import os
import sys
import yaml

import numpy as np

import torch
import torch.multiprocessing as mp
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.datasets.cifar10 import CIFAR10HFDataset
from src.helper import (
    load_checkpoint,
    init_model,
    init_opt,
)
from src.masks.multiblock import MaskCollator as MBMaskCollator
from src.masks.utils import apply_masks
from src.transforms import make_transforms
from src.utils.logging import (
    AverageMeter,
    CSVLogger,
    gpu_timer,
    grad_logger,
)
from src.utils.tensors import repeat_interleave_batch

# --
log_timings = True
log_freq = 10
checkpoint_freq = 50
# --

def set_seed(seed):
    """Initialise les générateurs aléatoires pour rendre l'expérience reproductible."""
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    # Favorise la reproductibilité plutôt que la vitesse maximale.
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def seed_worker(worker_id):
    """Initialise les générateurs Python/NumPy de chaque worker du DataLoader."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)

logging.basicConfig(stream=sys.stdout, level=logging.INFO)
logger = logging.getLogger()


def _extract_imgs_from_udata(udata):
    # CIFAR10HFDataset renvoie (img, label), selon le collator, udata peut etre
    # un tuple/liste (imgs, labels) ou directement le tenseur imgs.
    if isinstance(udata, (tuple, list)):
        first = udata[0]
        if isinstance(first, (tuple, list)):
            return first[0]
        return first
    return udata


def main(args, resume_preempt=False):

    # La seed est fixée avant toute initialisation du modèle, du dataset
    # ou du DataLoader.
    seed = int(args.get('seed', 42))
    args['seed'] = seed
    set_seed(seed)
    logger.info(f'Random seed: {seed}')

    # ----------------------------------------------------------------------- #
    #  PASSED IN PARAMS FROM CONFIG FILE
    # ----------------------------------------------------------------------- #

    # -- META
    use_bfloat16 = args['meta'].get('use_bfloat16', False)
    model_name = args['meta']['model_name']
    load_model = args['meta'].get('load_checkpoint', False) or resume_preempt
    r_file = args['meta'].get('read_checkpoint', None)
    pred_depth = args['meta']['pred_depth']
    pred_emb_dim = args['meta']['pred_emb_dim']

    if not torch.cuda.is_available():
        device = torch.device('cpu')
    else:
        device = torch.device('cuda:0')
        torch.cuda.set_device(device)

    # -- DATA
    use_gaussian_blur = args['data'].get('use_gaussian_blur', False)
    use_horizontal_flip = args['data'].get('use_horizontal_flip', False)
    use_color_distortion = args['data'].get('use_color_distortion', False)
    color_jitter = args['data'].get('color_jitter_strength', 0.0)
    # --
    batch_size = args['data']['batch_size']
    pin_mem = args['data'].get('pin_mem', True)
    num_workers = args['data'].get('num_workers', 2)
    crop_size = args['data']['crop_size']
    crop_scale = args['data'].get('crop_scale', (0.8, 1.0))
    # --

    # -- MASK
    allow_overlap = args['mask'].get('allow_overlap', False)
    patch_size = args['mask']['patch_size']
    num_enc_masks = args['mask'].get('num_enc_masks', 1)
    min_keep = args['mask'].get('min_keep', 4)
    enc_mask_scale = args['mask']['enc_mask_scale']
    num_pred_masks = args['mask']['num_pred_masks']
    pred_mask_scale = args['mask']['pred_mask_scale']
    aspect_ratio = args['mask']['aspect_ratio']
    # --

    # -- OPTIMIZATION
    ema = args['optimization']['ema']
    ipe_scale = args['optimization'].get('ipe_scale', 1.0)
    wd = float(args['optimization']['weight_decay'])
    final_wd = float(args['optimization']['final_weight_decay'])
    num_epochs = args['optimization']['epochs']
    warmup = args['optimization']['warmup']
    start_lr = args['optimization']['start_lr']
    lr = args['optimization']['lr']
    final_lr = args['optimization']['final_lr']

    # -- LOGGING
    folder = args['logging']['folder']
    tag = args['logging']['write_tag']
    os.makedirs(folder, exist_ok=True)

    dump = os.path.join(folder, 'params-ijepa.yaml')
    with open(dump, 'w') as f:
        yaml.dump(args, f)
    # ----------------------------------------------------------------------- #

    try:
        mp.set_start_method('spawn')
    except Exception:
        pass

    world_size = 1 # On utilise 1 seul GPU
    rank = 0 # On utilise 1 seul GPU
    logger.info(f'Initialized (rank/world-size) {rank}/{world_size}')
    
    # -- log/checkpointing paths
    log_file = os.path.join(folder, f'{tag}_r{rank}.csv')
    save_path = os.path.join(folder, f'{tag}' + '-ep{epoch}.pth.tar')
    latest_path = os.path.join(folder, f'{tag}-latest.pth.tar')
    load_path = None
    if load_model:
        load_path = os.path.join(folder, r_file) if r_file is not None else latest_path

    # -- make csv_logger
    csv_logger = CSVLogger(
        log_file,
        ('%d', 'epoch'),
        ('%d', 'itr'),
        ('%.5f', 'loss'),
        ('%.5f', 'mask-A'),
        ('%.5f', 'mask-B'),
        ('%d', 'time (ms)'),
    )

    # -- init model
    encoder, predictor = init_model(
        device=device,
        patch_size=patch_size,
        crop_size=crop_size,
        pred_depth=pred_depth,
        pred_emb_dim=pred_emb_dim,
        model_name=model_name,
    )
    target_encoder = copy.deepcopy(encoder).to(device)
    for p in target_encoder.parameters():
        p.requires_grad = False

    # -- make data transforms
    mask_collator = MBMaskCollator(
        input_size=crop_size,
        patch_size=patch_size,
        pred_mask_scale=pred_mask_scale,
        enc_mask_scale=enc_mask_scale,
        aspect_ratio=aspect_ratio,
        nenc=num_enc_masks,
        npred=num_pred_masks,
        allow_overlap=allow_overlap,
        min_keep=min_keep,
    )

    # Transform du CIFAR-10
    transform = make_transforms(
        crop_size=crop_size,
        crop_scale=crop_scale,
        gaussian_blur=use_gaussian_blur,
        horizontal_flip=use_horizontal_flip,
        color_distortion=use_color_distortion,
        color_jitter=color_jitter,
        normalization=((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    )

    # -- init dataset & dataloader (CIFAR-10 mono-GPU)
    train_dataset = CIFAR10HFDataset(split='train', transform=transform)

    # Générateur dédié : contrôle le shuffle et la seed initiale des workers.
    dataloader_generator = torch.Generator()
    dataloader_generator.manual_seed(seed)

    unsupervised_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_mem and torch.cuda.is_available(),
        collate_fn=mask_collator,
        drop_last=True,
        worker_init_fn=seed_worker,
        generator=dataloader_generator,
    )
    ipe = len(unsupervised_loader)
    assert ipe > 0, 'DataLoader vide : verifie batch_size et la taille du dataset.'

    # -- init optimizer and scheduler
    optimizer, scaler, scheduler, wd_scheduler = init_opt(
        encoder=encoder,
        predictor=predictor,
        wd=wd,
        final_wd=final_wd,
        start_lr=start_lr,
        ref_lr=lr,
        final_lr=final_lr,
        iterations_per_epoch=ipe,
        warmup=warmup,
        num_epochs=num_epochs,
        ipe_scale=ipe_scale,
        use_bfloat16=use_bfloat16,
    )

    # -- momentum schedule
    momentum_scheduler = (
        ema[0] + i * (ema[1] - ema[0]) / (ipe * num_epochs * ipe_scale)
        for i in range(int(ipe * num_epochs * ipe_scale) + 1)
    )

    start_epoch = 0
    # -- load training checkpoint
    if load_model and load_path is not None and os.path.exists(load_path):
        encoder, predictor, target_encoder, optimizer, scaler, start_epoch = load_checkpoint(
            device=device,
            r_path=load_path,
            encoder=encoder,
            predictor=predictor,
            target_encoder=target_encoder,
            opt=optimizer,
            scaler=scaler,
        )
        for _ in range(start_epoch * ipe):
            scheduler.step()
            wd_scheduler.step()
            next(momentum_scheduler)
            if hasattr(mask_collator, 'step'):
                mask_collator.step()

    loss_meter = AverageMeter()

    def save_checkpoint(epoch_num):
        save_dict = {
            'encoder': encoder.state_dict(),
            'predictor': predictor.state_dict(),
            'target_encoder': target_encoder.state_dict(),
            'opt': optimizer.state_dict(),
            'scaler': None if scaler is None else scaler.state_dict(),
            'epoch': epoch_num,
            'loss': loss_meter.avg,
            'batch_size': batch_size,
            'world_size': world_size,
            'lr': lr,
            'seed': seed,
            # États sauvegardés pour permettre une restauration des RNG
            # lors d'une future reprise exacte de l'entraînement.
            'rng_state': {
                'python': random.getstate(),
                'numpy': np.random.get_state(),
                'torch': torch.get_rng_state(),
                'cuda': torch.cuda.get_rng_state_all()
                    if torch.cuda.is_available() else None,
                'dataloader': dataloader_generator.get_state(),
            },
        }
        torch.save(save_dict, latest_path)
        if epoch_num % checkpoint_freq == 0:
            torch.save(save_dict, save_path.format(epoch=f'{epoch_num}'))

    amp_enabled = use_bfloat16 and torch.cuda.is_available()
    amp_dtype = torch.bfloat16 if use_bfloat16 else torch.float32

    # -- TRAINING LOOP
    for epoch in range(start_epoch, num_epochs):
        current_epoch = epoch + 1
        logger.info('Epoch %d' % current_epoch)

        loss_meter = AverageMeter()
        maskA_meter = AverageMeter()
        maskB_meter = AverageMeter()
        time_meter = AverageMeter()

        for itr, (udata, masks_enc, masks_pred) in enumerate(unsupervised_loader):

            def load_imgs():
                raw_imgs = _extract_imgs_from_udata(udata)
                imgs = raw_imgs.to(device, non_blocking=True)
                masks_1 = [u.to(device, non_blocking=True) for u in masks_enc]
                masks_2 = [u.to(device, non_blocking=True) for u in masks_pred]
                return (imgs, masks_1, masks_2)

            imgs, masks_enc, masks_pred = load_imgs()
            maskA_meter.update(len(masks_enc[0][0]))
            maskB_meter.update(len(masks_pred[0][0]))

            def train_step():
                _new_lr = scheduler.step()
                _new_wd = wd_scheduler.step()

                def forward_target():
                    with torch.no_grad():
                        h = target_encoder(imgs)
                        h = F.layer_norm(h, (h.size(-1),))
                        B = len(h)
                        h = apply_masks(h, masks_pred)
                        h = repeat_interleave_batch(h, B, repeat=len(masks_enc))
                        return h

                def forward_context():
                    z = encoder(imgs, masks_enc)
                    z = predictor(z, masks_enc, masks_pred)
                    return z

                def loss_fn(z, h):
                    return F.smooth_l1_loss(z, h)

                # Step 1. Forward
                with torch.cuda.amp.autocast(dtype=amp_dtype, enabled=amp_enabled):
                    h = forward_target()
                    z = forward_context()
                    loss = loss_fn(z, h)

                # Step 2. Backward & step
                optimizer.zero_grad()
                if scaler is not None and amp_enabled:
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    loss.backward()
                    optimizer.step()
                grad_stats = grad_logger(encoder.named_parameters())

                # Step 3. Momentum update of target encoder
                with torch.no_grad():
                    m = next(momentum_scheduler)
                    for param_q, param_k in zip(encoder.parameters(), target_encoder.parameters()):
                        param_k.data.mul_(m).add_((1.0 - m) * param_q.detach().data)

                return (float(loss), _new_lr, _new_wd, grad_stats)

            (loss, _new_lr, _new_wd, grad_stats), etime = gpu_timer(train_step)
            loss_meter.update(loss)
            time_meter.update(etime)

            # -- Logging
            def log_stats():
                csv_logger.log(current_epoch, itr, loss, maskA_meter.val, maskB_meter.val, etime)
                if (itr % log_freq == 0) or np.isnan(loss) or np.isinf(loss):
                    max_mem_mb = (
                        torch.cuda.max_memory_allocated() / (1024.0 ** 2)
                        if torch.cuda.is_available()
                        else 0.0
                    )
                    logger.info(
                        '[%d, %5d] loss: %.3f '
                        'masks: %.1f %.1f '
                        '[wd: %.2e] [lr: %.2e] '
                        '[mem: %.2e] '
                        '(%.1f ms)'
                        % (
                            current_epoch,
                            itr,
                            loss_meter.avg,
                            maskA_meter.avg,
                            maskB_meter.avg,
                            _new_wd,
                            _new_lr,
                            max_mem_mb,
                            time_meter.avg,
                        )
                    )

                    if grad_stats is not None:
                        logger.info(
                            '[%d, %5d] grad_stats: [%.2e %.2e] (%.2e, %.2e)'
                            % (
                                current_epoch,
                                itr,
                                grad_stats.first_layer,
                                grad_stats.last_layer,
                                grad_stats.min,
                                grad_stats.max,
                            )
                        )

            log_stats()
            assert not np.isnan(loss), 'loss is nan'

        logger.info('avg. loss %.3f' % loss_meter.avg)
        save_checkpoint(current_epoch)


def _parse_args():
    parser = argparse.ArgumentParser(description='Train I-JEPA on CIFAR-10 (single-GPU)')
    parser.add_argument('--fname', type=str, default=None, help='Chemin vers le fichier YAML de configuration')
    parser.add_argument('--seed', type=int, default=42, help='Seed pour la reproductibilité')
    return parser.parse_args()


if __name__ == '__main__':
    cli_args = _parse_args()
    if cli_args.fname is not None:
        with open(cli_args.fname, 'r') as f:
            cfg = yaml.safe_load(f)
    else:
        cfg = {
            'meta': {
                'use_bfloat16': True,
                'model_name': 'vit_tiny',
                'load_checkpoint': False,
                'read_checkpoint': None,
                'pred_depth': 4,
                'pred_emb_dim': 192,
            },
            'data': {
                'use_gaussian_blur': False,
                'use_horizontal_flip': False,
                'use_color_distortion': False,
                'color_jitter_strength': 0.0,
                'batch_size': 128,
                'pin_mem': True,
                'num_workers': 2,
                'crop_size': 32,
                'crop_scale': (0.8, 1.0),
            },
            'mask': {
                'allow_overlap': False,
                'patch_size': 4,
                'num_enc_masks': 1,
                'min_keep': 4,
                'enc_mask_scale': (0.85, 1.0),
                'num_pred_masks': 4,
                'pred_mask_scale': (0.15, 0.2),
                'aspect_ratio': (0.75, 1.5),
            },
            'optimization': {
                'ema': [0.996, 1.0],
                'ipe_scale': 1.0,
                'weight_decay': 0.04,
                'final_weight_decay': 0.4,
                'epochs': 5,
                'warmup': 1,
                'start_lr': 1e-4,
                'lr': 5e-4,
                'final_lr': 1e-6,
            },
            'logging': {
                'folder': './logs/cifar10_ijepa',
                'write_tag': 'ijepa-cifar10',
            },
        }
    cfg['seed'] = cli_args.seed
    main(cfg)
