import argparse
import copy
import logging
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.datasets.cifar10 import CIFAR10HFDataset
from src.eval_cifar10 import (
    build_eval_transform,
    check_collapse,
    evaluate_knn,
    evaluate_linear_probe,
    extract_features,
)
from src.helper import init_model, init_opt
from src.masks.multiblock import MaskCollator as MBMaskCollator
from src.masks.utils import apply_masks
from src.transforms import make_transforms
from src.utils.tensors import repeat_interleave_batch

logging.basicConfig(stream=sys.stdout, level=logging.INFO)
logger = logging.getLogger()


class RandomMaskCollator:
    """Masquage aléatoire sur la grille de patchs (sans chevauchement contexte/cible)."""

    def __init__(self, input_size=32, patch_size=4, target_ratio=0.6, context_ratio=0.4, min_keep=4):
        if not isinstance(input_size, tuple):
            input_size = (input_size, input_size)
        self.patch_size = patch_size
        self.num_patches = (input_size[0] // patch_size) * (input_size[1] // patch_size)
        self.target_ratio = target_ratio
        self.context_ratio = context_ratio
        self.min_keep = min_keep

    def step(self):
        pass

    def __call__(self, batch):
        imgs = torch.stack([b[0] for b in batch], dim=0)
        bsz = imgs.size(0)

        n_target = max(self.min_keep, int(round(self.num_patches * self.target_ratio)))
        n_target = min(n_target, self.num_patches - self.min_keep)
        n_context = max(self.min_keep, min(self.num_patches - n_target, int(round(self.num_patches * self.context_ratio))))

        enc_masks = []
        pred_masks = []
        for _ in range(bsz):
            perm = torch.randperm(self.num_patches)
            pred_idx = torch.sort(perm[:n_target]).values
            enc_idx = torch.sort(perm[n_target:n_target + n_context]).values
            pred_masks.append(pred_idx)
            enc_masks.append(enc_idx)

        # Format compatible avec les boucles I-JEPA (liste de tenseurs [B, K])
        masks_enc = [torch.stack(enc_masks, dim=0)]
        masks_pred = [torch.stack(pred_masks, dim=0)]
        return (imgs,), masks_enc, masks_pred


def _extract_imgs(udata):
    if isinstance(udata, (tuple, list)):
        first = udata[0]
        return first[0] if isinstance(first, (tuple, list)) else first
    return udata


def run_single_experiment(mode, args, device, train_ds, eval_train_loader, eval_test_loader):
    out_dir = os.path.join(args.base_dir, f"ablation_{mode}")
    os.makedirs(out_dir, exist_ok=True)

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    encoder, predictor = init_model(
        device=device,
        patch_size=args.patch_size,
        crop_size=args.crop_size,
        pred_depth=args.pred_depth,
        pred_emb_dim=args.pred_emb_dim,
        model_name=args.model_name,
    )
    target_encoder = copy.deepcopy(encoder).to(device)
    for p in target_encoder.parameters():
        p.requires_grad = False

    if mode == "multiblock":
        collator = MBMaskCollator(
            input_size=args.crop_size,
            patch_size=args.patch_size,
            pred_mask_scale=(0.15, 0.20),
            enc_mask_scale=(0.85, 1.0),
            aspect_ratio=(0.75, 1.5),
            nenc=1,
            npred=4,
            allow_overlap=False,
            min_keep=args.min_keep,
        )
    elif mode == "random":
        collator = RandomMaskCollator(
            input_size=args.crop_size,
            patch_size=args.patch_size,
            target_ratio=0.60,
            context_ratio=0.40,
            min_keep=args.min_keep,
        )
    else:
        raise ValueError(f"Mode inconnu : {mode}")

    loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        collate_fn=collator,
        drop_last=True,
    )
    ipe = len(loader)

    optimizer, scaler, scheduler, wd_scheduler = init_opt(
        encoder=encoder,
        predictor=predictor,
        wd=0.04,
        final_wd=0.4,
        start_lr=1e-4,
        ref_lr=args.lr,
        final_lr=1e-6,
        iterations_per_epoch=ipe,
        warmup=min(5, max(1, args.epochs // 6)),
        num_epochs=args.epochs,
        ipe_scale=1.0,
        use_bfloat16=args.use_bfloat16,
    )

    momentum_scheduler = (
        0.996 + i * (1.0 - 0.996) / max(1, ipe * args.epochs)
        for i in range(ipe * args.epochs + 1)
    )

    amp_enabled = args.use_bfloat16 and torch.cuda.is_available()
    amp_dtype = torch.bfloat16 if args.use_bfloat16 else torch.float32

    logger.info(f"=== Démarrage ablation [{mode}] sur {args.epochs} époques ===")
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        encoder.train()
        predictor.train()
        loss_sum = 0.0
        steps = 0

        for udata, masks_enc, masks_pred in loader:
            imgs = _extract_imgs(udata).to(device, non_blocking=True)
            masks_1 = [m.to(device, non_blocking=True) for m in masks_enc]
            masks_2 = [m.to(device, non_blocking=True) for m in masks_pred]

            scheduler.step()
            wd_scheduler.step()
            optimizer.zero_grad()

            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=amp_enabled):
                with torch.no_grad():
                    h = target_encoder(imgs)
                    h = F.layer_norm(h, (h.size(-1),))
                    bsz_curr = len(h)
                    h = apply_masks(h, masks_2)
                    h = repeat_interleave_batch(h, bsz_curr, repeat=len(masks_1))

                z = encoder(imgs, masks_1)
                z = predictor(z, masks_1, masks_2)
                loss = F.smooth_l1_loss(z, h)

            if scaler is not None and amp_enabled:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()

            with torch.no_grad():
                m = next(momentum_scheduler)
                for pq, pk in zip(encoder.parameters(), target_encoder.parameters()):
                    pk.data.mul_(m).add_((1.0 - m) * pq.detach().data)

            loss_sum += float(loss.item())
            steps += 1

        logger.info(f"[{mode} | Epoch {epoch:03d}/{args.epochs:03d}] avg_loss: {loss_sum / max(steps, 1):.4f} ({time.time() - t0:.1f}s)")

    ckpt_path = os.path.join(out_dir, f"ijepa_{mode}_ep{args.epochs}.pth.tar")
    torch.save(
        {
            "epoch": args.epochs,
            "encoder": encoder.state_dict(),
            "predictor": predictor.state_dict(),
            "target_encoder": target_encoder.state_dict(),
        },
        ckpt_path,
    )

    # Évaluation immédiate du target_encoder gelé
    target_encoder.eval()
    for p in target_encoder.parameters():
        p.requires_grad = False

    train_feats, train_labels = extract_features(target_encoder, eval_train_loader, device)
    test_feats, test_labels = extract_features(target_encoder, eval_test_loader, device)

    check_collapse(test_feats)
    knn_acc = evaluate_knn(train_feats, train_labels, test_feats, test_labels, k=20, device=device)
    lp_acc = evaluate_linear_probe(
        train_feats,
        train_labels,
        test_feats,
        test_labels,
        epochs=args.probe_epochs,
        lr=0.05,
        device=device,
    )
    return {"mode": mode, "knn": knn_acc, "linear_probe": lp_acc, "ckpt": ckpt_path}


def main():
    parser = argparse.ArgumentParser(description="Ablation masquage I-JEPA sur CIFAR-10")
    parser.add_argument("--modes", nargs="+", default=["multiblock", "random"])
    parser.add_argument("--model_name", type=str, default="vit_tiny")
    parser.add_argument("--crop_size", type=int, default=32)
    parser.add_argument("--patch_size", type=int, default=4)
    parser.add_argument("--pred_depth", type=int, default=4)
    parser.add_argument("--pred_emb_dim", type=int, default=192)
    parser.add_argument("--min_keep", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--probe_epochs", type=int, default=50)
    parser.add_argument("--use_bfloat16", action="store_true", default=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--base_dir", type=str, default="./logs/ablations")
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.base_dir, exist_ok=True)

    train_transform = make_transforms(
        crop_size=args.crop_size,
        crop_scale=(0.8, 1.0),
        gaussian_blur=False,
        horizontal_flip=False,
        color_distortion=False,
        color_jitter=0.0,
        normalization=((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    )
    train_ds = CIFAR10HFDataset(split="train", transform=train_transform)

    eval_transform = build_eval_transform(crop_size=args.crop_size)
    eval_train_ds = CIFAR10HFDataset(split="train", transform=eval_transform)
    eval_test_ds = CIFAR10HFDataset(split="test", transform=eval_transform)

    eval_train_loader = DataLoader(eval_train_ds, batch_size=256, shuffle=False, num_workers=args.num_workers)
    eval_test_loader = DataLoader(eval_test_ds, batch_size=256, shuffle=False, num_workers=args.num_workers)

    results = []
    for mode in args.modes:
        res = run_single_experiment(mode, args, device, train_ds, eval_train_loader, eval_test_loader)
        results.append(res)

    print("\n================ RÉSUMÉ ABLATION ================")
    for r in results:
        print(f"{r['mode']:12s} | k-NN@20: {r['knn']:6.2f}% | Linear Probe: {r['linear_probe']:6.2f}% | ckpt: {r['ckpt']}")


if __name__ == "__main__":
    main()