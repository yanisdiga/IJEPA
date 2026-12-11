import argparse
import csv
import json
import logging
import os
import random
import time

import numpy as np
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, Subset
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix

from src.datasets.cifar10 import CIFAR10HFDataset
from src.helper import init_model
from src.transforms import make_transforms

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s: %(message)s')
logger = logging.getLogger(__name__)

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)
CLASS_NAMES = ["airplane", "automobile", "bird", "cat", "deer", "dog", "frog", "horse", "ship", "truck"]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def seed_worker(worker_id):
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def stratified_train_val_indices(labels, val_fraction=0.10, seed=42):
    rng = np.random.default_rng(seed)
    labels = np.asarray(labels, dtype=np.int64)
    train_indices, val_indices = [], []
    for class_id in np.unique(labels):
        idx = np.flatnonzero(labels == class_id)
        rng.shuffle(idx)
        n_val = int(round(len(idx) * val_fraction))
        val_indices.extend(idx[:n_val].tolist())
        train_indices.extend(idx[n_val:].tolist())
    rng.shuffle(train_indices)
    rng.shuffle(val_indices)
    return train_indices, val_indices


class SupervisedViTTiny(nn.Module):
    def __init__(self, backbone, embed_dim=192, num_classes=10):
        super().__init__()
        self.backbone = backbone
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        tokens = self.backbone(x)
        feat = self.norm(tokens).mean(dim=1)
        return self.head(feat)


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    all_labels, all_preds = [], []
    for imgs, labels in loader:
        imgs = imgs.to(device, non_blocking=True)
        logits = model(imgs)
        all_preds.append(logits.argmax(dim=-1).cpu())
        all_labels.append(labels.long().cpu())
    y_true = torch.cat(all_labels).numpy()
    y_pred = torch.cat(all_preds).numpy()
    return y_true, y_pred, 100.0 * accuracy_score(y_true, y_pred)


def main():
    parser = argparse.ArgumentParser(description="Supervised ViT-Tiny baseline on CIFAR-10")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--fname", type=str, default=None, help="YAML I-JEPA de base pour reprendre architecture et augmentations")
    parser.add_argument("--hflip", dest="hflip", action="store_true", default=None)
    parser.add_argument("--no-hflip", dest="hflip", action="store_false")
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=0.10)
    parser.add_argument("--out-csv", type=str, default="logs/supervised_vittiny_cifar10.csv")
    parser.add_argument("--out-checkpoint", type=str, default="logs/cifar10_supervised/best_supervised.pth.tar")
    parser.add_argument("--out-metrics", type=str, default="logs/cifar10_supervised/test_metrics.json")
    parser.add_argument("--patch-size", type=int, default=4)
    parser.add_argument("--crop-size", type=int, default=32)
    parser.add_argument("--pred-depth", type=int, default=4)
    parser.add_argument("--pred-emb-dim", type=int, default=192)
    parser.add_argument("--model-name", type=str, default="vit_tiny")
    args = parser.parse_args()

    # Lorsqu'un YAML I-JEPA est fourni, reprendre exactement son architecture
    # et ses augmentations afin de rendre la comparaison plus cohérente.
    cfg = {}
    if args.fname:
        with open(args.fname, encoding="utf-8") as f:
            cfg = yaml.safe_load(f) or {}
        meta_cfg = cfg.get("meta", {})
        data_cfg = cfg.get("data", {})
        args.model_name = meta_cfg.get("model_name", args.model_name)
        args.patch_size = int(cfg.get("mask", {}).get("patch_size", args.patch_size))
        args.crop_size = int(data_cfg.get("crop_size", args.crop_size))
        args.pred_depth = int(meta_cfg.get("pred_depth", args.pred_depth))
        args.pred_emb_dim = int(meta_cfg.get("pred_emb_dim", args.pred_emb_dim))
        args.crop_scale = tuple(data_cfg.get("crop_scale", (0.8, 1.0)))
        args.use_gaussian_blur = bool(data_cfg.get("use_gaussian_blur", False))
        args.use_color_distortion = bool(data_cfg.get("use_color_distortion", False))
        args.color_jitter_strength = float(data_cfg.get("color_jitter_strength", 0.0))
        cfg_hflip = bool(data_cfg.get("use_horizontal_flip", False))
    else:
        args.crop_scale = (0.8, 1.0)
        args.use_gaussian_blur = False
        args.use_color_distortion = False
        args.color_jitter_strength = 0.0
        cfg_hflip = False
    if args.hflip is None:
        args.hflip = cfg_hflip
    if args.num_workers is None:
        args.num_workers = int(cfg.get("data", {}).get("num_workers", 2))

    if not 0.0 < args.val_fraction < 1.0:
        raise ValueError("--val-fraction doit être compris entre 0 et 1.")
    set_seed(args.seed)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    logger.info("Device=%s | seed=%d | hflip=%s | crop_scale=%s", device, args.seed, args.hflip, args.crop_scale)
    if args.fname:
        logger.info("Architecture/augmentations chargées depuis %s", args.fname)

    train_transform = make_transforms(
        crop_size=args.crop_size, crop_scale=args.crop_scale,
        gaussian_blur=args.use_gaussian_blur,
        horizontal_flip=args.hflip,
        color_distortion=args.use_color_distortion,
        color_jitter=args.color_jitter_strength,
        normalization=(CIFAR10_MEAN, CIFAR10_STD),
    )
    eval_transform = make_transforms(
        crop_size=args.crop_size, crop_scale=(1.0, 1.0), gaussian_blur=False,
        horizontal_flip=False, color_distortion=False,
        normalization=(CIFAR10_MEAN, CIFAR10_STD),
    )

    # Deux instances : même split d'indices, transformations train et évaluation distinctes.
    train_aug_ds = CIFAR10HFDataset(split="train", transform=train_transform)
    train_eval_ds = CIFAR10HFDataset(split="train", transform=eval_transform)
    test_ds = CIFAR10HFDataset(split="test", transform=eval_transform)
    labels = train_aug_ds.ds["label"]
    train_idx, val_idx = stratified_train_val_indices(labels, args.val_fraction, args.seed)
    train_ds = Subset(train_aug_ds, train_idx)
    val_ds = Subset(train_eval_ds, val_idx)

    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True,
        num_workers=args.num_workers, pin_memory=(device.type == "cuda"),
        drop_last=True, worker_init_fn=seed_worker, generator=generator,
    )
    val_loader = DataLoader(
        val_ds, batch_size=256, shuffle=False, num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    test_loader = DataLoader(
        test_ds, batch_size=256, shuffle=False, num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    logger.info("Split stratifié : train=%d, validation=%d, test=%d", len(train_ds), len(val_ds), len(test_ds))

    backbone, _ = init_model(
        device=device, patch_size=args.patch_size, crop_size=args.crop_size,
        pred_depth=args.pred_depth, pred_emb_dim=args.pred_emb_dim,
        model_name=args.model_name,
    )
    backbone_embed_dim = int(getattr(backbone, "embed_dim", args.pred_emb_dim))
    model = SupervisedViTTiny(backbone, embed_dim=backbone_embed_dim, num_classes=10).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    criterion = nn.CrossEntropyLoss()

    best_val_acc, best_epoch, best_state = -1.0, 0, None
    epoch_rows = []
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        loss_sum, steps = 0.0, 0
        for imgs, labels_batch in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            labels_batch = labels_batch.long().to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(imgs), labels_batch)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item()
            steps += 1
        scheduler.step()
        train_loss = loss_sum / max(1, steps)
        _, _, val_acc = evaluate(model, val_loader, device)
        epoch_rows.append({"epoch": epoch, "train_loss": f"{train_loss:.5f}", "val_top1": f"{val_acc:.2f}", "test_top1": ""})

        if val_acc > best_val_acc:
            best_val_acc, best_epoch = val_acc, epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            os.makedirs(os.path.dirname(args.out_checkpoint) or ".", exist_ok=True)
            torch.save({"model": best_state, "best_epoch": best_epoch,
                        "best_val_top1": best_val_acc, "seed": args.seed,
                        "args": vars(args)}, args.out_checkpoint)

        # Persistance progressive : une interruption ne fait pas perdre tout le CSV.
        os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
        with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_top1", "test_top1"])
            writer.writeheader()
            writer.writerows(epoch_rows)

        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            logger.info("Epoch [%d/%d] loss=%.4f | val Top-1=%.2f%% | %.1fs", epoch, args.epochs, train_loss, val_acc, time.time() - t0)

    if best_state is None:
        raise RuntimeError("Aucun état de modèle sélectionné sur la validation.")
    model.load_state_dict(best_state)
    model.to(device)
    y_true, y_pred, test_acc = evaluate(model, test_loader, device)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=list(range(10)), average=None, zero_division=0
    )
    _, _, macro_f1, _ = precision_recall_fscore_support(y_true, y_pred, labels=list(range(10)), average="macro", zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(10)))

    # Le test n'est calculé qu'une fois, après la sélection du meilleur epoch sur validation.
    epoch_rows[best_epoch - 1]["test_top1"] = f"{test_acc:.2f}"
    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_top1", "test_top1"])
        writer.writeheader()
        writer.writerows(epoch_rows)

    os.makedirs(os.path.dirname(args.out_checkpoint) or ".", exist_ok=True)
    torch.save({
        "model": best_state, "best_epoch": best_epoch,
        "best_val_top1": best_val_acc, "test_top1": test_acc,
        "seed": args.seed, "args": vars(args),
    }, args.out_checkpoint)

    metrics = {
        "best_epoch": best_epoch, "best_val_top1": best_val_acc,
        "test_top1": test_acc, "macro_f1": float(macro_f1),
        "per_class": [
            {"class": CLASS_NAMES[i], "precision": float(precision[i]),
             "recall": float(recall[i]), "f1": float(f1[i]), "support": int(support[i])}
            for i in range(10)
        ],
        "confusion_matrix": cm.tolist(), "seed": args.seed,
    }
    os.makedirs(os.path.dirname(args.out_metrics) or ".", exist_ok=True)
    with open(args.out_metrics, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    logger.info("Terminé : meilleur epoch=%d | validation=%.2f%% | test=%.2f%% | macro-F1=%.4f", best_epoch, best_val_acc, test_acc, macro_f1)
    logger.info("CSV=%s | checkpoint=%s | métriques=%s", args.out_csv, args.out_checkpoint, args.out_metrics)


if __name__ == "__main__":
    main()
