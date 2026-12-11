import argparse
import csv
import logging
import os
import sys
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.datasets.cifar10 import CIFAR10HFDataset
from src.helper import init_model
from src.transforms import make_transforms

logging.basicConfig(stream=sys.stdout, level=logging.INFO)
logger = logging.getLogger()

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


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
def evaluate_top1(model, loader, device):
    model.eval()
    correct = 0
    total = 0
    for imgs, labels in loader:
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.long().to(device, non_blocking=True)
        logits = model(imgs)
        preds = logits.argmax(dim=-1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return 100.0 * correct / max(1, total)


def main():
    parser = argparse.ArgumentParser(description="Supervised ViT-Tiny reference on CIFAR-10")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=0.05)
    parser.add_argument("--hflip", action="store_true", help="Activer RandomHorizontalFlip sur le train")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--out-csv", type=str, default="logs/supervised_vittiny_cifar10.csv")
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)

    train_transform = make_transforms(
        crop_size=32,
        crop_scale=(0.8, 1.0),
        gaussian_blur=False,
        horizontal_flip=args.hflip,
        color_distortion=False,
        normalization=(CIFAR10_MEAN, CIFAR10_STD),
    )
    test_transform = make_transforms(
        crop_size=32,
        crop_scale=(1.0, 1.0),
        gaussian_blur=False,
        horizontal_flip=False,
        color_distortion=False,
        normalization=(CIFAR10_MEAN, CIFAR10_STD),
    )

    train_ds = CIFAR10HFDataset(split="train", transform=train_transform)
    test_ds = CIFAR10HFDataset(split="test", transform=test_transform)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
        drop_last=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=256,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    encoder, _ = init_model(
        device=device,
        patch_size=4,
        crop_size=32,
        pred_depth=4,
        pred_emb_dim=192,
        model_name="vit_tiny",
    )
    model = SupervisedViTTiny(encoder, embed_dim=192, num_classes=10).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    criterion = nn.CrossEntropyLoss()

    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    with open(args.out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "test_top1"])

        best_acc = 0.0
        for epoch in range(1, args.epochs + 1):
            t0 = time.time()
            model.train()
            loss_sum = 0.0
            steps = 0

            for imgs, labels in train_loader:
                imgs = imgs.to(device, non_blocking=True)
                labels = labels.long().to(device, non_blocking=True)

                optimizer.zero_grad()
                logits = model(imgs)
                loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()

                loss_sum += loss.item()
                steps += 1

            scheduler.step()
            avg_loss = loss_sum / max(1, steps)
            test_acc = evaluate_top1(model, test_loader, device)
            best_acc = max(best_acc, test_acc)
            dt = time.time() - t0

            writer.writerow([epoch, f"{avg_loss:.5f}", f"{test_acc:.2f}"])
            f.flush()

            if epoch % 10 == 0 or epoch == 1 or epoch == args.epochs:
                logger.info(
                    f"Epoch [{epoch}/{args.epochs}] loss: {avg_loss:.4f} | "
                    f"test Top-1: {test_acc:.2f}% (best: {best_acc:.2f}%) | {dt:.1f}s"
                )

    logger.info(f"Termine. Meilleure accuracy test Top-1 : {best_acc:.2f}% (CSV: {args.out_csv})")


if __name__ == "__main__":
    main()