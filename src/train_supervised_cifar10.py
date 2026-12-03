import argparse
import logging
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import torchvision.transforms as T

from src.datasets.cifar10 import CIFAR10HFDataset
import src.models.vision_transformer as vit

logging.basicConfig(stream=sys.stdout, level=logging.INFO)
logger = logging.getLogger()


def set_seed(seed=0):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = True


class SupervisedViTClassifier(nn.Module):
    def __init__(self, backbone, num_classes=10):
        super().__init__()
        self.backbone = backbone
        self.head = nn.Linear(backbone.embed_dim, num_classes)

    def forward(self, x):
        # Sortie attendue du backbone ViT : [B, num_patches, embed_dim]
        tokens = self.backbone(x)
        pooled = tokens.mean(dim=1)
        return self.head(pooled)


def main():
    parser = argparse.ArgumentParser(description="Baseline supervisée ViT sur CIFAR-10")
    parser.add_argument("--model_name", type=str, default="vit_tiny")
    parser.add_argument("--crop_size", type=int, default=32)
    parser.add_argument("--patch_size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--weight_decay", type=float, default=0.05)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--out_dir", type=str, default="./logs/cifar10_supervised")
    args = parser.parse_args()

    set_seed(0)
    os.makedirs(args.out_dir, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    train_transform = T.Compose([
        T.RandomCrop(args.crop_size, padding=4),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(mean=(0.4914, 0.4822, 0.4465), std=(0.2470, 0.2435, 0.2616)),
    ])
    test_transform = T.Compose([
        T.Resize((args.crop_size, args.crop_size)),
        T.ToTensor(),
        T.Normalize(mean=(0.4914, 0.4822, 0.4465), std=(0.2470, 0.2435, 0.2616)),
    ])

    train_ds = CIFAR10HFDataset(split="train", transform=train_transform)
    test_ds = CIFAR10HFDataset(split="test", transform=test_transform)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
    )

    backbone = vit.__dict__[args.model_name](img_size=[args.crop_size], patch_size=args.patch_size)
    model = SupervisedViTClassifier(backbone=backbone, num_classes=10).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    criterion = nn.CrossEntropyLoss()

    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        model.train()
        running_loss = 0.0
        steps = 0

        for imgs, labels in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=torch.cuda.is_available()):
                logits = model(imgs)
                loss = criterion(logits, labels)

            loss.backward()
            optimizer.step()
            running_loss += float(loss.item())
            steps += 1

        scheduler.step()

        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for imgs, labels in test_loader:
                imgs = imgs.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                preds = model(imgs).argmax(dim=-1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        acc = 100.0 * correct / total
        if acc > best_acc:
            best_acc = acc
            torch.save({"epoch": epoch, "best_acc": best_acc, "state_dict": model.state_dict()}, os.path.join(args.out_dir, "best_supervised.pth.tar"))

        elapsed = time.time() - t0
        logger.info(f"[Epoch {epoch:03d}/{args.epochs:03d}] loss: {running_loss / max(steps, 1):.4f} | test_acc: {acc:.2f}% | best: {best_acc:.2f}% ({elapsed:.1f}s)")


if __name__ == "__main__":
    main()