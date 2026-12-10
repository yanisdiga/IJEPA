import argparse
import logging
import sys
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.datasets.cifar10 import CIFAR10HFDataset
from src.helper import init_model
from src.transforms import make_transforms

logging.basicConfig(stream=sys.stdout, level=logging.INFO)
logger = logging.getLogger()


class SupervisedViTClassifier(nn.Module):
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
    correct = 0
    total = 0
    for imgs, labels in loader:
        imgs = imgs.to(device, non_blocking=True)
        labels = labels.long().to(device, non_blocking=True)
        preds = model(imgs).argmax(dim=-1)
        correct += (preds == labels).sum().item()
        total += labels.size(0)
    return 100.0 * correct / total


def main():
    parser = argparse.ArgumentParser(description="Supervised ViT-Tiny baseline on CIFAR-10")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--num-workers", type=int, default=2)
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)

    transform = make_transforms(
        crop_size=32,
        crop_scale=(0.8, 1.0),
        gaussian_blur=False,
        horizontal_flip=False,
        color_distortion=False,
        normalization=((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    )
    test_transform = make_transforms(
        crop_size=32,
        crop_scale=(1.0, 1.0),
        gaussian_blur=False,
        horizontal_flip=False,
        color_distortion=False,
        normalization=((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    )

    train_ds = CIFAR10HFDataset(split="train", transform=transform)
    test_ds = CIFAR10HFDataset(split="test", transform=test_transform)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False, num_workers=args.num_workers, pin_memory=True)

    encoder, _ = init_model(
        device=device,
        patch_size=4,
        crop_size=32,
        pred_depth=4,
        pred_emb_dim=192,
        model_name="vit_tiny",
    )
    model = SupervisedViTClassifier(encoder, embed_dim=192, num_classes=10).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss()

    for ep in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for imgs, labels in train_loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.long().to(device, non_blocking=True)
            optimizer.zero_grad()
            logits = model(imgs)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        scheduler.step()
        if ep % 10 == 0 or ep == args.epochs:
            acc = evaluate(model, test_loader, device)
            logger.info(f"Epoch [{ep}/{args.epochs}] loss: {running_loss / len(train_loader):.4f} | Top-1 test: {acc:.2f}%")


if __name__ == "__main__":
    main()