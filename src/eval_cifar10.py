import argparse
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset
import torchvision.transforms as T

from src.datasets.cifar10 import CIFAR10HFDataset
from src.helper import init_model


def build_eval_transform(crop_size=32):
    return T.Compose([
        T.Resize((crop_size, crop_size)),
        T.ToTensor(),
        T.Normalize(
            mean=(0.4914, 0.4822, 0.4465),
            std=(0.2470, 0.2435, 0.2616),
        ),
    ])


def load_target_encoder(ckpt_path, device, model_name="vit_tiny", crop_size=32, patch_size=4, pred_depth=4, pred_emb_dim=192):
    checkpoint = torch.load(ckpt_path, map_location="cpu")
    encoder, _ = init_model(
        device=device,
        patch_size=patch_size,
        crop_size=crop_size,
        pred_depth=pred_depth,
        pred_emb_dim=pred_emb_dim,
        model_name=model_name,
    )

    state_dict = checkpoint.get("target_encoder", checkpoint.get("encoder"))
    cleaned_state_dict = {k.replace("module.", ""): v for k, v in state_dict.items()}
    msg = encoder.load_state_dict(cleaned_state_dict, strict=True)
    print(f"Checkpoint charge (epoch {checkpoint.get('epoch', '?')}) | msg: {msg}")

    encoder.to(device)
    encoder.eval()
    for p in encoder.parameters():
        p.requires_grad = False
    return encoder


@torch.no_grad()
def extract_features(encoder, loader, device):
    all_features = []
    all_labels = []

    for imgs, labels in loader:
        imgs = imgs.to(device, non_blocking=True)
        # Sortie du ViT I-JEPA : [B, num_patches, embed_dim] (pas de [cls] token)
        patch_tokens = encoder(imgs)
        # Average pooling sur les patchs (protocole de l'article I-JEPA)
        pooled = patch_tokens.mean(dim=1)
        all_features.append(pooled.cpu())
        all_labels.append(labels.cpu())

    features = torch.cat(all_features, dim=0)
    labels = torch.cat(all_labels, dim=0)
    return features, labels


def check_collapse(features):
    # Ecart-type moyen par dimension latente (doit etre >> 0 pour exclure le collapse)
    std_per_dim = features.std(dim=0)
    mean_std = std_per_dim.mean().item()
    min_std = std_per_dim.min().item()
    mean_norm = features.norm(dim=-1).mean().item()

    print("\n--- Diagnostic de representation (Anti-Collapse) ---")
    print(f"Dimension latente        : {features.shape[1]}")
    print(f"Ecart-type moyen / dim   : {mean_std:.5f} (min: {min_std:.5f})")
    print(f"Norme L2 moyenne         : {mean_norm:.4f}")
    if mean_std < 1e-3:
        print("ALERTE : Variance quasi nulle -> risque d'effondrement (representation collapse).")
    else:
        print("OK : Les representations conservent une variance non nulle.")


@torch.no_grad()
def evaluate_knn(train_features, train_labels, test_features, test_labels, k=20, temperature=0.07, num_classes=10, device="cuda"):
    train_norm = F.normalize(train_features.to(device), dim=-1)
    test_norm = F.normalize(test_features.to(device), dim=-1)
    train_labels = train_labels.to(device)
    test_labels = test_labels.to(device)

    correct = 0
    total = test_norm.size(0)
    batch_size = 512

    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        sim = torch.mm(test_norm[start:end], train_norm.t())
        topk_sim, topk_idx = sim.topk(k=k, dim=-1, largest=True, sorted=True)
        topk_labels = train_labels[topk_idx]

        weights = (topk_sim / temperature).exp()
        one_hot = F.one_hot(topk_labels, num_classes=num_classes).float()
        scores = torch.sum(one_hot * weights.unsqueeze(-1), dim=1)
        preds = scores.argmax(dim=-1)
        correct += (preds == test_labels[start:end]).sum().item()

    acc = 100.0 * correct / total
    print(f"\n--- Evaluation k-NN (k={k}, cosinus) ---")
    print(f"Top-1 Accuracy (test)    : {acc:.2f}%")
    return acc


def evaluate_linear_probe(train_features, train_labels, test_features, test_labels, num_classes=10, epochs=50, batch_size=256, lr=1e-2, device="cuda"):
    # Normalisation par couche (LayerNorm sans parametres) comme dans le protocole SSL
    train_x = F.layer_norm(train_features, (train_features.size(-1),))
    test_x = F.layer_norm(test_features, (test_features.size(-1),))

    train_ds = TensorDataset(train_x, train_labels)
    test_ds = TensorDataset(test_x, test_labels)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)

    classifier = nn.Linear(train_features.size(1), num_classes).to(device)
    optimizer = torch.optim.SGD(classifier.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    best_acc = 0.0
    for epoch in range(1, epochs + 1):
        classifier.train()
        for x_b, y_b in train_loader:
            x_b, y_b = x_b.to(device), y_b.to(device)
            optimizer.zero_grad()
            logits = classifier(x_b)
            loss = criterion(logits, y_b)
            loss.backward()
            optimizer.step()
        scheduler.step()

        classifier.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for x_b, y_b in test_loader:
                x_b, y_b = x_b.to(device), y_b.to(device)
                preds = classifier(x_b).argmax(dim=-1)
                correct += (preds == y_b).sum().item()
                total += y_b.size(0)
        acc = 100.0 * correct / total
        if acc > best_acc:
            best_acc = acc

    print(f"\n--- Evaluation Linear Probe ({epochs} epochs) ---")
    print(f"Best Top-1 Accuracy      : {best_acc:.2f}%")
    return best_acc


def main():
    parser = argparse.ArgumentParser(description="Evaluation I-JEPA sur CIFAR-10 (k-NN + Linear Probe)")
    parser.add_argument("--ckpt", type=str, default="./logs/cifar10_ijepa/ijepa-cifar10-latest.pth.tar", help="Chemin du checkpoint")
    parser.add_argument("--model_name", type=str, default="vit_tiny")
    parser.add_argument("--crop_size", type=int, default=32)
    parser.add_argument("--patch_size", type=int, default=4)
    parser.add_argument("--pred_depth", type=int, default=4)
    parser.add_argument("--pred_emb_dim", type=int, default=192)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--probe_epochs", type=int, default=50)
    parser.add_argument("--probe_lr", type=float, default=0.05)
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Evaluation sur : {device}")

    if not os.path.exists(args.ckpt):
        raise FileNotFoundError(f"Checkpoint introuvable : {args.ckpt}")

    encoder = load_target_encoder(
        ckpt_path=args.ckpt,
        device=device,
        model_name=args.model_name,
        crop_size=args.crop_size,
        patch_size=args.patch_size,
        pred_depth=args.pred_depth,
        pred_emb_dim=args.pred_emb_dim,
    )

    transform = build_eval_transform(crop_size=args.crop_size)
    train_ds = CIFAR10HFDataset(split="train", transform=transform)
    test_ds = CIFAR10HFDataset(split="test", transform=transform)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    print("Extraction des embeddings train et test...")
    train_features, train_labels = extract_features(encoder, train_loader, device)
    test_features, test_labels = extract_features(encoder, test_loader, device)

    check_collapse(test_features)
    evaluate_knn(train_features, train_labels, test_features, test_labels, k=20, device=device)
    evaluate_linear_probe(
        train_features,
        train_labels,
        test_features,
        test_labels,
        epochs=args.probe_epochs,
        lr=args.probe_lr,
        device=device,
    )


if __name__ == "__main__":
    main()