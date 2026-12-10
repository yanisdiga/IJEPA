import argparse
import logging
import os
import sys
import yaml

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.datasets.cifar10 import CIFAR10HFDataset
from src.helper import init_model, load_checkpoint
from src.transforms import make_transforms

logging.basicConfig(stream=sys.stdout, level=logging.INFO)
logger = logging.getLogger()


@torch.no_grad()
def extract_features(model, loader, device, use_bfloat16=False):
    model.eval()
    feats_list = []
    labels_list = []

    amp_enabled = use_bfloat16 and device.type == "cuda"
    amp_dtype = torch.bfloat16 if amp_enabled else torch.float32

    for imgs, labels in loader:
        imgs = imgs.to(device, non_blocking=True)
        with torch.cuda.amp.autocast(dtype=amp_dtype, enabled=amp_enabled):
            # Sortie patch-level du target_encoder (sans token [cls])
            tokens = model(imgs)
            tokens = F.layer_norm(tokens, (tokens.size(-1),))
            # Average pooling global sur les patchs (protocole I-JEPA)
            emb = tokens.mean(dim=1).float()

        feats_list.append(emb.cpu())
        labels_list.append(labels.long().cpu())

    feats = torch.cat(feats_list, dim=0)
    labels = torch.cat(labels_list, dim=0)
    return feats, labels


def anti_collapse_report(feats):
    # feats : [N, D]
    std_per_dim = feats.std(dim=0)
    norms = feats.norm(dim=1)

    # Sous-echantillon pour estimer la similarite cosinus moyenne hors diagonale
    sub = F.normalize(feats[: min(2000, len(feats))], dim=-1)
    sim = torch.mm(sub, sub.t())
    n = sim.size(0)
    off_diag_mask = ~torch.eye(n, dtype=torch.bool)
    mean_cos_sim = sim[off_diag_mask].mean().item()

    report = {
        "mean_std_per_dim": std_per_dim.mean().item(),
        "min_std_per_dim": std_per_dim.min().item(),
        "max_std_per_dim": std_per_dim.max().item(),
        "mean_l2_norm": norms.mean().item(),
        "mean_offdiag_cos_sim": mean_cos_sim,
    }
    return report


@torch.no_grad()
def eval_knn(train_feats, train_labels, test_feats, test_labels, k=20, batch_size=256):
    train_norm = F.normalize(train_feats, dim=-1)
    test_norm = F.normalize(test_feats, dim=-1)

    num_classes = int(train_labels.max().item()) + 1
    correct = 0
    total = test_norm.size(0)

    for start in range(0, total, batch_size):
        end = min(start + batch_size, total)
        q = test_norm[start:end]  # [B, D]
        sims = torch.mm(q, train_norm.t())  # [B, N_train]
        topk_sims, topk_idx = sims.topk(k=k, dim=-1, largest=True, sorted=True)
        topk_labels = train_labels[topk_idx]  # [B, k]

        # Vote pondere par la similarite cosinus (decalee pour rester positive)
        weights = torch.clamp(topk_sims + 1.0, min=1e-6)
        scores = torch.zeros((q.size(0), num_classes), dtype=torch.float32)
        scores.scatter_add_(1, topk_labels, weights)

        preds = scores.argmax(dim=-1)
        correct += (preds == test_labels[start:end]).sum().item()

    return 100.0 * correct / total


def eval_linear_probe(
    train_feats,
    train_labels,
    test_feats,
    test_labels,
    device,
    epochs=50,
    batch_size=256,
    lr=1e-2,
    weight_decay=1e-4,
):
    num_classes = int(train_labels.max().item()) + 1
    feat_dim = train_feats.size(1)

    # Normalisation par dimension sur le train uniquement
    mean = train_feats.mean(dim=0, keepdim=True)
    std = train_feats.std(dim=0, keepdim=True).clamp_min(1e-6)
    x_train = (train_feats - mean) / std
    x_test = (test_feats - mean) / std

    classifier = nn.Linear(feat_dim, num_classes).to(device)
    optimizer = torch.optim.SGD(classifier.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.CrossEntropyLoss()

    train_ds = torch.utils.data.TensorDataset(x_train, train_labels)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    for _ in range(epochs):
        classifier.train()
        for bx, by in train_loader:
            bx = bx.to(device, non_blocking=True)
            by = by.to(device, non_blocking=True)
            optimizer.zero_grad()
            logits = classifier(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
        scheduler.step()

    classifier.eval()
    with torch.no_grad():
        logits_test = classifier(x_test.to(device))
        preds_test = logits_test.argmax(dim=-1).cpu()
        acc = 100.0 * (preds_test == test_labels).float().mean().item()

    return acc


def main():
    parser = argparse.ArgumentParser(description="Evaluate frozen I-JEPA target_encoder on CIFAR-10")
    parser.add_argument("--fname", type=str, required=True, help="Chemin vers le YAML d'entrainement (ou params-ijepa.yaml)")
    parser.add_argument("--checkpoint", type=str, required=True, help="Chemin vers le fichier .pth.tar")
    parser.add_argument("--knn-k", type=int, default=20, help="Nombre de voisins pour k-NN")
    parser.add_argument("--probe-epochs", type=int, default=50, help="Nombre d'epoques pour le linear probe")
    parser.add_argument("--probe-lr", type=float, default=1e-2, help="Learning rate du linear probe")
    parser.add_argument("--batch-size", type=int, default=256, help="Batch size d'extraction")
    parser.add_argument("--num-workers", type=int, default=2, help="Nombre de workers DataLoader")
    args = parser.parse_args()

    with open(args.fname, "r") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)

    model_name = cfg["meta"]["model_name"]
    patch_size = cfg["mask"]["patch_size"]
    crop_size = cfg["data"]["crop_size"]
    pred_depth = cfg["meta"]["pred_depth"]
    pred_emb_dim = cfg["meta"]["pred_emb_dim"]
    use_bfloat16 = bool(cfg["meta"].get("use_bfloat16", False))

    # Initialise l'architecture et charge le target_encoder depuis le checkpoint
    encoder, predictor = init_model(
        device=device,
        patch_size=patch_size,
        crop_size=crop_size,
        pred_depth=pred_depth,
        pred_emb_dim=pred_emb_dim,
        model_name=model_name,
    )
    target_encoder = torch.nn.modules.container.Module()
    import copy
    target_encoder = copy.deepcopy(encoder).to(device)

    opt_dummy = torch.optim.AdamW(list(encoder.parameters()) + list(predictor.parameters()), lr=1e-4)
    encoder, predictor, target_encoder, _, _, ckpt_epoch = load_checkpoint(
        device=device,
        r_path=args.checkpoint,
        encoder=encoder,
        predictor=predictor,
        target_encoder=target_encoder,
        opt=opt_dummy,
        scaler=None,
    )

    for p in target_encoder.parameters():
        p.requires_grad = False
    target_encoder.eval()

    eval_transform = make_transforms(
        crop_size=crop_size,
        crop_scale=(1.0, 1.0),
        gaussian_blur=False,
        horizontal_flip=False,
        color_distortion=False,
        normalization=((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    )

    train_ds = CIFAR10HFDataset(split="train", transform=eval_transform)
    test_ds = CIFAR10HFDataset(split="test", transform=eval_transform)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    logger.info(f"Checkpoint charge : {args.checkpoint} (epoch={ckpt_epoch})")
    train_feats, train_labels = extract_features(target_encoder, train_loader, device, use_bfloat16=use_bfloat16)
    test_feats, test_labels = extract_features(target_encoder, test_loader, device, use_bfloat16=use_bfloat16)

    ac = anti_collapse_report(test_feats)
    logger.info("--- Diagnostic anti-collapse (test) ---")
    logger.info(f"Std/dim (moy / min / max) : {ac['mean_std_per_dim']:.5f} / {ac['min_std_per_dim']:.5f} / {ac['max_std_per_dim']:.5f}")
    logger.info(f"Norme L2 moyenne          : {ac['mean_l2_norm']:.4f}")
    logger.info(f"Cos-sim moyenne hors diag : {ac['mean_offdiag_cos_sim']:+.4f}")

    knn_acc = eval_knn(train_feats, train_labels, test_feats, test_labels, k=args.knn_k)
    logger.info(f"k-NN (k={args.knn_k}, cosinus) Top-1 test : {knn_acc:.2f}%")

    probe_acc = eval_linear_probe(
        train_feats,
        train_labels,
        test_feats,
        test_labels,
        device=device,
        epochs=args.probe_epochs,
        lr=args.probe_lr,
    )
    logger.info(f"Linear Probe ({args.probe_epochs} ep) Top-1 test : {probe_acc:.2f}%")


if __name__ == "__main__":
    main()