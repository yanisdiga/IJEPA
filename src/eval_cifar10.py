import argparse
import copy
import csv
import json
import logging
import os
import random
import sys
import yaml

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from src.datasets.cifar10 import CIFAR10HFDataset
from src.helper import init_model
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


CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


def compute_classification_metrics(y_true, y_pred, class_names=None):
    """Calcule les métriques globales et par classe sur les prédictions test."""
    if class_names is None:
        class_names = CIFAR10_CLASSES

    labels = list(range(len(class_names)))
    accuracy = accuracy_score(y_true, y_pred)

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    macro_precision, macro_recall, macro_f1, _ = (
        precision_recall_fscore_support(
            y_true, y_pred, labels=labels, average="macro", zero_division=0
        )
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    per_class = []
    for i, name in enumerate(class_names):
        per_class.append({
            "class": name,
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
        })

    return {
        "accuracy_top1": float(accuracy),
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "macro_f1": float(macro_f1),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def save_classification_metrics(metrics, output_dir, prefix):
    """Sauvegarde JSON, CSV par classe et matrice de confusion CSV."""
    os.makedirs(output_dir, exist_ok=True)

    json_path = os.path.join(output_dir, f"{prefix}_metrics.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    per_class_path = os.path.join(output_dir, f"{prefix}_per_class.csv")
    with open(per_class_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["class", "precision", "recall", "f1", "support"]
        )
        writer.writeheader()
        writer.writerows(metrics["per_class"])

    cm_path = os.path.join(output_dir, f"{prefix}_confusion_matrix.csv")
    with open(cm_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["true/predicted"] + CIFAR10_CLASSES)
        for class_name, row in zip(CIFAR10_CLASSES, metrics["confusion_matrix"]):
            writer.writerow([class_name] + row)

    return json_path, per_class_path, cm_path


def stratified_train_val_split(labels, val_fraction=0.10, seed=42):
    """
    Construit un split stratifié déterministe à partir des labels du train CIFAR-10.
    Par défaut : 45 000 exemples train et 5 000 exemples validation.
    """
    labels_np = labels.cpu().numpy()
    rng = np.random.default_rng(seed)

    train_indices = []
    val_indices = []

    for class_id in np.unique(labels_np):
        class_indices = np.flatnonzero(labels_np == class_id)
        rng.shuffle(class_indices)

        n_val = int(round(len(class_indices) * val_fraction))
        val_indices.extend(class_indices[:n_val].tolist())
        train_indices.extend(class_indices[n_val:].tolist())

    rng.shuffle(train_indices)
    rng.shuffle(val_indices)

    return (
        torch.tensor(train_indices, dtype=torch.long),
        torch.tensor(val_indices, dtype=torch.long),
    )


def eval_linear_probe(
    train_feats,
    train_labels,
    val_feats,
    val_labels,
    test_feats,
    test_labels,
    device,
    epochs=50,
    batch_size=256,
    lr=1e-2,
    weight_decay=1e-4,
    seed=42,
):
    """
    Entraîne le classifieur linéaire sur le train, sélectionne l'époque
    selon l'accuracy validation, puis évalue une seule fois sur le test.
    Les statistiques de normalisation sont calculées uniquement sur le train.
    """
    num_classes = int(train_labels.max().item()) + 1
    feat_dim = train_feats.size(1)

    mean = train_feats.mean(dim=0, keepdim=True)
    std = train_feats.std(dim=0, keepdim=True).clamp_min(1e-6)

    x_train = (train_feats - mean) / std
    x_val = (val_feats - mean) / std
    x_test = (test_feats - mean) / std

    classifier = nn.Linear(feat_dim, num_classes).to(device)
    optimizer = torch.optim.SGD(
        classifier.parameters(),
        lr=lr,
        momentum=0.9,
        weight_decay=weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=epochs
    )
    criterion = nn.CrossEntropyLoss()

    train_ds = torch.utils.data.TensorDataset(x_train, train_labels)
    probe_generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        pin_memory=(device.type == "cuda"),
        generator=probe_generator,
    )

    best_val_acc = -1.0
    best_epoch = 0
    best_state = None

    for epoch in range(1, epochs + 1):
        classifier.train()
        for bx, by in train_loader:
            bx = bx.to(device, non_blocking=True)
            by = by.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = classifier(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()

        scheduler.step()

        classifier.eval()
        with torch.no_grad():
            val_logits = classifier(x_val.to(device, non_blocking=True))
            val_preds = val_logits.argmax(dim=-1).cpu()
            val_acc = 100.0 * (
                val_preds == val_labels
            ).float().mean().item()

        logger.info(
            "Linear Probe epoch %d/%d - validation Top-1: %.2f%%",
            epoch,
            epochs,
            val_acc,
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in classifier.state_dict().items()
            }

    if best_state is None:
        raise RuntimeError("Aucun checkpoint Linear Probe n'a été sélectionné.")

    classifier.load_state_dict(best_state)
    classifier.to(device)
    classifier.eval()

    with torch.no_grad():
        test_logits = classifier(x_test.to(device, non_blocking=True))
        test_preds = test_logits.argmax(dim=-1).cpu()
        test_acc = 100.0 * (
            test_preds == test_labels
        ).float().mean().item()

    return {
        "best_epoch": best_epoch,
        "val_accuracy": best_val_acc,
        "test_accuracy": test_acc,
        "test_predictions": test_preds,
        "test_labels": test_labels.cpu(),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate frozen I-JEPA target_encoder on CIFAR-10")
    parser.add_argument("--fname", type=str, required=True, help="Chemin vers le YAML d'entrainement (ou params-ijepa.yaml)")
    parser.add_argument("--checkpoint", type=str, required=True, help="Chemin vers le fichier .pth.tar")
    parser.add_argument("--knn-k", type=int, default=20, help="Nombre de voisins pour k-NN")
    parser.add_argument("--probe-epochs", type=int, default=50, help="Nombre d'epoques pour le linear probe")
    parser.add_argument("--probe-lr", type=float, default=1e-2, help="Learning rate du linear probe")
    parser.add_argument("--batch-size", type=int, default=256, help="Batch size d'extraction")
    parser.add_argument("--num-workers", type=int, default=2, help="Nombre de workers DataLoader")
    parser.add_argument("--seed", type=int, default=42, help="Seed du split stratifié train/validation")
    parser.add_argument("--metrics-dir", type=str, default="logs/evaluation", help="Dossier de sortie des métriques")
    parser.add_argument("--metrics-prefix", type=str, default=None, help="Préfixe des fichiers de métriques")

    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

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
    target_encoder = copy.deepcopy(encoder).to(device)

    # Chargement strict du target_encoder : une incompatibilite de checkpoint
    # doit interrompre l'evaluation plutot que laisser des poids aleatoires.
    try:
        checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    except TypeError:  # compatibilite avec les anciennes versions de PyTorch
        checkpoint = torch.load(args.checkpoint, map_location=device)
    if not isinstance(checkpoint, dict):
        raise RuntimeError("Checkpoint invalide : le contenu n'est pas un dictionnaire.")
    target_state = checkpoint.get("target_encoder")
    if not isinstance(target_state, dict) or not target_state:
        raise KeyError("Checkpoint invalide : cle 'target_encoder' absente ou vide.")
    try:
        target_encoder.load_state_dict(target_state, strict=True)
    except RuntimeError as exc:
        raise RuntimeError(
            "Impossible de charger strictement target_encoder. Verifie que le YAML "
            "correspond a l'architecture du checkpoint. Aucun score ne sera calcule."
        ) from exc
    ckpt_epoch = int(checkpoint.get("epoch", -1))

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
        generator=torch.Generator().manual_seed(args.seed),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=(device.type == "cuda"),
    )

    logger.info(
        f"Checkpoint charge : {args.checkpoint} (epoch={ckpt_epoch})"
    )

    # Extraction des caractéristiques de l'ensemble train CIFAR-10.
    # Le split stratifié 45k/5k est effectué ensuite sur ces caractéristiques.
    train_feats_all, train_labels_all = extract_features(
        target_encoder,
        train_loader,
        device,
        use_bfloat16=use_bfloat16,
    )
    test_feats, test_labels = extract_features(
        target_encoder,
        test_loader,
        device,
        use_bfloat16=use_bfloat16,
    )

    train_idx, val_idx = stratified_train_val_split(
        train_labels_all,
        val_fraction=0.10,
        seed=args.seed,
    )

    train_feats = train_feats_all[train_idx]
    train_labels = train_labels_all[train_idx]
    val_feats = train_feats_all[val_idx]
    val_labels = train_labels_all[val_idx]

    logger.info(
        "Split Linear Probe : train=%d, validation=%d, test=%d",
        len(train_labels),
        len(val_labels),
        len(test_labels),
    )

    # Vérification de la stratification.
    train_counts = torch.bincount(train_labels, minlength=10)
    val_counts = torch.bincount(val_labels, minlength=10)
    logger.info("Répartition train par classe : %s", train_counts.tolist())
    logger.info("Répartition validation par classe : %s", val_counts.tolist())

    # Diagnostic anti-collapse sur le train (pas sur le test).
    ac = anti_collapse_report(train_feats)
    logger.info("--- Diagnostic anti-collapse (train) ---")
    logger.info(
        "Std/dim (moy / min / max) : %.5f / %.5f / %.5f",
        ac["mean_std_per_dim"],
        ac["min_std_per_dim"],
        ac["max_std_per_dim"],
    )
    logger.info("Norme L2 moyenne          : %.4f", ac["mean_l2_norm"])
    logger.info(
        "Cos-sim moyenne hors diag : %+.4f",
        ac["mean_offdiag_cos_sim"],
    )

    # k-NN : référence constituée uniquement des 45 000 exemples train.
    knn_acc = eval_knn(
        train_feats,
        train_labels,
        test_feats,
        test_labels,
        k=args.knn_k,
    )
    logger.info(
        "k-NN (k=%d, cosinus) Top-1 test : %.2f%%",
        args.knn_k,
        knn_acc,
    )

    # Linear Probe : entraînement sur 45k, sélection sur 5k validation,
    # puis une seule évaluation finale sur les 10k exemples test.
    probe_results = eval_linear_probe(
        train_feats,
        train_labels,
        val_feats,
        val_labels,
        test_feats,
        test_labels,
        device=device,
        epochs=args.probe_epochs,
        lr=args.probe_lr,
        seed=args.seed,
    )

    logger.info(
        "Linear Probe : meilleure époque=%d, validation Top-1=%.2f%%, "
        "test Top-1=%.2f%%",
        probe_results["best_epoch"],
        probe_results["val_accuracy"],
        probe_results["test_accuracy"],
    )

    # Métriques détaillées calculées une seule fois sur le test final.
    y_true = probe_results["test_labels"].numpy()
    y_pred = probe_results["test_predictions"].numpy()
    metrics = compute_classification_metrics(y_true, y_pred)

    logger.info("--- Métriques de classification (test) ---")
    logger.info("Accuracy Top-1 : %.2f%%", 100.0 * metrics["accuracy_top1"])
    logger.info("Macro-Precision : %.4f", metrics["macro_precision"])
    logger.info("Macro-Recall    : %.4f", metrics["macro_recall"])
    logger.info("Macro-F1        : %.4f", metrics["macro_f1"])
    logger.info("Métriques par classe :")
    for row in metrics["per_class"]:
        logger.info(
            "%-12s precision=%.4f recall=%.4f f1=%.4f support=%d",
            row["class"], row["precision"], row["recall"], row["f1"], row["support"]
        )

    prefix = args.metrics_prefix or os.path.splitext(os.path.basename(args.checkpoint))[0]
    paths = save_classification_metrics(metrics, args.metrics_dir, prefix)
    logger.info("Métriques sauvegardées : %s", paths[0])
    logger.info("Scores par classe sauvegardés : %s", paths[1])
    logger.info("Matrice de confusion sauvegardée : %s", paths[2])



if __name__ == "__main__":
    main()
