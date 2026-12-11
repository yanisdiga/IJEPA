import argparse
import csv
import glob
import os
import re
import subprocess
import sys
import yaml
import tempfile
import torch


def last_epoch_loss(cfg):
    log_cfg = cfg.get("logging", {})
    folder, tag = log_cfg.get("folder"), log_cfg.get("write_tag")
    if not folder or not tag:
        return ""
    path = os.path.join(folder, f"{tag}_r0.csv")
    if not os.path.isfile(path):
        return ""
    latest_epoch, values = None, []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            try:
                epoch, loss = int(row["epoch"]), float(row["loss"])
            except (KeyError, ValueError, TypeError):
                continue
            if latest_epoch is None or epoch > latest_epoch:
                latest_epoch, values = epoch, [loss]
            elif epoch == latest_epoch:
                values.append(loss)
    return f"{sum(values) / len(values):.5f}" if values else ""


def parse_eval_metrics(output):
    patterns = {
        "std_dim": r"Std/dim\s*\(moy\s*/\s*min\s*/\s*max\)\s*:\s*([+-]?[0-9]*\.?[0-9]+)",
        "cos_sim": r"Cos-sim moyenne hors diag\s*:\s*([+-]?[0-9]*\.?[0-9]+)",
        "knn_top1": r"k-NN\s*\(k=\d+[^)]*\)\s*Top-1 test\s*:\s*([0-9]*\.?[0-9]+)\s*%",
        "linear_probe_top1": r"Linear Probe\s*:\s*.*?test Top-1\s*=\s*([0-9]*\.?[0-9]+)\s*%",
        "macro_f1": r"Macro-F1\s*:\s*([0-9]*\.?[0-9]+)",
    }
    result = {}
    for key, pattern in patterns.items():
        match = re.search(pattern, output, flags=re.IGNORECASE | re.DOTALL)
        result[key] = match.group(1) if match else ""
    return result



def checkpoint_is_complete(path, expected_epochs):
    """True only for a readable checkpoint with target weights and final epoch."""
    if not os.path.isfile(path):
        return False
    try:
        try:
            ckpt = torch.load(path, map_location="cpu", weights_only=False)
        except TypeError:
            ckpt = torch.load(path, map_location="cpu")
        if not isinstance(ckpt, dict):
            return False
        state = ckpt.get("target_encoder")
        return isinstance(state, dict) and bool(state) and int(ckpt.get("epoch", -1)) >= int(expected_epochs)
    except Exception as exc:
        print(f"Checkpoint ignore (lecture/validation impossible) : {path} ({exc})")
        return False


def merge_summary(path, fields, new_rows):
    """Merge by (run_name, seed, config); preserve previous experiments."""
    existing = {}
    if os.path.isfile(path):
        with open(path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                key = (row.get("run_name", ""), row.get("seed", ""), row.get("config", ""))
                existing[key] = row
    for row in new_rows:
        key = (row.get("run_name", ""), str(row.get("seed", "")), row.get("config", ""))
        existing[key] = row
    directory = os.path.dirname(path) or "."
    fd, tmp = tempfile.mkstemp(prefix="summary_", suffix=".csv", dir=directory)
    os.close(fd)
    try:
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows([{k: row.get(k, "") for k in fields} for row in existing.values()])
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp): os.remove(tmp)

def main():
    parser = argparse.ArgumentParser(description="Train/evaluate I-JEPA across CIFAR-10 ablation configs")
    parser.add_argument("--configs-glob", default="configs/cifar10/ablations/*.yaml")
    parser.add_argument("--out-root", default="logs/ablations_masking")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--probe-epochs", type=int, default=50)
    parser.add_argument("--skip-existing", action="store_true", help="Réutiliser le checkpoint latest existant")
    args = parser.parse_args()

    configs = sorted(glob.glob(args.configs_glob))
    if not configs:
        raise FileNotFoundError(f"Aucune configuration trouvée : {args.configs_glob}")
    os.makedirs(args.out_root, exist_ok=True)
    metrics_dir = os.path.join(args.out_root, "evaluation")
    os.makedirs(metrics_dir, exist_ok=True)
    summary_path = os.path.join(args.out_root, "summary.csv")
    fields = ["run_name", "config", "checkpoint", "seed", "epochs", "loss", "std_dim", "cos_sim", "knn_top1", "linear_probe_top1", "macro_f1"]

    new_rows = []
    for config_path in configs:
        with open(config_path, encoding="utf-8") as yf:
            cfg = yaml.safe_load(yf) or {}
        log_cfg = cfg.get("logging", {})
        run_dir = log_cfg.get("folder")
        tag = log_cfg.get("write_tag")
        if not run_dir or not tag:
            raise ValueError(f"logging.folder/write_tag manquant dans {config_path}")
        os.makedirs(run_dir, exist_ok=True)
        run_name = os.path.splitext(os.path.basename(config_path))[0]
        checkpoint = os.path.join(run_dir, f"{tag}-latest.pth.tar")

        expected_epochs = int(cfg.get("optimization", {}).get("epochs", 0))
        complete = checkpoint_is_complete(checkpoint, expected_epochs)
        if not (args.skip_existing and complete):
            train_cmd = [sys.executable, "-u", "-m", "src.train_cifar10", "--fname", config_path, "--seed", str(args.seed)]
            print("EXEC:", " ".join(train_cmd), flush=True)
            subprocess.run(train_cmd, check=True)
        if not checkpoint_is_complete(checkpoint, expected_epochs):
            raise RuntimeError(
                f"Checkpoint absent, incomplet ou incompatible : {checkpoint}. "
                f"Epoch attendu >= {expected_epochs}."
            )

        eval_cmd = [
            sys.executable, "-u", "-m", "src.eval_cifar10",
            "--fname", config_path, "--checkpoint", checkpoint,
            "--seed", str(args.seed), "--probe-epochs", str(args.probe_epochs),
            "--metrics-dir", metrics_dir, "--metrics-prefix", run_name,
        ]
        print("EXEC:", " ".join(eval_cmd), flush=True)
        proc = subprocess.run(eval_cmd, capture_output=True, text=True, check=True)
        output = (proc.stdout or "") + "\n" + (proc.stderr or "")
        print(output, flush=True)
        parsed = parse_eval_metrics(output)
        row = {
            "run_name": run_name,
            "config": config_path,
            "checkpoint": checkpoint,
            "seed": args.seed,
            "epochs": cfg.get("optimization", {}).get("epochs", ""),
            "loss": last_epoch_loss(cfg),
            **parsed,
        }
        new_rows.append(row)

    merge_summary(summary_path, fields, new_rows)
    print(f"Résumé fusionné (anciens résultats conservés) : {summary_path}")


if __name__ == "__main__":
    main()
