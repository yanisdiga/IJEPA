from pathlib import Path
import argparse
import json
import pandas as pd
import matplotlib.pyplot as plt

RUNS = ["small_blocks", "base_blocks", "large_blocks", "high_mask_rate"]
LABELS = {
    "small_blocks": "Small blocks",
    "base_blocks": "Base blocks",
    "large_blocks": "Large blocks",
    "high_mask_rate": "High mask rate",
    "supervised": "Supervisé",
}
COLORS = {
    "small_blocks": "#2ca02c",
    "base_blocks": "#1f77b4",
    "large_blocks": "#ff7f0e",
    "high_mask_rate": "#d62728",
    "supervised": "#9467bd",
}
CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]
VEHICLES = ["ship", "automobile", "airplane", "truck"]
ANIMALS = ["frog", "horse", "deer", "dog", "bird", "cat"]
GROUPED_CLASSES = VEHICLES + ANIMALS


def get_root():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--root", default=None)
    args, _ = parser.parse_known_args()
    if args.root is not None:
        return Path(args.root).expanduser().resolve()
    cwd = Path(".").resolve()
    if (cwd / "logs").exists():
        return cwd
    script_parent = Path(__file__).resolve().parents[1]
    if (script_parent / "logs").exists():
        return script_parent
    return cwd


def out_dir(root):
    path = root / "rapport_figures_sorties"
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def metric_path(root, run):
    return root / "logs" / "ablations_masking" / "evaluation" / f"{run}_ep50_metrics.json"


def supervised_metrics_path(root):
    return root / "logs" / "cifar10_supervised" / "test_metrics.json"


def supervised_csv_path(root):
    return root / "logs" / "supervised_vittiny_cifar10.csv"


def load_metrics(root):
    data = {}
    for run in RUNS:
        path = metric_path(root, run)
        if path.exists():
            data[run] = read_json(path)
        else:
            print(f"[AVERTISSEMENT] Fichier absent : {path}")
    sp = supervised_metrics_path(root)
    if sp.exists():
        data["supervised"] = read_json(sp)
    else:
        print(f"[AVERTISSEMENT] Fichier absent : {sp}")
    return data


def load_summary(root):
    path = root / "logs" / "ablations_masking" / "summary.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"Résumé introuvable : {path}\n"
            "Chemin attendu : logs/ablations_masking/summary.csv"
        )
    df = pd.read_csv(path)
    required = {"run_name", "loss", "std_dim", "cos_sim", "knn_top1", "linear_probe_top1"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Colonnes manquantes dans {path} : {sorted(missing)}")
    return df


def load_training_log(root, run):
    folder = root / "logs" / "ablations_masking" / run
    candidates = sorted(p for p in folder.glob("*.csv") if "r0" in p.name)
    for path in candidates:
        try:
            df = pd.read_csv(path)
            if {"epoch", "loss", "mask-A", "mask-B"}.issubset(df.columns):
                return df
        except Exception:
            pass
    return None


def save(fig, root, filename):
    path = out_dir(root) / filename
    fig.savefig(path, dpi=240, bbox_inches="tight")
    plt.close(fig)
    print(f"Figure enregistrée : {path}")