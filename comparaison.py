import argparse
import csv
import json
import os
import re
import subprocess
import sys


def parse_eval_output(output):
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


def read_csv(path):
    if not os.path.isfile(path):
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    parser = argparse.ArgumentParser(description="Consolidate CIFAR-10 I-JEPA ablations and supervised baseline")
    parser.add_argument("--summary", default="logs/ablations_masking/summary.csv")
    parser.add_argument("--re-eval", action="store_true", help="Réévaluer les checkpoints I-JEPA")
    parser.add_argument("--out-csv", default="logs/comparaison_cifar10.csv")
    parser.add_argument("--out-json", default="logs/comparaison_cifar10.json")
    parser.add_argument("--supervised-csv", default="logs/supervised_vittiny_cifar10.csv")
    parser.add_argument("--supervised-metrics", default="logs/cifar10_supervised/test_metrics.json")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--metrics-dir", default="logs/comparison_reeval")
    args = parser.parse_args()

    rows = read_csv(args.summary)
    results = []
    for raw in rows:
        row = {
            "name": raw.get("run_name", ""),
            "epochs": raw.get("epochs", ""),
            "loss": raw.get("loss", ""),
            "std_dim": raw.get("std_dim", ""),
            "cos_sim": raw.get("cos_sim", ""),
            "knn_top1": raw.get("knn_top1", ""),
            "ijepa_linear_probe_top1": raw.get("ijepa_linear_probe_top1", raw.get("linear_probe_top1", "")),
            "supervised_test_top1": "",
            "macro_f1": raw.get("macro_f1", ""),
            "seed": raw.get("seed", ""),
            "checkpoint": raw.get("checkpoint", ""),
            "config": raw.get("config", ""),
        }
        if args.re_eval and row["checkpoint"] and row["config"]:
            os.makedirs(args.metrics_dir, exist_ok=True)
            safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", row["name"] or "run")
            cmd = [sys.executable, "-u", "-m", "src.eval_cifar10", "--fname", row["config"],
                   "--checkpoint", row["checkpoint"], "--seed", str(args.seed),
                   "--metrics-dir", args.metrics_dir, "--metrics-prefix", safe_name]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
            parsed = parse_eval_output((proc.stdout or "") + "\n" + (proc.stderr or ""))
            for key, value in parsed.items():
                if value:
                    target_key = "ijepa_linear_probe_top1" if key == "linear_probe_top1" else key
                    row[target_key] = value
        results.append(row)

    # Baseline supervisée : le nouveau script écrit test_top1 une seule fois,
    # sur la ligne de l'époque sélectionnée avec la validation.
    supervised_rows = read_csv(args.supervised_csv)
    supervised_test_values = [r.get("test_top1", "").strip() for r in supervised_rows if r.get("test_top1", "").strip()]
    if supervised_rows and supervised_test_values:
        baseline = {
            "name": "supervised_vit_tiny",
            "epochs": str(sum(1 for r in supervised_rows if str(r.get("epoch", "")).isdigit())),
            "loss": "",
            "std_dim": "",
            "cos_sim": "",
            "knn_top1": "",
            "ijepa_linear_probe_top1": "",
            "supervised_test_top1": supervised_test_values[-1],
            "macro_f1": "",
            "seed": "",
            "checkpoint": "logs/cifar10_supervised/best_supervised.pth.tar",
            "config": args.supervised_csv,
        }
        if os.path.isfile(args.supervised_metrics):
            with open(args.supervised_metrics, encoding="utf-8") as f:
                metrics = json.load(f)
            baseline["macro_f1"] = f"{metrics.get('macro_f1', '')}"
            baseline["best_epoch"] = metrics.get("best_epoch", "")
            baseline["seed"] = metrics.get("seed", "")
        results.append(baseline)

    headers = ["name", "epochs", "loss", "std_dim", "cos_sim", "knn_top1", "ijepa_linear_probe_top1", "supervised_test_top1", "macro_f1", "seed", "checkpoint", "config"]
    display_headers = ["Run", "Ep", "Loss", "Std/dim", "Cos-sim", "k-NN Top-1 %", "I-JEPA LP %", "Supervised %", "Macro-F1", "Seed"]
    display_rows = []
    for r in results:
        display_rows.append([
            str(r.get("name", "")), str(r.get("epochs", "")), str(r.get("loss", "")),
            str(r.get("std_dim", "")), str(r.get("cos_sim", "")),
            str(r.get("knn_top1", "")), str(r.get("ijepa_linear_probe_top1", "")),
            str(r.get("supervised_test_top1", "")), str(r.get("macro_f1", "")), str(r.get("seed", "")),
        ])
    widths = [max(len(display_headers[i]), max((len(row[i]) for row in display_rows), default=0)) for i in range(len(display_headers))]
    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    print(sep)
    print("| " + " | ".join(display_headers[i].ljust(widths[i]) for i in range(len(widths))) + " |")
    print(sep)
    for row in display_rows:
        print("| " + " | ".join(row[i].ljust(widths[i]) for i in range(len(widths))) + " |")
    print(sep)

    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows([{k: r.get(k, "") for k in headers} for r in results])
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"Comparaison sauvegardée : {args.out_csv} et {args.out_json}")


if __name__ == "__main__":
    main()
