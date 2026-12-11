import argparse
import csv
import json
import os
import re
import subprocess
import sys
import yaml


def parse_eval_output(stdout_text):
    loss_match = re.findall(r"avg\.\s*loss\s+([0-9]*\.?[0-9]+)", stdout_text, flags=re.IGNORECASE)
    std_match = re.findall(r"std/dim[^0-9]*([0-9]*\.?[0-9]+)", stdout_text, flags=re.IGNORECASE)
    cos_match = re.findall(r"cos-sim\s+moyenne\s+hors\s+diag\s*[:=]\s*([+-]?[0-9]*\.?[0-9]+)", stdout_text, flags=re.IGNORECASE)
    knn_match = re.findall(r"k-?nn[^0-9]*([0-9]*\.?[0-9]+)\s*%", stdout_text, flags=re.IGNORECASE)
    lp_match = re.findall(r"linear\s*probe[^0-9]*([0-9]*\.?[0-9]+)\s*%", stdout_text, flags=re.IGNORECASE)

    return {
        "loss": loss_match[-1] if loss_match else "",
        "std_dim": std_match[-1] if std_match else "",
        "cos_sim": cos_match[-1] if cos_match else "",
        "knn_top1": knn_match[-1] if knn_match else "",
        "linear_probe_top1": lp_match[-1] if lp_match else "",
    }


def last_loss_from_train_csv(run_dir, write_tag):
    if not run_dir or not write_tag:
        return ""
    csv_path = os.path.join(run_dir, f"{write_tag}_r0.csv")
    if not os.path.isfile(csv_path):
        return ""
    last_epoch_losses = []
    target_epoch = None
    with open(csv_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                ep = int(row["epoch"])
                val = float(row["loss"])
            except (KeyError, ValueError, TypeError):
                continue
            if target_epoch is None or ep > target_epoch:
                target_epoch = ep
                last_epoch_losses = [val]
            elif ep == target_epoch:
                last_epoch_losses.append(val)
    if last_epoch_losses:
        return f"{sum(last_epoch_losses) / len(last_epoch_losses):.3f}"
    return ""


def load_summary_rows(summary_path):
    if not os.path.isfile(summary_path):
        return []
    rows = []
    with open(summary_path, "r", newline="") as f:
        reader = csv.DictReader(f)
        for r in reader:
            rows.append(dict(r))
    return rows


def enrich_rows(rows, re_eval=False):
    enriched = []
    for r in rows:
        row = {
            "name": r.get("run_name", ""),
            "epochs": "",
            "loss": (r.get("loss") or "").strip(),
            "std_dim": (r.get("std_dim") or "").strip(),
            "cos_sim": (r.get("cos_sim") or "").strip(),
            "knn_top1": (r.get("knn_top1") or "").strip(),
            "linear_probe_top1": (r.get("linear_probe_top1") or "").strip(),
            "checkpoint": (r.get("checkpoint") or "").strip(),
            "config": (r.get("config") or "").strip(),
        }

        cfg_path = row["config"]
        if cfg_path and os.path.isfile(cfg_path):
            with open(cfg_path, "r") as yf:
                cfg = yaml.safe_load(yf) or {}
            row["epochs"] = str(cfg.get("optimization", {}).get("epochs", ""))
            log_dir = cfg.get("logging", {}).get("folder", "")
            tag = cfg.get("logging", {}).get("write_tag", "")
            if not row["loss"]:
                row["loss"] = last_loss_from_train_csv(log_dir, tag)

        if re_eval and cfg_path and row["checkpoint"] and os.path.isfile(cfg_path) and os.path.isfile(row["checkpoint"]):
            cmd = [
                sys.executable, "-u", "-m", "src.eval_cifar10",
                "--fname", cfg_path,
                "--checkpoint", row["checkpoint"],
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
            out = (proc.stdout or "") + "\n" + (proc.stderr or "")
            parsed = parse_eval_output(out)
            for k, v in parsed.items():
                if v:
                    row[k] = v

        enriched.append(row)
    return enriched


def print_table(rows):
    headers = ["Modele / Run", "Ep", "Loss", "Std/dim", "Cos-sim", "k-NN Top-1", "Linear Probe Top-1"]
    table_rows = [
        [
            r["name"],
            r["epochs"] or "-",
            r["loss"] or "-",
            r["std_dim"] or "-",
            r["cos_sim"] or "-",
            f"{r['knn_top1']}%" if r["knn_top1"] and not r["knn_top1"].endswith("%") else (r["knn_top1"] or "-"),
            f"{r['linear_probe_top1']}%" if r["linear_probe_top1"] and not r["linear_probe_top1"].endswith("%") else (r["linear_probe_top1"] or "-"),
        ]
        for r in rows
    ]

    widths = [max(len(headers[i]), *(len(tr[i]) for tr in table_rows)) for i in range(len(headers))]
    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    fmt = "| " + " | ".join(f"{headers[i]:<{widths[i]}}" for i in range(len(headers))) + " |"

    print(sep)
    print(fmt)
    print(sep)
    for tr in table_rows:
        print("| " + " | ".join(f"{tr[i]:<{widths[i]}}" for i in range(len(headers))) + " |")
    print(sep)


def main():
    parser = argparse.ArgumentParser(description="Consolidate CIFAR-10 I-JEPA ablations and baselines")
    parser.add_argument("--summary", type=str, default="logs/ablations_masking/summary.csv")
    parser.add_argument("--re-eval", action="store_true", help="Re-executer eval_cifar10 pour remplir Std/dim et Cos-sim")
    parser.add_argument("--out-csv", type=str, default="logs/comparaison_cifar10.csv")
    parser.add_argument("--out-json", type=str, default="logs/comparaison_cifar10.json")
    args = parser.parse_args()

    raw_rows = load_summary_rows(args.summary)
    rows = enrich_rows(raw_rows, re_eval=args.re_eval)

    # Ajoute la baseline supervisee si son CSV est present
    sup_csv = "logs/supervised_vittiny_cifar10.csv"
    if os.path.isfile(sup_csv):
        with open(sup_csv, "r", newline="") as f:
            sup_rows = list(csv.DictReader(f))
        if sup_rows:
            last_sup = sup_rows[-1]
            best_acc = max(float(x["test_top1"]) for x in sup_rows if x.get("test_top1"))
            rows.append({
                "name": "supervised_vit_tiny_ref",
                "epochs": str(len(sup_rows)),
                "loss": last_sup.get("train_loss", ""),
                "std_dim": "",
                "cos_sim": "",
                "knn_top1": "",
                "linear_probe_top1": f"{best_acc:.2f}",
                "checkpoint": "logs/cifar10_supervised/best_supervised.pth.tar",
                "config": "supervised_cifar10.py",
            })

    print_table(rows)

    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    fieldnames = ["name", "epochs", "loss", "std_dim", "cos_sim", "knn_top1", "linear_probe_top1", "checkpoint", "config"]
    with open(args.out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    with open(args.out_json, "w") as f:
        json.dump(rows, f, indent=2)

    print(f"Tableau consolide sauvegarde : {args.out_csv} et {args.out_json}")


if __name__ == "__main__":
    main()