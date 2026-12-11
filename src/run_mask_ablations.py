import argparse
import csv
import glob
import os
import re
import subprocess
import sys
import yaml


def run_cmd(cmd):
    print("EXEC:", " ".join(cmd))
    res = subprocess.run(cmd, check=True)
    return res.returncode


def find_checkpoint(search_dirs):
    patterns = ("*.pth.tar", "*.pth", "*.pt", "*.ckpt")
    candidates = []
    for d in search_dirs:
        if d and os.path.isdir(d):
            for pat in patterns:
                candidates.extend(glob.glob(os.path.join(d, pat)))
                candidates.extend(glob.glob(os.path.join(d, "**", pat), recursive=True))

    if not candidates:
        return None

    candidates.sort(key=lambda p: (
        0 if ("latest" in os.path.basename(p).lower() or "final" in os.path.basename(p).lower()) else 1,
        -os.path.getmtime(p),
    ))
    return candidates[0]


def parse_eval_metrics(stdout_text):
    loss_match = re.findall(r"loss[:\s=]+([0-9]*\.?[0-9]+)", stdout_text, flags=re.IGNORECASE)
    std_match = re.findall(r"std/dim[:\s=]+([0-9]*\.?[0-9]+)", stdout_text, flags=re.IGNORECASE)
    knn_match = re.findall(r"k-?nn[^0-9]*([0-9]*\.?[0-9]+)\s*%", stdout_text, flags=re.IGNORECASE)
    lp_match = re.findall(r"linear\s*probe[^0-9]*([0-9]*\.?[0-9]+)\s*%", stdout_text, flags=re.IGNORECASE)

    return {
        "loss": loss_match[-1] if loss_match else "",
        "std_dim": std_match[-1] if std_match else "",
        "knn_top1": knn_match[-1] if knn_match else "",
        "linear_probe_top1": lp_match[-1] if lp_match else "",
    }


def main():
    parser = argparse.ArgumentParser(description="Run training + evaluation across ablation configs")
    parser.add_argument("--configs-glob", type=str, default="configs/cifar10/ablations/*.yaml")
    parser.add_argument("--out-root", type=str, default="logs/ablations_masking")
    parser.add_argument("--skip-existing", action="store_true", help="Passer l'entrainement si un checkpoint existe deja")
    args = parser.parse_args()

    cfg_files = sorted(glob.glob(args.configs_glob))
    if not cfg_files:
        raise FileNotFoundError(f"Aucune config trouvee avec : {args.configs_glob}")

    os.makedirs(args.out_root, exist_ok=True)
    summary_path = os.path.join(args.out_root, "summary.csv")

    with open(summary_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["run_name", "config", "checkpoint", "loss", "std_dim", "knn_top1", "linear_probe_top1"])

        for cfg_path in cfg_files:
            with open(cfg_path, "r") as yf:
                cfg = yaml.safe_load(yf)

            run_name = os.path.splitext(os.path.basename(cfg_path))[0]
            base_name = run_name.split("_ep")[0]
            logging_cfg = cfg.get("logging", {})
            run_dir = logging_cfg.get("folder") or os.path.join(args.out_root, base_name)
            os.makedirs(run_dir, exist_ok=True)

            ckpt = find_checkpoint([run_dir, os.path.join(args.out_root, base_name)])
            if not (args.skip_existing and ckpt):
                run_cmd([
                    sys.executable, "-u", "-m", "src.train_cifar10",
                    "--fname", cfg_path,
                ])
                ckpt = find_checkpoint([run_dir, os.path.join(args.out_root, base_name)])

            if not ckpt:
                raise FileNotFoundError(f"Aucun checkpoint trouve pour {run_name} dans {run_dir}")

            eval_cmd = [
                sys.executable, "-u", "-m", "src.eval_cifar10",
                "--fname", cfg_path,
                "--checkpoint", ckpt,
            ]
            print("EXEC:", " ".join(eval_cmd))
            eval_proc = subprocess.run(
                eval_cmd,
                capture_output=True,
                text=True,
                check=True,
            )
            combined_out = (eval_proc.stdout or "") + "\n" + (eval_proc.stderr or "")
            print(combined_out)

            metrics = parse_eval_metrics(combined_out)
            writer.writerow([
                run_name,
                cfg_path,
                ckpt,
                metrics["loss"],
                metrics["std_dim"],
                metrics["knn_top1"],
                metrics["linear_probe_top1"],
            ])
            f.flush()

    print(f"Resume enregistre dans : {summary_path}")


if __name__ == "__main__":
    main()