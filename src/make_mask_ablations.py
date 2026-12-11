import argparse
import copy
import os
import yaml

ABLATIONS = {
    "small_blocks": {
        "pred_mask_scale": [0.05, 0.10],
        "enc_mask_scale": [0.65, 0.85],
        "num_pred_masks": 3,
        "min_keep": 2,
    },
    "base_blocks": {
        "pred_mask_scale": [0.15, 0.20],
        "enc_mask_scale": [0.85, 1.0],
        "num_pred_masks": 4,
        "min_keep": 4,
    },
    "large_blocks": {
        "pred_mask_scale": [0.22, 0.28],
        "enc_mask_scale": [0.45, 0.65],
        "num_pred_masks": 2,
        "min_keep": 1,
    },
    "high_mask_rate": {
        "pred_mask_scale": [0.18, 0.25],
        "enc_mask_scale": [0.50, 0.70],
        "num_pred_masks": 3,
        "min_keep": 2,
    },
}


def main():
    parser = argparse.ArgumentParser(
        description="Generate YAML configs for masking and target block size ablations"
    )
    parser.add_argument(
        "--base-config",
        type=str,
        default="configs/cifar10/vittiny_patch4_ep100.yaml",
        help="Configuration YAML de base",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="configs/cifar10/ablations",
        help="Dossier de sortie des configurations d'ablation",
    )
    parser.add_argument(
        "--out-root",
        type=str,
        default="logs/ablations_masking",
        help="Dossier racine des logs pour chaque run d'ablation",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=50,
        help="Nombre d'epoques pour chaque run d'ablation",
    )
    args = parser.parse_args()

    with open(args.base_config, "r") as f:
        base_cfg = yaml.safe_load(f)

    os.makedirs(args.out_dir, exist_ok=True)

    for name, overrides in ABLATIONS.items():
        cfg = copy.deepcopy(base_cfg)

        cfg.setdefault("logging", {})
        cfg["logging"]["folder"] = os.path.join(args.out_root, name)
        cfg["logging"]["write_tag"] = f"ijepa-{name}"

        cfg.setdefault("optimization", {})
        cfg["optimization"]["epochs"] = args.epochs

        cfg.setdefault("mask", {})
        for key, value in overrides.items():
            cfg["mask"][key] = value

        out_path = os.path.join(args.out_dir, f"{name}_ep{args.epochs}.yaml")
        with open(out_path, "w") as f:
            yaml.safe_dump(cfg, f, sort_keys=False)
        print(f"Genere : {out_path} -> folder={cfg['logging']['folder']}")


if __name__ == "__main__":
    main()