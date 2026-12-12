from common import (
    get_root, load_summary, read_json, save,
    supervised_metrics_path, supervised_csv_path,
    RUNS, LABELS, COLORS,
)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

root = get_root()
df = load_summary(root)

rows = []
for run in RUNS:
    sub = df[df["run_name"].astype(str).str.startswith(run)]
    if not sub.empty:
        rows.append((run, LABELS[run], sub.iloc[0]))

if not rows:
    raise RuntimeError("Aucune ligne I-JEPA trouvée dans summary.csv.")

# Charge les resultats de la baseline supervisee
sup_metrics_file = supervised_metrics_path(root)
if sup_metrics_file.exists():
    sup_metrics = read_json(sup_metrics_file)
    supervised_test = float(sup_metrics["test_top1"])
    best_epoch = int(sup_metrics["best_epoch"])
    best_val = float(sup_metrics["best_val_top1"])
else:
    comp_file = root / "logs" / "comparaison_cifar10.csv"
    if not comp_file.exists():
        raise FileNotFoundError("Ni test_metrics.json ni comparaison_cifar10.csv n'ont été trouvés.")
    comp = pd.read_csv(comp_file)
    sup_row = comp[comp["name"].astype(str).str.contains("supervised", case=False)]
    supervised_test = float(sup_row.iloc[0]["supervised_test_top1"])
    best_epoch, best_val = None, None

sup_csv_file = supervised_csv_path(root)
sup_df = pd.read_csv(sup_csv_file) if sup_csv_file.exists() else None

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5.8))

# Panneau A : k-NN, Linear Probe et ligne de reference supervisee
run_keys = [r[0] for r in rows]
labels = [r[1] for r in rows]
knn = [float(r[2]["knn_top1"]) for r in rows]
lp = [float(r[2]["linear_probe_top1"]) for r in rows]
x = np.arange(len(labels))
w = 0.35

b1 = ax1.bar(x - w / 2, knn, width=w, label="k-NN (k=20)", color="#72A0C1")
b2 = ax1.bar(x + w / 2, lp, width=w, label="Linear Probe", color="#2F6690")
ax1.bar_label(b1, fmt="%.2f", padding=3, fontsize=8.3)
ax1.bar_label(b2, fmt="%.2f", padding=3, fontsize=8.3)

ax1.axhline(
    supervised_test, color=COLORS["supervised"], linestyle="--", linewidth=2.0,
    label=f"ViT supervisé (test) : {supervised_test:.2f} %",
)

if "base_blocks" in run_keys:
    base_lp = lp[run_keys.index("base_blocks")]
    gap = supervised_test - base_lp
    ax1.text(
        0.02, 0.96, f"Écart Supervisé - Base LP : +{gap:.2f} pts",
        transform=ax1.transAxes, ha="left", va="top", fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.9, edgecolor="#cccccc"),
    )

ax1.set_xticks(x, labels, rotation=15, ha="right")
ax1.set_ylim(0, 94)
ax1.set_ylabel("Accuracy Top-1 test (%)")
ax1.set_title("A. Représentations I-JEPA vs référence supervisée", fontsize=11.5, weight="bold")
ax1.grid(axis="y", alpha=0.25)
ax1.legend(fontsize=8.5, loc="upper right")

# Panneau B : convergence de la baseline supervisee et selection sur validation
if sup_df is not None and {"epoch", "train_loss", "val_top1"}.issubset(sup_df.columns):
    ax2.plot(sup_df["epoch"], sup_df["train_loss"], color="#4C78A8", linewidth=2.0, label="Train loss")
    ax2.set_xlabel("Époque")
    ax2.set_ylabel("Train loss (Cross-Entropy)", color="#4C78A8")
    ax2.tick_params(axis="y", labelcolor="#4C78A8")
    ax2.grid(alpha=0.25)

    ax2b = ax2.twinx()
    ax2b.plot(
        sup_df["epoch"], sup_df["val_top1"],
        color="#F58518", linewidth=2.0, marker="o", markersize=2.8,
        label="Validation Top-1 (%)",
    )
    ax2b.set_ylabel("Validation Top-1 (%)", color="#F58518")
    ax2b.tick_params(axis="y", labelcolor="#F58518")
    ax2b.set_ylim(35, 82)

    if best_epoch is not None and best_val is not None:
        ax2b.axvline(best_epoch, color="#555555", linestyle="--", linewidth=1.3)
        ax2b.scatter([best_epoch], [best_val], color="#F58518", edgecolor="black", s=55, zorder=5)
        ax2b.annotate(
            f"Meilleur checkpoint\nÉpoque {best_epoch} : val {best_val:.2f} %\nTest final : {supervised_test:.2f} %",
            xy=(best_epoch, best_val), xytext=(-135, -62), textcoords="offset points",
            arrowprops=dict(arrowstyle="->", color="#444444"), fontsize=8.3,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="white", edgecolor="#cccccc", alpha=0.95),
        )

    lines1, labels1 = ax2.get_legend_handles_labels()
    lines2, labels2 = ax2b.get_legend_handles_labels()
    ax2.legend(lines1 + lines2, labels1 + labels2, fontsize=8.5, loc="center right")
    ax2.set_title("B. Convergence du ViT-Tiny supervisé (sélection sur validation)", fontsize=11.5, weight="bold")
else:
    ax2.text(0.5, 0.5, "CSV supervisé introuvable.", ha="center", va="center", transform=ax2.transAxes)
    ax2.set_axis_off()

fig.suptitle("Bilan global des performances sur CIFAR-10 (50 époques, seed = 42)", fontsize=14, weight="bold")
fig.text(
    0.5, 0.01,
    "Protocole commun : ViT-Tiny (patch_size = 4), split stratifié 45k train / 5k validation / 10k test. "
    "I-JEPA est évalué avec encodeur gelé + sonde linéaire ; la baseline est entraînée de bout en bout en supervisé.",
    ha="center", fontsize=8.5, color="#444444",
)
fig.tight_layout(rect=[0, 0.05, 1, 0.93])
save(fig, root, "03_comparaison_performances.png")