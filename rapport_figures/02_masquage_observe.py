from common import get_root, load_training_log, save, RUNS, LABELS, COLORS
import matplotlib.pyplot as plt
import numpy as np

root = get_root()
fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
data = {"mask-A": {}, "mask-B": {}}

for run in RUNS:
    df = load_training_log(root, run)
    if df is not None:
        for col in data:
            data[col][run] = df[col].dropna().astype(float).to_numpy()

panels = [
    (axes[0], "mask-A", "A. Tokens de contexte visibles (mask-A)", True),
    (axes[1], "mask-B", "B. Tokens par bloc cible (mask-B, 1 bloc / 3)", False),
]

for ax, col, title, show_pct in panels:
    runs_present = [r for r in RUNS if r in data[col] and len(data[col][r]) > 0]
    if not runs_present:
        ax.text(
            0.5, 0.5,
            "CSV d'entraînement introuvable.\nAttendu : logs/ablations_masking/<run>/*.csv",
            ha="center", va="center", transform=ax.transAxes,
        )
        ax.set_axis_off()
        continue

    labels = [LABELS[r] for r in runs_present]
    means = [float(np.mean(data[col][r])) for r in runs_present]
    stds = [float(np.std(data[col][r])) for r in runs_present]
    colors = [COLORS[r] for r in runs_present]
    x = np.arange(len(runs_present))

    ax.bar(x, means, yerr=stds, capsize=4, color=colors, alpha=0.9, edgecolor="#222222", linewidth=0.6)
    ymax = max(m + s for m, s in zip(means, stds))
    ax.set_ylim(0, ymax * 1.24)

    for idx, (m, s) in enumerate(zip(means, stds)):
        pct = 100.0 * m / 64.0
        txt = f"{m:.1f}\n({pct:.1f} %)" if show_pct else f"{m:.2f}\n({pct:.1f} %)"
        ax.text(idx, m + s + ymax * 0.03, txt, ha="center", va="bottom", fontsize=8.5, weight="bold")

    ax.set_xticks(x, labels, rotation=15, ha="right")
    ax.set_ylabel("Nombre moyen de patches (sur 64)")
    ax.set_title(title, fontsize=11.5, weight="bold")
    ax.grid(axis="y", alpha=0.25)

fig.suptitle("Masquage effectivement échantillonné pendant l'entraînement (grille 8 x 8)", fontsize=14, weight="bold")
fig.text(
    0.5, 0.01,
    "Grille CIFAR-10 : 8 x 8 = 64 patches (patch_size = 4). Barres d'erreur : +/- 1 écart-type sur les 19 500 itérations. "
    "Avec allow_overlap = False, l'exclusion des 3 blocs cibles réduit le contexte réel (mask-A).",
    ha="center", fontsize=8.5, color="#444444",
)
fig.tight_layout(rect=[0, 0.05, 1, 0.93])
save(fig, root, "02_masquage_observe.png")