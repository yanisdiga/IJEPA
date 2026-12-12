from common import get_root, load_summary, load_training_log, save, RUNS, LABELS, COLORS
import matplotlib.pyplot as plt
import numpy as np

root = get_root()
summary = load_summary(root)

fig, axes = plt.subplots(1, 2, figsize=(14.5, 5.6))

# Panneau A : courbes de loss moyenne par epoque
has_curve = False
for run in RUNS:
    df = load_training_log(root, run)
    if df is not None and not df.empty:
        curve = df.groupby("epoch", as_index=False)["loss"].mean()
        axes[0].plot(
            curve["epoch"], curve["loss"],
            label=LABELS[run], color=COLORS[run], linewidth=2.0,
        )
        has_curve = True

if has_curve:
    axes[0].set_title("A. Évolution de la loss moyenne par époque", fontsize=11.5, weight="bold")
    axes[0].set_xlabel("Époque")
    axes[0].set_ylabel("Loss Smooth L1")
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=9)
else:
    axes[0].text(
        0.5, 0.5,
        "Journaux d'entraînement CSV absents.\nAucune courbe temporelle n'est interpolée.",
        ha="center", va="center", transform=axes[0].transAxes,
    )
    axes[0].set_axis_off()

# Panneau B : diagnostics latents finaux (ordre logique croissant)
rows = []
for run in RUNS:
    match = summary[summary["run_name"].astype(str).str.startswith(run)]
    if not match.empty:
        rows.append((
            LABELS[run],
            float(match.iloc[0]["std_dim"]),
            float(match.iloc[0]["cos_sim"]),
        ))

if rows:
    names = [r[0] for r in rows]
    stds = [r[1] for r in rows]
    coss = [r[2] for r in rows]
    x = np.arange(len(names))
    w = 0.36

    b1 = axes[1].bar(x - w / 2, stds, width=w, label="Std/dim", color="#4C78A8")
    b2 = axes[1].bar(x + w / 2, coss, width=w, label="Cos-sim hors diagonale", color="#F58518")
    axes[1].bar_label(b1, fmt="%.3f", padding=3, fontsize=8.5)
    axes[1].bar_label(b2, fmt="%.3f", padding=3, fontsize=8.5)

    axes[1].set_xticks(x, names, rotation=15, ha="right")
    axes[1].set_ylim(0, max(max(stds), max(coss)) * 1.22)
    axes[1].set_ylabel("Valeur de l'indicateur")
    axes[1].set_title("B. Diagnostics géométriques des représentations (train)", fontsize=11.5, weight="bold")
    axes[1].legend(fontsize=9, loc="upper left")
    axes[1].grid(axis="y", alpha=0.25)

fig.suptitle("Dynamique du pré-entraînement I-JEPA et diagnostics latents", fontsize=14, weight="bold")
fig.text(
    0.5, 0.01,
    "Note : Std/dim et la similarité cosinus hors diagonale sont calculés sur les embeddings du split train (45 000 images) ; "
    "une loss faible associée à une cos-sim élevée signale un resserrement de l'espace latent.",
    ha="center", fontsize=8.5, color="#444444",
)
fig.tight_layout(rect=[0, 0.05, 1, 0.94])
save(fig, root, "01_dynamique_pretraining.png")