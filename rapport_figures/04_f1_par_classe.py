from common import (
    get_root, load_metrics, save,
    RUNS, LABELS, COLORS, VEHICLES, ANIMALS, GROUPED_CLASSES,
)
import matplotlib.pyplot as plt
import numpy as np

root = get_root()
metrics = load_metrics(root)

models = [r for r in RUNS if r in metrics]
if "supervised" in metrics:
    models.append("supervised")
if not models:
    raise FileNotFoundError("Aucun fichier de métriques JSON trouvé.")

fig, ax = plt.subplots(figsize=(12, 6.8))
y = np.arange(len(GROUPED_CLASSES))
offsets = np.linspace(-0.26, 0.26, len(models))

for off, model in zip(offsets, models):
    lookup = {item["class"]: float(item["f1"]) for item in metrics[model].get("per_class", [])}
    vals = [lookup.get(c, np.nan) for c in GROUPED_CLASSES]
    ax.scatter(
        vals, y + off, s=55,
        label=LABELS[model], color=COLORS[model],
        edgecolor="white", linewidth=0.6, zorder=3,
    )

# Ligne separatrice entre les 4 vehicules (y=0..3) et les 6 animaux (y=4..9)
ax.axhline(3.5, color="#555555", linestyle="--", linewidth=1.3, zorder=2)
ax.text(0.36, 3.35, "Véhicules", ha="left", va="bottom", fontsize=9.5, weight="bold", color="#333333")
ax.text(0.36, 3.68, "Animaux", ha="left", va="top", fontsize=9.5, weight="bold", color="#333333")

ax.set_yticks(y, [c.capitalize() for c in GROUPED_CLASSES])
ax.set_ylim(-0.6, len(GROUPED_CLASSES) - 0.4)
ax.invert_yaxis()
ax.set_xlim(0.35, 0.90)
ax.set_xlabel("F1-score par classe (jeu de test)")
ax.set_title("F1-score par classe CIFAR-10 : regroupement Véhicules vs Animaux", fontsize=13, weight="bold")
ax.grid(axis="both", alpha=0.25)
ax.legend(ncol=len(models), loc="upper center", bbox_to_anchor=(0.5, -0.10), frameon=True, fontsize=9)

print("Écart moyen F1 (Véhicules - Animaux) :")
for model in models:
    lookup = {item["class"]: float(item["f1"]) for item in metrics[model].get("per_class", [])}
    v_mean = np.mean([lookup[c] for c in VEHICLES])
    a_mean = np.mean([lookup[c] for c in ANIMALS])
    print(f"  {LABELS[model]:15s}: véhicules={v_mean:.4f}, animaux={a_mean:.4f}, écart={v_mean - a_mean:+.4f}")

fig.tight_layout()
save(fig, root, "04_f1_par_classe.png")