from common import get_root, load_metrics, save, CLASSES, VEHICLES, GROUPED_CLASSES
import matplotlib.pyplot as plt
import numpy as np

root = get_root()
metrics = load_metrics(root)

wanted = [("base_blocks", "I-JEPA — Base blocks"), ("supervised", "ViT-Tiny supervisé")]
available = [(k, t) for k, t in wanted if k in metrics and "confusion_matrix" in metrics[k]]
if not available:
    raise FileNotFoundError("Matrices de confusion absentes des fichiers JSON.")

order_idx = [CLASSES.index(c) for c in GROUPED_CLASSES]
vehicle_set = set(VEHICLES)


def prepare_matrix(raw_cm):
    m = np.asarray(raw_cm, dtype=float)
    if m.shape != (10, 10):
        raise ValueError(f"Matrice de confusion de forme inattendue : {m.shape}")
    reordered = m[np.ix_(order_idx, order_idx)]
    acc = 100.0 * np.trace(reordered) / max(reordered.sum(), 1.0)
    row_sums = reordered.sum(axis=1, keepdims=True)
    pct = 100.0 * np.divide(reordered, row_sums, out=np.zeros_like(reordered), where=row_sums != 0)
    return reordered, pct, acc


def intra_group_error_share(reordered):
    total_err = 0.0
    intra_err = 0.0
    for i, true_cls in enumerate(GROUPED_CLASSES):
        for j, pred_cls in enumerate(GROUPED_CLASSES):
            if i == j:
                continue
            total_err += reordered[i, j]
            if (true_cls in vehicle_set) == (pred_cls in vehicle_set):
                intra_err += reordered[i, j]
    return 100.0 * intra_err / total_err if total_err > 0 else float("nan")


n_panels = len(available)
fig = plt.figure(figsize=(7.2 * n_panels + 0.9, 6.8))
width_ratios = [1.0] * n_panels + [0.045]
gs = fig.add_gridspec(1, n_panels + 1, width_ratios=width_ratios, wspace=0.28)
axes = [fig.add_subplot(gs[0, i]) for i in range(n_panels)]
cax = fig.add_subplot(gs[0, n_panels])

last_im = None
for ax, (key, base_title) in zip(axes, available):
    raw_reordered, pct, acc = prepare_matrix(metrics[key]["confusion_matrix"])
    intra_pct = intra_group_error_share(raw_reordered)
    print(f"{base_title}: accuracy={acc:.2f} %, erreurs intra-groupe={intra_pct:.2f} %")

    last_im = ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
    ax.set_title(f"{base_title} ({acc:.2f} %)", fontsize=12, weight="bold", pad=10)
    ax.set_xticks(np.arange(10), [c.capitalize() for c in GROUPED_CLASSES], rotation=45, ha="right")
    ax.set_yticks(np.arange(10), [c.capitalize() for c in GROUPED_CLASSES])
    ax.set_xlabel("Classe prédite")
    ax.set_ylabel("Classe réelle")

    ax.set_xticks(np.arange(-0.5, 10, 1), minor=True)
    ax.set_yticks(np.arange(-0.5, 10, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.7)
    ax.tick_params(which="minor", bottom=False, left=False)

    for i in range(10):
        for j in range(10):
            val = pct[i, j]
            ax.text(
                j, i, f"{val:.0f}", ha="center", va="center",
                fontsize=7.2, color="white" if val > 55 else "#17202A",
            )

    # Separation entre les 4 vehicules (0..3) et les 6 animaux (4..9)
    ax.axvline(3.5, color="#D35400", linewidth=2.0)
    ax.axhline(3.5, color="#D35400", linewidth=2.0)

cbar = fig.colorbar(last_im, cax=cax)
cbar.set_label("Pourcentage par classe réelle (%)")

fig.suptitle("Matrices de confusion comparées (normalisées par classe réelle)", fontsize=14, weight="bold", y=0.98)
fig.text(
    0.49, 0.01,
    "Classes ordonnées en deux blocs analytiques : 4 véhicules (haut/gauche) puis 6 animaux (bas/droite), séparés par les traits orange.",
    ha="center", fontsize=8.5, color="#444444",
)
fig.subplots_adjust(left=0.07, right=0.93, bottom=0.19, top=0.86)
save(fig, root, "05_matrices_confusion.png")