from common import get_root, save
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

root = get_root()

PAD = 0.008


def box(ax, xy, wh, title, subtitle="", face="#F4F6F8", edge="#34495E",
        title_color="#17202A", fs=10.5):
    x, y = xy
    w, h = wh
    patch = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad={PAD},rounding_size=0.018",
        linewidth=1.5, edgecolor=edge, facecolor=face, zorder=2,
    )
    ax.add_patch(patch)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center",
                fontsize=fs, weight="bold", color=title_color, zorder=3)
        ax.text(x + w / 2, y + h * 0.27, subtitle, ha="center", va="center",
                fontsize=8.3, color="#34495E", zorder=3)
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center",
                fontsize=fs, weight="bold", color=title_color, zorder=3)
    return (x - PAD, y - PAD, x + w + PAD, y + h + PAD)


def arrow(ax, start, end, label=None, color="#34495E", style="-", rad=0.0,
          label_pos=None, lw=1.6):
    ar = FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=13,
        linewidth=lw, color=color, linestyle=style,
        connectionstyle=f"arc3,rad={rad}", zorder=4,
    )
    ax.add_patch(ar)
    if label:
        lx, ly = label_pos if label_pos is not None else (
            (start[0] + end[0]) / 2, (start[1] + end[1]) / 2
        )
        ax.text(
            lx, ly, label, fontsize=8.3, ha="center", va="center", color=color,
            bbox=dict(facecolor="white", edgecolor="none", pad=1.8, alpha=0.95),
            zorder=5,
        )


fig = plt.figure(figsize=(15.5, 8.2))
gs = fig.add_gridspec(2, 1, height_ratios=[2.55, 1.15], hspace=0.14)

# Panneau A : pre-entrainement auto-supervise I-JEPA
ax = fig.add_subplot(gs[0])
ax.set_xlim(0.0, 1.0)
ax.set_ylim(0.0, 1.0)
ax.axis("off")
ax.set_title("A. Pré-entraînement auto-supervisé I-JEPA (prédiction dans l'espace latent)",
             fontsize=13.5, weight="bold", pad=10)

b_img = box(ax, (0.015, 0.39), (0.135, 0.24), "Image CIFAR-10", "32 x 32 | grille 8 x 8", face="#F4F6F8")
b_ctx = box(ax, (0.245, 0.69), (0.165, 0.21), "Context Encoder", "ViT-Tiny (blocs visibles)", face="#D6EAF8", edge="#2471A3")
b_tgt = box(ax, (0.245, 0.13), (0.165, 0.21), "Target Encoder", "ViT-Tiny (image complète)", face="#FDEBD0", edge="#CA6F1E")
b_rcx = box(ax, (0.475, 0.69), (0.150, 0.21), "Latents contexte", "Tokens visibles", face="#EBF5FB", edge="#2471A3")
b_pos = box(ax, (0.475, 0.43), (0.150, 0.14), "Positions cibles", "Indices spatiaux", face="#F4ECF7", edge="#7D3C98", fs=9.5)
b_rtg = box(ax, (0.475, 0.13), (0.150, 0.21), "Latents cibles", "Blocs cibles extraits", face="#FEF5E7", edge="#CA6F1E")
b_prd = box(ax, (0.700, 0.51), (0.120, 0.23), "Predictor", "Contexte +\npositions", face="#E8DAEF", edge="#7D3C98")
b_los = box(ax, (0.900, 0.51), (0.085, 0.23), "Loss", "Smooth L1", face="#FADBD8", edge="#B03A2E", fs=10)

arrow(ax, (b_img[2], 0.56), (b_ctx[0], 0.78), "Masque contexte", label_pos=(0.185, 0.72))
arrow(ax, (b_img[2], 0.46), (b_tgt[0], 0.24), "Image complète", label_pos=(0.185, 0.30))
arrow(ax, (b_ctx[2], 0.795), (b_rcx[0], 0.795))
arrow(ax, (b_tgt[2], 0.235), (b_rtg[0], 0.235))
arrow(ax, (b_rcx[2], 0.78), (b_prd[0], 0.67), "Contexte", label_pos=(0.665, 0.77))
arrow(ax, (b_pos[2], 0.50), (b_prd[0], 0.57), color="#7D3C98")
arrow(ax, (b_prd[2], 0.625), (b_los[0], 0.625), "Prédiction", label_pos=(0.860, 0.69))
arrow(ax, (b_rtg[2], 0.235), (0.9425, b_los[1]), "Cible (stop-gradient)",
      color="#CA6F1E", style="--", rad=-0.12, label_pos=(0.810, 0.27))
arrow(ax, (0.3275, b_ctx[1]), (0.3275, b_tgt[3]), "Mise à jour EMA",
      color="#117864", style="--", label_pos=(0.3275, 0.515))

ax.text(0.50, 0.03,
        "Le gradient met à jour le Context Encoder et le Predictor ; le Target Encoder suit le Context Encoder par moyenne mobile exponentielle (EMA).",
        ha="center", va="center", fontsize=8.8, color="#34495E")

# Panneau B : evaluation par Linear Probing
ax2 = fig.add_subplot(gs[1])
ax2.set_xlim(0.0, 1.0)
ax2.set_ylim(0.0, 1.0)
ax2.axis("off")
ax2.set_title("B. Évaluation des représentations apprises (Linear Probing sur split stratifié 45k / 5k / 10k)",
              fontsize=13, weight="bold", pad=8)

e1 = box(ax2, (0.04, 0.24), (0.19, 0.46), "Target Encoder gelé", "Average pooling des patchs", face="#FEF5E7", edge="#CA6F1E")
e2 = box(ax2, (0.31, 0.24), (0.18, 0.46), "Embeddings (192-d)", "Normalisés sur le train", face="#EBF5FB", edge="#2471A3")
e3 = box(ax2, (0.57, 0.24), (0.19, 0.46), "Classifieur linéaire", "Sélectionné sur validation (5k)", face="#E8DAEF", edge="#7D3C98")
e4 = box(ax2, (0.84, 0.24), (0.13, 0.46), "Évaluation test", "Top-1 / Macro-F1", face="#FADBD8", edge="#B03A2E")

arrow(ax2, (e1[2], 0.47), (e2[0], 0.47))
arrow(ax2, (e2[2], 0.47), (e3[0], 0.47))
arrow(ax2, (e3[2], 0.47), (e4[0], 0.47))

ax2.text(0.50, 0.05,
         "Pendant le Linear Probing, les poids du Target Encoder restent gelés et le jeu de test (10k) n'est évalué qu'une seule fois.",
         ha="center", va="center", fontsize=8.8, color="#34495E")

save(fig, root, "00_architecture_ijepa.png")