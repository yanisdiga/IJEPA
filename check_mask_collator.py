"""Smoke test du MaskCollator officiel, sans modifier src/masks/multiblock.py.
A lancer depuis la racine du dépôt : python check_mask_collator.py
"""
import torch
from src.masks.multiblock import MaskCollator

ABLATIONS = {
    "small_blocks": ((0.05, 0.08), (0.60, 0.75)),
    "base_blocks": ((0.10, 0.14), (0.60, 0.75)),
    "large_blocks": ((0.16, 0.22), (0.60, 0.75)),
    "high_mask_rate": ((0.10, 0.14), (0.35, 0.50)),
}

def normalize_masks(masks, name):
    # Certaines variantes du collator renvoient une liste de tenseurs [B,N],
    # d'autres un tenseur déjà empilé [B,n_masks,N].
    if torch.is_tensor(masks):
        result = masks
    elif isinstance(masks, (list, tuple)) and masks and all(torch.is_tensor(x) for x in masks):
        result = torch.stack(list(masks), dim=1)
    else:
        raise TypeError(f"Format de {name} non supporte : {type(masks)}")
    if result.ndim == 2:  # [B,N] -> [B,1,N]
        result = result.unsqueeze(1)
    if result.ndim != 3:
        raise RuntimeError(f"Shape {name} inattendue : {tuple(result.shape)}")
    return result.long()

def main():
    torch.manual_seed(42)
    batch_size, grid_tokens = 8, 64
    fake_batch = [(torch.rand(3, 32, 32), i % 10) for i in range(batch_size)]
    for name, (pred_scale, enc_scale) in ABLATIONS.items():
        collator = MaskCollator(
            input_size=32, patch_size=4,
            pred_mask_scale=pred_scale, enc_mask_scale=enc_scale,
            aspect_ratio=(0.75, 1.5), nenc=1, npred=3,
            allow_overlap=False, min_keep=2,
        )
        batch, enc_masks, pred_masks = collator(fake_batch)
        enc_masks = normalize_masks(enc_masks, "context")
        pred_masks = normalize_masks(pred_masks, "target")
        for label, masks in (("context", enc_masks), ("target", pred_masks)):
            if masks.numel() == 0 or masks.min().item() < 0 or masks.max().item() >= grid_tokens:
                raise RuntimeError(f"Indices invalides dans {label} ({name})")
            if (masks < 0).any():
                raise RuntimeError(f"Indice negatif dans {label} ({name})")
        overlaps = []
        for i in range(batch_size):
            context = set(enc_masks[i].reshape(-1).tolist())
            targets = set(pred_masks[i].reshape(-1).tolist())
            overlaps.append(len(context & targets))
        print(f"{name}: context={tuple(enc_masks.shape)} target={tuple(pred_masks.shape)} "
              f"overlap_max={max(overlaps)}")
        if any(overlaps):
            raise RuntimeError(f"Chevauchement contexte/cible avec allow_overlap=False ({name}) : {overlaps}")
    print("OK : les quatre configurations ont passe le smoke test synthetique.")

if __name__ == "__main__":
    main()
