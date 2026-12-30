"""Dense features as colours: the first three principal components become RGB (design D6)."""

from __future__ import annotations

import torch
from PIL import Image
from torch import Tensor
from torchvision.transforms.v2.functional import to_pil_image


def pca_rgb(reference: Tensor, *others: Tensor) -> list[Tensor]:
    """Map ``[D, h, w]`` feature grids to ``[3, h, w]`` images in [0, 1].

    The components and the colour range come from ``reference`` and are used for every grid, so
    the same colour means the same feature in all of them.
    """
    flat = [g.detach().float().cpu().flatten(1).T for g in (reference, *others)]
    mean = flat[0].mean(dim=0)
    # An exact SVD, not pca_lowrank: that one is random and would shift the training RNG.
    axes = torch.linalg.svd(flat[0] - mean, full_matrices=False).Vh[:3]
    strongest = axes.gather(1, axes.abs().argmax(dim=1, keepdim=True))
    axes = axes * strongest.sign()  # an SVD's signs are arbitrary; fix them
    proj = [(f - mean) @ axes.T for f in flat]
    low, high = proj[0].amin(dim=0), proj[0].amax(dim=0)
    return [
        ((p - low) / (high - low).clamp_min(1e-6)).clamp(0, 1).T.reshape(3, *g.shape[1:])
        for p, g in zip(proj, (reference, *others), strict=True)
    ]


def pca_panel(images: Tensor, teacher: Tensor, student: Tensor) -> Image.Image:
    """One row per sample: input image, teacher features, student features."""
    h, w = images.shape[-2:]
    panel = Image.new("RGB", (3 * w, len(images) * h))
    for row, (img, t, s) in enumerate(zip(images, teacher, student, strict=True)):
        cells = [img.detach().float().cpu().clamp(0, 1), *pca_rgb(t, s)]
        for col, cell in enumerate(cells):
            tile = to_pil_image(cell).resize((w, h), Image.Resampling.NEAREST)
            panel.paste(tile, (col * w, row * h))
    return panel
