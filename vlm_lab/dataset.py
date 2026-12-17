"""Synthetic counting dataset.

Each sample is a 256x256 white canvas with N (0..N_MAX) colored shapes drawn on it.
The grounded answer is the count of shapes; a language-only model cannot guess it because
N is uniform.  This mirrors the token lab: a small, fully deterministic task where
"did the model look at the image" is directly measurable.

Also exposes ``make_counts`` for baseline token/latency checks.
"""
from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw
import random

N_COLORS = ["red", "blue", "green", "orange", "purple"]
SHAPES = ["circle", "square", "triangle"]

def draw_count_image(n: int, seed: int, path: Path | None = None) -> Image.Image:
    """Draw n colored shapes on a white 256x256 canvas."""
    rng = random.Random(seed)
    img = Image.new("RGB", (256, 256), "white")
    d = ImageDraw.Draw(img)
    for i in range(n):
        # place shapes in a loose grid with jitter to avoid overlap issues
        cx = 36 + (i % 4) * 56 + rng.randint(-6, 6)
        cy = 40 + (i // 4) * 72 + rng.randint(-8, 8)
        cx = max(20, min(236, cx)); cy = max(20, min(236, cy))
        r = rng.randint(14, 20)
        color = rng.choice(N_COLORS)
        if i % 3 == 0:
            d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color)
        elif i % 3 == 1:
            d.rectangle([cx - r, cy - r, cx + r, cy + r], fill=color)
        else:
            d.polygon([(cx, cy - r), (cx - r, cy + r), (cx + r, cy + r)], fill=color)
    if path is not None:
        img.save(path)
    return img

def make_dataset(out_dir: Path, n_per_count: int = 32, n_max: int = 8, seed0: int = 1000):
    """Write a deterministic dataset.

    Returns a list of dicts: {id, path, count, question}
    """
    out_dir = Path(out_dir); (out_dir / "images").mkdir(parents=True, exist_ok=True)
    rows = []
    idx = 0
    for n in range(n_max + 1):
        for k in range(n_per_count):
            seed = seed0 + n * 1000 + k
            p = out_dir / "images" / f"img_{idx:05d}.png"
            draw_count_image(n, seed, p)
            rows.append({"id": idx, "path": str(p), "count": n,
                         "question": "How many colored shapes are in this image? Answer with a single integer."})
            idx += 1
    return rows
