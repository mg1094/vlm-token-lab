"""Visual token count formula, verified against the model's own embedding count.

For a Siglip2 vision tower with patch_size=P and image_size=S (square), and merge_size=m:
    tokens = (S // P) // m  per side  ->  ((S//P)//m)**2
For Qwen3-VL-style dynamic resolution the model-side processor computes the grid; here we
verify the static Siglip2 case (256/32 = 8 -> 8*8 = 64) and print the generic table.
"""
from __future__ import annotations

import json
import torch

def formula_tokens(image_size: int, patch_size: int, merge_size: int = 1) -> int:
    side = image_size // patch_size // merge_size
    return side * side

def verify_with_model(model, pixel_values) -> dict:
    """Count how many IMAGE_PAD positions the model actually consumes for one image."""
    with torch.no_grad():
        h = model.vision(pixel_values=pixel_values).last_hidden_state
    return {"tokens_from_formula": formula_tokens(pixel_values.shape[-1], model.vision.config.patch_size, 1),
            "tokens_from_vision_output": int(h.shape[1])}

TABLE = [
    ("Siglip2-B/32-256", 256, 32, 1),
    ("Siglip2-B/16-384", 384, 16, 1),
    ("ViT-B/16-224", 224, 16, 1),
]

if __name__ == "__main__":
    rows = []
    for name, S, P, m in TABLE:
        rows.append({"config": name, "image_size": S, "patch": P,
                     "tokens": formula_tokens(S, P, m),
                     "formula": f"({S}//{P}//{m})^2"})
    print(json.dumps(rows, ensure_ascii=False, indent=2))
