#!/usr/bin/env python
"""Verify visual-token formula against the model's own vision output."""
import sys, json
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import torch
from transformers import SiglipVisionModel
from vlm_lab.token_formula import TABLE, formula_tokens

model = SiglipVisionModel.from_pretrained(str(ROOT / "models/siglip2-base-p32-256-ve"))
cfg = model.config
rows = []
for name, S, P, m in TABLE:
    rows.append({"config": name, "image_size": S, "patch": P, "formula_tokens": formula_tokens(S, P, m),
                 "formula": f"({S}//{P}//{m})^2"})
# measured: feed a 256x256 image through the actual tower
x = torch.randn(1, 3, 256, 256)
with torch.no_grad():
    h = model(pixel_values=x).last_hidden_state
measured = int(h.shape[1])
res = {"table": rows, "measured_siglip2_256": measured,
       "matches_formula": measured == formula_tokens(256, cfg.patch_size, 1),
       "patch_side": 256 // cfg.patch_size, "hidden_size": cfg.hidden_size,
       "layers": cfg.num_hidden_layers, "params_M": round(sum(p.numel() for p in model.parameters()) / 1e6, 1)}
print(json.dumps(res, ensure_ascii=False, indent=2))
Path(ROOT / "out/token_verify.json").write_text(json.dumps(res, ensure_ascii=False, indent=2))
