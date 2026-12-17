#!/usr/bin/env python
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vlm_lab.dataset import make_dataset
import json

rows = make_dataset(Path(__file__).resolve().parent.parent / "data", n_per_count=10, n_max=8, seed0=1000)
print("total", len(rows))
by = {}
for r in rows: by[r["count"]] = by.get(r["count"], 0) + 1
print("count distribution", by)
