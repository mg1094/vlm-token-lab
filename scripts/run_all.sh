#!/bin/bash
# Reproduce vlm-token-lab end-to-end.
set -e
PY=${PY:-$HOME/miniconda3/envs/peft/bin/python}
cd "$(dirname "$0")/.."
$PY scripts/build_dataset.py
$PY scripts/train_lora.py --steps 80 --batch 4 --lr 2e-4
$PY scripts/eval_full.py --mode base  --n 90 --out out/eval_base_full.json
$PY scripts/eval_full.py --mode gray  --n 90 --out out/eval_gray.json
$PY scripts/eval_full.py --mode wrong --n 90 --out out/eval_wrong.json
$PY scripts/token_verify.py
