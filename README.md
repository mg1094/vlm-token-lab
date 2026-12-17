# vlm-token-lab

A small, fully reproducible VLM lab: **Siglip2 vision tower → 2-layer MLP projector → Qwen3-0.6B (LoRA)**.
Trains on a synthetic visual-counting task, then answers the two questions that matter for VLM
interviews: *does it really look at the image?* and *how many visual tokens does an image cost?*

## Results (measured on CPU, 2026-12-17)

| Experiment | Metric | Value |
|---|---|---|
| Training (80 steps, batch 4, LoRA r=8 on q/k/v/o/gate/up/down + projector) | loss | 11.77 → 0.14 |
| Counting accuracy (90 held-out images, counts 0–8) | exact-match acc | **50.0%** |
| Gray-image control (same questions, image → grayscale) | acc | 41.1% |
| Wrong-image control (same questions, another image shown) | acc | 6.7% |
| Visual-token formula `(S//P//m)^2` vs model output | Siglip2 256/32 | 64 = 64 ✓ |
| Latency per image+answer on CPU | mean | 0.80 s |

Interpretation: the model sees the image (wrong-image drops to near chance 1/9 ≈ 11%; gray drops
only 9 points because grayscale still keeps the shape outline — a useful note on why gray alone is
not a strong hallucination probe). Strong per-count categories: 0 → 100%, 2 → 90%, 4 → 80%.

## Layout

```
vlm_lab/          model, dataset, token formula, peft helper
scripts/          build_dataset, train_lora, eval_full, token_verify, run_all
models/           Siglip2 vision tower + Qwen3-0.6B (downloaded separately)
out/              LoRA adapter, projector weights, eval JSONs
data/images/      synthetic 256×256 counting images
```

## Run

```bash
~/miniconda3/envs/peft/bin/python scripts/run_all.sh
```
(requires `transformers`, `peft`, `torch`, `PIL`, `numpy` in the peft env)
