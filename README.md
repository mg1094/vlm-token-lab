# vlm-token-lab

**最小 VLM 实验室**：`Siglip2-B/32 视觉塔 → 2 层 MLP projector → Qwen3-0.6B (LoRA)`，
从零跑通 VLM 的「视觉 token 公式 → 训练 → 评测 → 灰图/错图对照」完整闭环。

## 实测结果（CPU，2026-12-17）

| 实验 | 指标 | 数值 |
|---|---|---|
| 训练（80 步，batch 4，LoRA r=8 + projector） | loss | 11.77 → **0.14** |
| 计数任务（90 张留出图，0–8 个形状） | 原图准确率 | **50.0%** |
| 灰图对照（问题不变，图变灰度） | 准确率 | 41.1% |
| 错图对照（问题不变，看另一张图） | 准确率 | **6.7%**（随机≈11%） |
| 视觉 token 公式 `(S/P)^2` vs 模型实际输出 | Siglip2 256/32 | **64 = 64** ✓ |
| CPU 单图延迟 | mean | 0.80s |

结论：错图掉到随机水平、灰图只掉 9 个点 → 模型确实在「看图」而非背语言先验；
灰图不敏感说明灰度仍保留形状轮廓，单一灰图探针不够强。

## 目录

```
vlm_lab/    model / dataset / token_formula / peft_util
scripts/    build_dataset / train_lora / eval_full / token_verify / run_all
models/     Siglip2 + Qwen3-0.6B（单独下载，不入库）
data/       合成计数图（256×256）
out/        eval JSON / token_verify.json
```

## 复现

```bash
~/miniconda3/envs/peft/bin/python scripts/run_all.sh
```

依赖：`transformers`、`peft`、`torch`、`PIL`、`numpy`（peft 环境已装）。
