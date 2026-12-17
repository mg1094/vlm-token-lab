"""vlm-token-lab: a small, reproducible VLM lab.

Components
----------
- dataset       : synthetic vision-grounded counting dataset (deterministic answers)
- vlm           : Siglip2 vision tower + 2-layer MLP projector + Qwen3-0.6B (LoRA)
- token_formula : visual-token count formula, checked against the model's own embedding count
- ablation      : gray-image / wrong-image controls, regression-style "does it really look"
- eval          : fixed-prompt generation evaluation
"""
