from __future__ import annotations
from typing import Sequence

def attach_lora(model, r: int = 8, alpha: int = 16, target: Sequence[str] | None = None):
    """Attach a LoRA adapter to Qwen3 (attention q/k/v/o + mlp)."""
    from peft import LoraConfig, get_peft_model
    # qwen3 naming: q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
    if target is None:
        target = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    cfg = LoraConfig(r=r, lora_alpha=alpha, lora_dropout=0.05, bias="none",
                     task_type="CAUSAL_LM", target_modules=list(target))
    model.llm = get_peft_model(model.llm, cfg)
    return model.llm
