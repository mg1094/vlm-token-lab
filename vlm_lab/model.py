"""Minimal VLM: Siglip2 vision tower -> 2-layer MLP projector -> Qwen3-0.6B (LoRA).

Design mirrors LLaVA-style connector (frozen vision tower, trainable projector) but uses
Qwen3 as the LLM and a 256x256 Siglip2 tower (8x8 = 64 visual tokens per image).

Training uses ``train_proj.py``; this module only wires the pieces.
"""
from __future__ import annotations

import torch
import torch.nn as nn
from transformers import SiglipVisionModel, AutoModelForCausalLM, AutoTokenizer

IMAGE_PAD = "<|image_pad|>"
TOKEN_PER_IMAGE = 64  # 256 / 32 = 8 patches per side

class Projector(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, out_dim),
            nn.GELU(),
            nn.Linear(out_dim, out_dim),
        )

    def forward(self, x):
        return self.mlp(x)

class MiniVLM(nn.Module):
    def __init__(self, vision_dir: str, llm_dir: str, freeze_vision: bool = True):
        super().__init__()
        self.vision = SiglipVisionModel.from_pretrained(vision_dir)
        self.llm = AutoModelForCausalLM.from_pretrained(llm_dir, torch_dtype=torch.float32)
        self.tokenizer = AutoTokenizer.from_pretrained(llm_dir)
        d_vis = self.vision.config.hidden_size
        d_llm = self.llm.config.hidden_size
        self.projector = Projector(d_vis, d_llm)
        if freeze_vision:
            for p in self.vision.parameters():
                p.requires_grad = False
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def encode_image(self, pixel_values):
        with torch.no_grad():
            out = self.vision(pixel_values=pixel_values).last_hidden_state  # [B,64,768]
        return self.projector(out)  # [B,64,D_llm]

    def build_inputs(self, prompt_texts, pixel_values):
        """Replace IMAGE_PAD placeholders with the projector's visual embeddings.

        prompt_texts: list of strings, each containing IMAGE_PAD * TOKEN_PER_IMAGE.
        Returns input_ids, inputs_embeds, attention_mask, labels.
        """
        enc = self.tokenizer(
            prompt_texts, return_tensors="pt", padding=True, truncation=True, max_length=512
        )
        input_ids = enc.input_ids
        attn = enc.attention_mask
        # token id for the IMAGE_PAD string
        pad_id = self.tokenizer.convert_tokens_to_ids(IMAGE_PAD)
        embeds = self.llm.get_input_embeddings()(input_ids)  # [B,T,D]
        vis = self.encode_image(pixel_values)  # [B,64,D]
        B = embeds.shape[0]
        for b in range(B):
            idx = (input_ids[b] == pad_id).nonzero(as_tuple=False).flatten()
            assert len(idx) == vis.shape[1], f"image pad count {len(idx)} != {vis.shape[1]}"
            embeds[b, idx] = vis[b].to(embeds.dtype)
        return input_ids, embeds, attn, pad_id
