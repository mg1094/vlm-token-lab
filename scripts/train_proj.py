#!/usr/bin/env python
"""Fine-tune: freeze vision tower; train projector + LoRA on the LLM.

Usage:
  python scripts/train_proj.py --steps 40 --batch 8 --lr 3e-4
"""
import sys, time, random, argparse, json
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import torch
from PIL import Image
from vlm_lab.model import MiniVLM, IMAGE_PAD, TOKEN_PER_IMAGE
from vlm_lab.dataset import make_dataset
from vlm_lab.peft_util import attach_lora

def collate(rows, tok, proc, image_mode="normal"):
    texts, pixels, labels = [], [], []
    for r in rows:
        img = Image.open(r["path"]).convert("RGB")
        if image_mode == "gray":
            import numpy as np
            a = (np.asarray(img).astype(float).mean(axis=2)).clip(0, 255).astype("uint8")
            img = Image.fromarray(a).convert("RGB")
        px = proc(img, return_tensors="pt")["pixel_values"][0]
        prompt = IMAGE_PAD * TOKEN_PER_IMAGE + "\n" + r["question"]
        answer = str(r["count"])
        texts.append((prompt, answer))
        pixels.append(px)
    inp = tok([t[0] for t in texts], return_tensors="pt", padding=True)
    ans = tok([t[1] for t in texts], return_tensors="pt", padding=True)
    out_ids = ans.input_ids
    full_ids = torch.cat([inp.input_ids, out_ids], dim=1)
    ans_mask = torch.cat([torch.zeros_like(inp.input_ids), torch.ones_like(out_ids)], dim=1)
    label_ids = torch.cat([torch.full_like(inp.input_ids, -100), out_ids], dim=1)
    return full_ids, ans_mask, label_ids, torch.stack(pixels), inp.attention_mask

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--lora", action="store_true", default=True)
    ap.add_argument("--out", default=str(ROOT / "out" / "lora_proj.pt"))
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed); random.seed(args.seed)
    torch.set_num_threads(4)

    rows = make_dataset(ROOT / "data", n_per_count=10, n_max=8, seed0=1000)
    proc = None
    t0 = time.time()
    model = MiniVLM(str(ROOT / "models/siglip2-base-p32-256-ve"), str(ROOT / "models/Qwen3-0.6B"))
    proc = model.vision  # placeholder; use processor below
    from transformers import SiglipImageProcessor
    proc = SiglipImageProcessor.from_pretrained(str(ROOT / "models/siglip2-base-p32-256-ve"))
    if args.lora:
        # Prefer module-name targeting for Qwen3 (q_proj/v_proj), fallback to all_suffixes.
        attach_lora(model, r=8, alpha=16)
    # trainable params
    trainable = [p for n, p in model.named_parameters() if p.requires_grad]
    ntr = sum(p.numel() for p in trainable)
    print(f"trainable {ntr/1e6:.2f}M  build {time.time()-t0:.1f}s", flush=True)

    opt = torch.optim.AdamW(trainable, lr=args.lr)
    # answer-only loss: use full seq labels; output answer tokens are 1-2 tokens
    import numpy as np
    rng = np.random.default_rng(args.seed)
    for step in range(args.steps):
        idx = rng.choice(len(rows), size=args.batch, replace=False)
        batch = [rows[i] for i in idx]
        full_ids, ans_mask, label_ids, pixels, attn = collate(batch, model.tokenizer, proc)
        if full_ids.shape[1] > 200:
            full_ids = full_ids[:, :200]; label_ids = label_ids[:, :200]; attn = attn[:, :200]
        tokenizer = model.tokenizer
        pad_id = tokenizer.convert_tokens_to_ids(IMAGE_PAD)
        embeds = model.llm.get_input_embeddings()(full_ids)
        vis = model.encode_image(pixels)
        for b in range(embeds.shape[0]):
            pos = (full_ids[b] == pad_id).nonzero(as_tuple=False).flatten()
            if len(pos) >= vis.shape[1]:
                embeds[b, pos[:vis.shape[1]]] = vis[b].to(embeds.dtype)
        out = model.llm(inputs_embeds=embeds, attention_mask=attn, labels=label_ids)
        loss = out.loss
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        if step % 5 == 0 or step == args.steps - 1:
            print(f"step {step+1}/{args.steps} loss {loss.item():.4f} t {time.time()-t0:.0f}s", flush=True)

    torch.save({"projector": model.projector.state_dict()}, args.out)
    model.llm.save_pretrained(str(ROOT / "out" / "lora_adapter"))
    print("saved", args.out, flush=True)

if __name__ == "__main__":
    main()
