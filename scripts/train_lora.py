#!/usr/bin/env python
"""LoRA fine-tune of Qwen3-0.6B on the synthetic counting task (text-only vs with-visual).

We fine-tune the LLM with LoRA on a grounded instruction for each image so that the
answer is computable from the visual tokens the projector feeds in.
"""
import sys, time, argparse, json, numpy as np, torch
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from transformers import SiglipImageProcessor
from vlm_lab.model import MiniVLM, IMAGE_PAD, TOKEN_PER_IMAGE
from vlm_lab.dataset import make_dataset
from vlm_lab.peft_util import attach_lora

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=60)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--r", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(ROOT / "out" / "lora_base.pt"))
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed); torch.set_num_threads(4)

    model = MiniVLM(str(ROOT / "models/siglip2-base-p32-256-ve"), str(ROOT / "models/Qwen3-0.6B"))
    attach_lora(model, r=args.r, alpha=2 * args.r)
    trainable = [p for p in model.parameters() if p.requires_grad]
    print("trainable", round(sum(p.numel() for p in trainable) / 1e6, 2), "M", flush=True)
    proc = SiglipImageProcessor.from_pretrained(str(ROOT / "models/siglip2-base-p32-256-ve"))
    tok = model.tokenizer
    pad_id = tok.convert_tokens_to_ids(IMAGE_PAD)

    rows = make_dataset(ROOT / "data", n_per_count=10, n_max=8, seed0=1000)
    opt = torch.optim.AdamW(trainable, lr=args.lr)
    rng = np.random.default_rng(args.seed)
    from PIL import Image
    t0 = time.time()
    for step in range(args.steps):
        idx = rng.choice(len(rows), size=args.batch, replace=False)
        batch = [rows[i] for i in idx]
        embeds_list, labels_list, attn_list = [], [], []
        pix = []
        for r in batch:
            img = Image.open(r["path"]).convert("RGB")
            pix.append(proc(img, return_tensors="pt")["pixel_values"][0])
            prompt = IMAGE_PAD * TOKEN_PER_IMAGE + "\n" + r["question"]
            p_ids = tok(prompt, return_tensors="pt").input_ids[0]
            ans_ids = tok(str(r["count"]), return_tensors="pt").input_ids[0]
            # append answer + eos
            seq = torch.cat([p_ids, ans_ids, torch.tensor([tok.eos_token_id])])
            labels = torch.cat([torch.full_like(p_ids, -100), ans_ids, torch.tensor([tok.eos_token_id])])
            embeds_list.append(seq); labels_list.append(labels); attn_list.append(torch.ones_like(seq))
        maxlen = max(len(x) for x in embeds_list)
        B = len(batch)
        inp_ids = torch.full((B, maxlen), tok.pad_token_id, dtype=torch.long)
        labels = torch.full((B, maxlen), -100, dtype=torch.long)
        attn = torch.zeros((B, maxlen), dtype=torch.long)
        for b, (s, l, a) in enumerate(zip(embeds_list, labels_list, attn_list)):
            inp_ids[b, :len(s)] = s; labels[b, :len(s)] = l; attn[b, :len(s)] = a
        embeds = model.llm.get_input_embeddings()(inp_ids)
        pix = torch.stack(pix)
        with torch.no_grad():
            vis = model.encode_image(pix)
        for b in range(B):
            pos = (inp_ids[b] == pad_id).nonzero(as_tuple=False).flatten()
            embeds[b, pos[:vis.shape[1]]] = vis[b].to(embeds.dtype)
        out = model.llm(inputs_embeds=embeds, attention_mask=attn, labels=labels)
        loss = out.loss
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        if step % 10 == 0 or step == args.steps - 1:
            print(f"step {step+1}/{args.steps} loss {loss.item():.4f} elapsed {time.time()-t0:.0f}s", flush=True)
    model.llm.save_pretrained(str(ROOT / "out" / "lora_adapter"))
    torch.save({"projector": model.projector.state_dict()}, args.out)
    print("saved", args.out)

if __name__ == "__main__":
    main()
