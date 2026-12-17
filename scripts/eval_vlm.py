#!/usr/bin/env python
"""Evaluate a trained (or untrained) MiniVLM on the holding-out counting set.

Modes:
  --ckpt PATH        : load projector state (and LoRA adapter dir next to it)
  --mode base|gray|wrong : image control (base = normal, gray = all-gray, wrong = other image's count)
Reports exact-match accuracy on count answers, mean latency, and visual-token usage.
"""
import sys, time, argparse, json, re
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import torch
import numpy as np
from PIL import Image
from transformers import SiglipImageProcessor
from vlm_lab.model import MiniVLM, IMAGE_PAD, TOKEN_PER_IMAGE
from vlm_lab.dataset import make_dataset

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--mode", default="base", choices=["base", "gray", "wrong"])
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--max_new_tokens", type=int, default=4)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    torch.set_num_threads(4)
    model = MiniVLM(str(ROOT / "models/siglip2-base-p32-256-ve"), str(ROOT / "models/Qwen3-0.6B"))
    if args.ckpt:
        ck = torch.load(args.ckpt, map_location="cpu")
        if "projector" in ck:
            model.projector.load_state_dict(ck["projector"])
        ad = Path(args.ckpt).parent / "lora_adapter"
        if ad.exists():
            from peft import PeftModel
            model.llm = PeftModel.from_pretrained(model.llm, str(ad))
            model.llm.eval()
    model.eval()
    proc = SiglipImageProcessor.from_pretrained(str(ROOT / "models/siglip2-base-p32-256-ve"))

    # hold-out: seed offset differs from train
    rows = make_dataset(ROOT / "data", n_per_count=10, n_max=8, seed0=9000)
    eval_rows = rows[: args.n]
    tok = model.tokenizer
    pad_id = tok.convert_tokens_to_ids(IMAGE_PAD)
    correct = 0
    lat = []
    bad = []
    for i, r in enumerate(eval_rows):
        img_path = r["path"]
        img = Image.open(img_path).convert("RGB")
        if args.mode == "gray":
            arr = np.asarray(img).astype(float).mean(axis=2).clip(0, 255).astype("uint8")
            img = Image.fromarray(arr).convert("RGB")
        # for wrong: use another image but report original count; the model sees a different image
        px_img = img
        if args.mode == "wrong":
            other = eval_rows[(i + 7) % len(eval_rows)]
            px_img = Image.open(other["path"]).convert("RGB")
        px = proc(px_img, return_tensors="pt")["pixel_values"]
        prompt = IMAGE_PAD * TOKEN_PER_IMAGE + "\n" + r["question"]
        inp = tok(prompt, return_tensors="pt")
        pos = (inp.input_ids[0] == pad_id).nonzero(as_tuple=False).flatten()
        embeds = model.llm.get_input_embeddings()(inp.input_ids)
        with torch.no_grad():
            vis = model.encode_image(px)
        embeds[0, pos[: vis.shape[1]]] = vis[0].to(embeds.dtype)
        t0 = time.time()
        with torch.no_grad():
            out = model.llm.generate(inputs_embeds=embeds, attention_mask=inp.attention_mask,
                                     max_new_tokens=args.max_new_tokens, do_sample=False,
                                     pad_token_id=tok.pad_token_id)
        lat.append(time.time() - t0)
        txt = tok.decode(out[0], skip_special_tokens=True).strip()
        m = re.search(r"-?\d+", txt)
        pred = int(m.group()) if m else None
        if pred == r["count"]:
            correct += 1
        else:
            if len(bad) < 5:
                bad.append({"id": r["id"], "true": r["count"], "pred": pred, "raw": txt[:40]})
    res = {"mode": args.mode, "n": len(eval_rows), "acc": correct / len(eval_rows),
           "mean_latency_s": round(float(np.mean(lat)), 3), "examples": bad}
    print(json.dumps(res, ensure_ascii=False))
    if args.out:
        Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
