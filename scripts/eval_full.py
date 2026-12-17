#!/usr/bin/env python
"""Per-count breakdown + gray/wrong image controls for the trained MiniVLM."""
import sys, time, argparse, json, re
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import torch, numpy as np
from PIL import Image
from transformers import SiglipImageProcessor
from vlm_lab.model import MiniVLM, IMAGE_PAD, TOKEN_PER_IMAGE
from vlm_lab.dataset import make_dataset

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(ROOT / "out/lora_base.pt"))
    ap.add_argument("--n", type=int, default=90)
    ap.add_argument("--mode", default="base", choices=["base", "gray", "wrong"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    torch.set_num_threads(4)
    model = MiniVLM(str(ROOT / "models/siglip2-base-p32-256-ve"), str(ROOT / "models/Qwen3-0.6B"))
    ck = torch.load(args.ckpt, map_location="cpu")
    model.projector.load_state_dict(ck["projector"])
    from peft import PeftModel
    model.llm = PeftModel.from_pretrained(model.llm, str(Path(args.ckpt).parent / "lora_adapter"))
    model.eval()
    proc = SiglipImageProcessor.from_pretrained(str(ROOT / "models/siglip2-base-p32-256-ve"))
    tok = model.tokenizer
    pad_id = tok.convert_tokens_to_ids(IMAGE_PAD)

    rows = make_dataset(ROOT / "data", n_per_count=10, n_max=8, seed0=9000)[: args.n]
    per = {}; correct = 0; lat = []; bad = []
    for i, r in enumerate(rows):
        img = Image.open(r["path"]).convert("RGB")
        if args.mode == "gray":
            a = np.asarray(img).astype(float).mean(axis=2).clip(0, 255).astype("uint8")
            img = Image.fromarray(a).convert("RGB")
        if args.mode == "wrong":
            img = Image.open(rows[(i + 17) % len(rows)]["path"]).convert("RGB")
        px = proc(img, return_tensors="pt")["pixel_values"]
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
                                     max_new_tokens=3, do_sample=False, pad_token_id=tok.pad_token_id)
        lat.append(time.time() - t0)
        txt = tok.decode(out[0], skip_special_tokens=True).strip()
        m = re.search(r"-?\d+", txt); pred = int(m.group()) if m else None
        per.setdefault(r["count"], [0, 0])
        per[r["count"]][1] += 1
        if pred == r["count"]:
            correct += 1; per[r["count"]][0] += 1
        elif len(bad) < 6:
            bad.append({"true": r["count"], "pred": pred, "raw": txt[:30]})
    res = {"mode": args.mode, "n": len(rows), "acc": round(correct / len(rows), 4),
           "mean_latency_s": round(float(np.mean(lat)), 3),
           "per_count_acc": {str(k): round(v[0] / v[1], 2) for k, v in sorted(per.items())},
           "examples": bad}
    print(json.dumps(res, ensure_ascii=False))
    if args.out:
        Path(args.out).write_text(json.dumps(res, ensure_ascii=False, indent=2))

if __name__ == "__main__":
    main()
