#!/usr/bin/env python3
"""Phase-9 text encoder stage with Ref2VA reference items (images / videos / audio
labels) — the MiniMaxH3ReferenceToVideo presentation.

Same owner-venv ComfyUI path as phase-8 p8_te.py (Qwen3-VL 32B int8, read-only
imports), but the tokenizer gets `minimax_ref_items` (p9_ref.py ref_items.json):
  image  -> "<Picture i>: " <vision block>
  audio  -> "<Audio j>: "                 (audio never enters Qwen)
  video  -> "<Video k>: " then every 2-frame block "<T.T seconds>" <vision block>
            (the 2 fps frames sampled by p9_ref.py, with timestamps)
  then the prompt.
Output: cond.bf16 [L,5120] (unnormalised layer-50 hidden state), text_tags.i32
(vision blocks incl. the flanking <|vision_start|>/<|vision_end|> = tag 0 video,
text = tag 1), cond_meta.json.

Usage:
  p9_te.py --out DIR --prompt "..." --refs-dir refs
SPDX-License-Identifier: Apache-2.0
"""
import argparse
import json
import os
import sys
import time

VENDOR = "/home/imbelliz/h3-intel/vendor/ComfyUI"
TE_CKPT = "/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/text_encoders/qwen3vl_32b_minimax_h3_int8_convrot.safetensors"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--prompt-file", default=None)
    ap.add_argument("--refs-dir", required=True, help="p9_ref.py output dir: ref_items.json + *_resized.npy / *_qwen.npy")
    ap.add_argument("--te-ckpt", default=TE_CKPT)
    args = ap.parse_args()

    prompt = args.prompt
    if args.prompt_file:
        prompt = open(args.prompt_file, encoding="utf-8").read()
    if prompt is None:
        ap.error("--prompt or --prompt-file required")

    sys.path.insert(0, VENDOR)
    import numpy as np
    import torch
    import comfy.utils
    import comfy.sd
    import comfy.text_encoders.minimax as mm_te
    from comfy.text_encoders.hunyuan_video import llama_detect

    items_meta = json.load(open(os.path.join(args.refs_dir, "ref_items.json")))
    ref_items = []
    for it in items_meta:
        if it["type"] == "audio":
            ref_items.append({"type": "audio"})
            continue
        a = np.load(os.path.join(args.refs_dir, it["data_file"]))
        if a.dtype != np.uint8:
            a = (a.clip(0, 1) * 255).round().astype(np.uint8)
        t = torch.from_numpy(a.astype(np.float32) / 255.0)   # [H,W,3] or [T,H,W,3] in [0,1]
        if it["type"] == "image":
            t = t.unsqueeze(0)  # the tokenizer's vision entry for an image is [1,H,W,3]
            ref_items.append({"type": "image", "data": t})
        else:
            ref_items.append({"type": "video", "data": t, "timestamps": it.get("timestamps")})
    print(f"[te] prompt chars={len(prompt)} ref_items={[(it['type'], None if it['type']=='audio' else tuple(it['data'].shape)) for it in ref_items]}", flush=True)

    t0 = time.time()
    sd, metadata = comfy.utils.load_torch_file(args.te_ckpt, safe_load=True, return_metadata=True)
    print(f"[te] checkpoint loaded ({time.time()-t0:.1f}s, {len(sd)} tensors)", flush=True)

    detect = llama_detect(sd)

    class Target:
        params = {}
        clip = staticmethod(mm_te.te(**detect))
        tokenizer = mm_te.MiniMaxH3Tokenizer

    pref = "qwen3vl_32b.transformer."
    sd = {pref + k: v for k, v in sd.items()}
    model_options = {"dtype": torch.bfloat16, "load_device": torch.device("xpu:0"),
                     "offload_device": torch.device("cpu"), "initial_device": torch.device("xpu:0")}
    t0 = time.time()
    clip = comfy.sd.CLIP(target=Target, state_dict=sd, model_options=model_options)
    print(f"[te] CLIP (Qwen3-VL 32B int8) on xpu: {time.time()-t0:.1f}s", flush=True)

    t0 = time.time()
    # MiniMaxH3ReferenceToVideo: clip.tokenize(prompt, minimax_ref_items=ref_items)
    tokens = clip.tokenize(prompt, minimax_ref_items=ref_items)
    cond_out = clip.encode_from_tokens_scheduled(tokens)
    cond, extra = cond_out[0][0], cond_out[0][1]
    tags = extra.get("minimax_token_tags")
    dt = time.time() - t0
    print(f"[te] encode: {dt:.2f}s  cond={tuple(cond.shape)} dtype={cond.dtype} tags={None if tags is None else tuple(tags.shape)}", flush=True)
    if tags is not None:
        tl = tags.view(-1).tolist()
        print(f"[te] tags: {len(tl)} total, tag0={sum(1 for x in tl if x == 0)}, tag1={sum(1 for x in tl if x == 1)}", flush=True)

    os.makedirs(args.out, exist_ok=True)
    c = cond[0].detach().to("cpu", dtype=torch.bfloat16).contiguous()
    c.view(torch.uint16).numpy().tofile(os.path.join(args.out, "cond.bf16"))
    cond[0].detach().float().cpu().numpy().tofile(os.path.join(args.out, "cond.f32"))
    t = tags.detach().to("cpu", dtype=torch.int32).contiguous() if tags is not None else torch.ones(c.shape[0], dtype=torch.int32)
    t.numpy().tofile(os.path.join(args.out, "text_tags.i32"))
    meta = {"L": int(c.shape[0]), "text_dim": int(c.shape[1]), "prompt": prompt,
            "refs_dir": args.refs_dir, "ref_items": [it["type"] for it in items_meta],
            "encode_s": dt, "te_ckpt": args.te_ckpt, "mode": "ref2va"}
    json.dump(meta, open(os.path.join(args.out, "cond_meta.json"), "w"))
    print(f"[te] wrote {args.out}/cond.bf16 ({tuple(c.shape)}), text_tags {tuple(t.shape)}", flush=True)


if __name__ == "__main__":
    main()
