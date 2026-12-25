#!/usr/bin/env python3
"""Phase-6 text encoder stage: prompt -> MiniMax H3 conditioning (Qwen3-VL hidden states).

Runs the vendor ComfyUI Qwen3-VL-32B (truncated 50-layer) text encoder on the
owner venv's torch-xpu (read-only imports; nothing in the venv/ComfyUI tree is
modified).  The output is exactly what ComfyUI's MiniMaxH3ImageToVideo node
hands to the DiT's `c_crossattn`:
    cond        float/bf16 [1, L, 5120]  (unnormalised hidden state after layer 50)
    token_tags  int64      [L]           (vision pad/token tag 0, text tag 1)

Usage:
  p6_te.py --out DIR --prompt "..." [--frames 39 --width 512 --height 768]
  p6_te.py --out DIR --prompt-file prompt.txt
  p6_te.py --self-test            # TE parity against a tiny reference is not needed:
                                  # the TE is ComfyUI's own code path; we only dump it.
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
    ap.add_argument("--frames", type=int, default=39)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--height", type=int, default=768)
    ap.add_argument("--text-ckpt", default=TE_CKPT)
    args = ap.parse_args()

    prompt = args.prompt
    if args.prompt_file:
        prompt = open(args.prompt_file, encoding="utf-8").read()
    if prompt is None:
        ap.error("--prompt or --prompt-file required")

    sys.path.insert(0, VENDOR)
    import torch
    import comfy.utils
    import comfy.sd
    import comfy.text_encoders.minimax as mm_te
    from comfy.text_encoders.hunyuan_video import llama_detect

    t0 = time.time()
    sd, metadata = comfy.utils.load_torch_file(args.text_ckpt, safe_load=True, return_metadata=True)
    print(f"[te] checkpoint loaded ({time.time()-t0:.1f}s, {len(sd)} tensors)", flush=True)

    # replicate what comfy.sd.load_text_encoder_state_dicts does for TEModel.QWEN3VL_32B:
    #   clip_target.clip = minimax.te(**llama_detect(sd)); tokenizer = MiniMaxH3Tokenizer
    detect = llama_detect(sd)
    print(f"[te] llama_detect: dtype_llama={detect.get('dtype_llama')} quant={'yes' if 'llama_quantization_metadata' in detect else 'no'}", flush=True)

    class Target:
        params = {}
        clip = staticmethod(mm_te.te(**detect))
        tokenizer = mm_te.MiniMaxH3Tokenizer

    # the CLIP loader exposes the TE as `qwen3vl_32b.transformer.*`; prefix the
    # flat checkpoint keys accordingly (ComfyUI's load_text_encoder_state_dicts
    # normally does this through the SD1ClipModel name).
    pref = "qwen3vl_32b.transformer."
    sd = {pref + k: v for k, v in sd.items()}
    model_options = {"dtype": torch.bfloat16, "load_device": torch.device("xpu:0"),
                     "offload_device": torch.device("cpu"), "initial_device": torch.device("xpu:0")}
    t0 = time.time()
    clip = comfy.sd.CLIP(target=Target, state_dict=sd, model_options=model_options)
    print(f"[te] CLIP (Qwen3-VL 32B int8) on xpu: {time.time()-t0:.1f}s", flush=True)

    # tokenize like MiniMaxH3ImageToVideo: clip.tokenize(prompt, images=[]) (raw text, no chat template)
    t0 = time.time()
    tokens = clip.tokenize(prompt, images=[])
    cond_out = clip.encode_from_tokens_scheduled(tokens)
    cond, extra = cond_out[0][0], cond_out[0][1]
    tags = extra.get("minimax_token_tags")
    dt = time.time() - t0
    print(f"[te] encode: {dt:.2f}s  cond={tuple(cond.shape)} dtype={cond.dtype} tags={None if tags is None else tuple(tags.shape)}", flush=True)

    os.makedirs(args.out, exist_ok=True)
    # cond is [1, L, 5120] in bf16 -> save raw bf16 bytes (little endian uint16) + meta json
    c = cond[0].detach().to("cpu", dtype=torch.bfloat16).contiguous()
    c.view(torch.uint16).numpy().tofile(os.path.join(args.out, "cond.bf16"))
    # also a float32 copy for parity/reference tooling
    cond[0].detach().float().cpu().numpy().tofile(os.path.join(args.out, "cond.f32"))
    t = tags.detach().to("cpu", dtype=torch.int32).contiguous() if tags is not None else None
    if t is not None:
        t.numpy().tofile(os.path.join(args.out, "text_tags.i32"))
    meta = {"L": int(c.shape[0]), "text_dim": int(c.shape[1]), "prompt": prompt,
            "frames": args.frames, "width": args.width, "height": args.height,
            "encode_s": dt, "te_ckpt": args.text_ckpt}
    json.dump(meta, open(os.path.join(args.out, "cond_meta.json"), "w"))
    print(f"[te] wrote {args.out}/cond.bf16 ({c.shape}), text_tags={None if t is None else t.shape}", flush=True)


if __name__ == "__main__":
    main()
