#!/usr/bin/env python3
"""Phase 26 gold: Qwen3-VL 32B (MiniMax-H3 TE, int8 convrot) text-only hidden states.

Runs the owner ComfyUI vendor path READ-ONLY (no changes to vendor/venv):
  - load the TE safetensors via comfy.sd.CLIP with MiniMaxH3TEModel (qwen3vl_32b, 50 layers,
    int8_tensorwise convrot groupsize 256, embed_token bf16, no final norm);
  - tokenize a short raw prompt with the MiniMaxH3 tokenizer (no chat template);
  - run the TE on xpu:0 (or cpu via --device cpu) and dump the unnormalized
    hidden state after layer 50 [S, 5120] + token ids to npz.

The gold is the unnormalized hidden after layer 50 (metadata
output=unnormalized_hidden_after_layer_50; the checkpoint has no model.norm).

Usage:
  te_gold_p26.py --prompt "a cat sitting on a wooden chair" --out /tmp/xuan-xpu-p26/gold.npz
  te_gold_p26.py --tokens-file toks.txt --out ...
"""
import argparse
import json
import os
import sys
import time

VENDOR = "/home/imbelliz/h3-intel/vendor/ComfyUI"
TE_CKPT = ("/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/text_encoders/"
           "qwen3vl_32b_minimax_h3_int8_convrot.safetensors")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--prompt-file", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="xpu:0", help="xpu:0 (default) or cpu")
    ap.add_argument("--te-ckpt", default=TE_CKPT)
    ap.add_argument("--dump-all-layers", action="store_true",
                    help="also request intermediate_output=all (slow / heavy; skipped by default)")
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

    dev = torch.device(args.device)
    t0 = time.time()
    sd, metadata = comfy.utils.load_torch_file(args.te_ckpt, safe_load=True, return_metadata=True)
    meta = metadata.get("minimax_h3_te", {}) if metadata else {}
    print(f"[gold] checkpoint loaded {time.time()-t0:.1f}s tensors={len(sd)} meta={meta}", flush=True)
    detect = llama_detect(sd)

    class Target:
        params = {}
        clip = staticmethod(mm_te.te(**detect))
        tokenizer = mm_te.MiniMaxH3Tokenizer

    pref = "qwen3vl_32b.transformer."
    sd = {pref + k: v for k, v in sd.items()}
    model_options = {"dtype": torch.bfloat16, "load_device": dev,
                     "offload_device": dev if args.device != "cpu" else torch.device("cpu"),
                     "initial_device": dev}
    t0 = time.time()
    clip = comfy.sd.CLIP(target=Target, state_dict=sd, model_options=model_options)
    print(f"[gold] CLIP loaded on {args.device}: {time.time()-t0:.1f}s", flush=True)

    t0 = time.time()
    tokens = clip.tokenize(prompt)
    key = next(iter(tokens))
    toks = [int(t[0]) for t in tokens[key][0]]
    print(f"[gold] tokens={len(toks)} ids={toks[:48]}", flush=True)
    assert len(toks) <= 96, f"prompt too long for this phase ({len(toks)} tokens)"
    out = clip.encode_from_tokens_scheduled(tokens)
    cond, extra = out[0][0], out[0][1]
    dt = time.time() - t0
    print(f"[gold] encode {dt:.2f}s cond={tuple(cond.shape)} dtype={cond.dtype} extra={list(extra.keys())}", flush=True)

    c = cond[0].detach().to("cpu", dtype=torch.bfloat16).contiguous()
    hid = c.view(torch.uint16).numpy()
    hid_f32 = cond[0].detach().float().cpu().numpy()
    np.savez(args.out,
             hidden=hid,                 # uint16 [S, 5120] bf16 bit pattern (view with .view(np.uint16))
             hidden_f32=hid_f32,         # float32 [S, 5120]
             token_ids=np.array(toks, dtype=np.int64),
             prompt=np.array(prompt),
             meta=np.array(json.dumps({"te_ckpt": args.te_ckpt, "device": args.device,
                                       "metadata": meta, "seconds": dt})))
    print(f"[gold] wrote {args.out} hidden={hid.shape} finite={bool(np.isfinite(hid_f32).all())} "
          f"mean={hid_f32.mean():.5f} std={hid_f32.std():.5f}", flush=True)


if __name__ == "__main__":
    main()
