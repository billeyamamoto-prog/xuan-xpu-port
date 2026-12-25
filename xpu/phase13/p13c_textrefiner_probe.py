#!/usr/bin/env python3
"""Phase-13c: probe the XPU text refiner (p6_embed_batch kind=2) against the
gold's intermediate dumps (cond_proj_out, refiner_qkv0, refiner_attn0,
refiner_blk0_out, refiner_blk1_out, text_emb) to find where the refiner's
0.66-0.96% text_emb difference originates.

Also computes the same ops in torch (f32/bf16 emulation) to see whether the
gold's refiner is reproducible bit-exact in torch and where the gap is.
"""
import argparse
import ctypes
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from p13_run_helpers import P6Lib, HIDDEN  # noqa: E402

CKPT = ("/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/diffusion_models/"
        "minimax_h3_ref2va_pruned_int8_convrot.safetensors")


def rb(p, sh):
    return torch.from_numpy(np.fromfile(p, dtype=np.uint16)).view(torch.bfloat16).reshape(sh)


def rel(a, b):
    a = a.float().double(); b = b.float().double()
    return float((a - b).norm() / (b.norm() + 1e-30))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", required=True)
    ap.add_argument("--te-dir", required=True)
    ap.add_argument("--refs-dir", required=True)
    ap.add_argument("--gold-dir", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    Gp = a.gold_dir if a.gold_dir.endswith("/") else a.gold_dir + "/"
    Ltext = int(json.load(open(os.path.join(a.te_dir, "cond_meta.json")))["L"])
    cond = torch.from_numpy(np.fromfile(os.path.join(a.te_dir, "cond.bf16"), dtype=np.uint16)).view(torch.bfloat16).reshape(Ltext, 5120)
    lib = P6Lib(a.lib)
    lib.open(CKPT, 1, 1)
    text_emb, ms = lib.embed(2, cond, torch.bfloat16)
    print("[tr] our XPU text_emb %.1f ms" % ms, flush=True)
    res = {}
    g = {
        "cond_proj_out": rb(Gp + "cond_proj_out.bf16", (Ltext, HIDDEN)),
        "refiner_qkv0": rb(Gp + "refiner_qkv0.bf16", (Ltext, 21504)),
        "refiner_attn0": rb(Gp + "refiner_attn0.bf16", (Ltext, HIDDEN)),
        "refiner_blk0_out": rb(Gp + "refiner_blk0_out.bf16", (Ltext, HIDDEN)),
        "refiner_blk1_out": rb(Gp + "refiner_blk1_out.bf16", (Ltext, HIDDEN)),
        "text_emb": rb(Gp + "text_emb.bf16", (Ltext, HIDDEN)),
    }
    res["our_xpu_text_emb_vs_gold"] = rel(text_emb, g["text_emb"])
    res["our_xpu_text_emb_eq_frac"] = float((text_emb == g["text_emb"]).float().mean())
    print("[tr] our XPU text_emb vs gold: rel %.4e  eq %.4f" % (res["our_xpu_text_emb_vs_gold"], res["our_xpu_text_emb_eq_frac"]), flush=True)
    # per-row rel
    rr = ((text_emb.float() - g["text_emb"].float()).double().norm(dim=1) / g["text_emb"].float().double().norm(dim=1)).float()
    res["our_xpu_text_emb_per_row_rel_quantiles"] = [float(v) for v in torch.quantile(rr, torch.tensor([0.5, 0.9, 0.99, 1.0], dtype=torch.float32))]
    print("[tr] per-row rel quantiles:", res["our_xpu_text_emb_per_row_rel_quantiles"])
    # does our text_emb have same rms
    res["our_rms"] = float(text_emb.float().pow(2).mean().sqrt())
    res["gold_rms"] = float(g["text_emb"].pow(2).mean().sqrt())
    print("[tr] rms ours %.4f gold %.4f" % (res["our_rms"], res["gold_rms"]))
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
