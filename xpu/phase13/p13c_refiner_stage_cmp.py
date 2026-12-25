#!/usr/bin/env python3
"""Phase-13c: compare our XPU refiner intermediates (dumped by p13c_refiner_dump)
against the gold dumps (cond_proj_out, refiner_qkv0, refiner_attn0,
refiner_blk0_out, refiner_blk1_out, text_emb) to find which op carries the
0.66-0.96% difference."""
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
S, H = 1231, 5376


def rb(p, sh=None):
    a = torch.from_numpy(np.fromfile(p, dtype=np.uint16)).view(torch.bfloat16)
    return a.reshape(sh) if sh else a


def rel(a, b):
    a = a.float().double(); b = b.float().double()
    return float((a - b).norm() / (b.norm() + 1e-30))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lib", required=True)
    ap.add_argument("--te-dir", required=True)
    ap.add_argument("--refs-dir", required=True)
    ap.add_argument("--gold-dir", required=True)
    ap.add_argument("--out-dir", default="/tmp/xuan-xpu-p13c/work/refiner_dump")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    Gp = a.gold_dir if a.gold_dir.endswith("/") else a.gold_dir + "/"
    os.makedirs(a.out_dir, exist_ok=True)
    cond = rb(os.path.join(a.te_dir, "cond.bf16"), (S, 5120))
    lib = P6Lib(a.lib)
    lib.open(CKPT, 1, 1)
    lib.lib.p13c_refiner_dump.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int, ctypes.c_char_p, ctypes.c_void_p]
    lib.lib.p13c_refiner_dump.restype = ctypes.c_int
    ms = ctypes.c_double(0.0)
    rc = lib.lib.p13c_refiner_dump(lib.h, cond.contiguous().data_ptr(), S, a.out_dir.encode(), ctypes.byref(ms))
    print("[rs] dump rc", rc, "%.1f ms" % ms.value, flush=True)
    D = a.out_dir if a.out_dir.endswith("/") else a.out_dir + "/"
    res = {}
    pairs = [("cond_proj_out_ours.bf16", "cond_proj_out.bf16", (S, H)),
             ("rms1_ours.bf16", None, (S, H)),
             ("qkv_ours.bf16", "refiner_qkv0.bf16", (S, 21504)),
             ("attn_ours.bf16", None, (S, 7168)),
             ("blk0_attn_view.bf16", None, (S, H)),
             ("fc1_ours.bf16", None, (S, 28672)),
             ("sw_ours.bf16", None, (S, 14336)),
             ("blk0_out_ours.bf16", "refiner_blk0_out.bf16", (S, H)),
             ("text_emb_ours.bf16", "text_emb.bf16", (S, H))]
    for ours, gold, sh in pairs:
        o = rb(D + "xp_" + ours, sh)
        if gold:
            g = rb(Gp + gold, sh)
            r = rel(o, g)
            res[ours] = {"vs": gold, "relL2": r, "eq_frac": float((o == g).float().mean())}
            print("[rs] %-22s vs %-22s rel %.4e  eq %.4f" % (ours, gold, r, res[ours]["eq_frac"]), flush=True)
        else:
            res[ours] = {"rms": float(o.float().pow(2).mean().sqrt())}
            print("[rs] %-22s rms %.4f" % (ours, res[ours]["rms"]), flush=True)
    # gold attention module output (refiner_attn0 = after out_proj): our out-proj output is x.t_okv before add.
    # We can infer our out_proj output: blk0_attn_view - cond_proj_out (bf16 add).
    bo = rb(D + "xp_blk0_attn_view.bf16", (S, H)).float()
    cpo = rb(D + "xp_cond_proj_out_ours.bf16", (S, H)).float()
    our_oproj = bo - cpo
    g_attn0 = rb(Gp + "refiner_attn0.bf16", (S, H)).float()
    res["our_oprojm_out_vs_gold_refiner_attn0"] = rel(our_oproj, g_attn0)
    print("[rs] our out_proj output (blk0_attn_view - cond_proj_out) vs gold refiner_attn0: %.4e" % res["our_oprojm_out_vs_gold_refiner_attn0"])
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
