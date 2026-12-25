#!/usr/bin/env python3
"""Phase-13c: investigate the adaln f32 GEMV difference: gold adaln_proj.linear
(torch f32 linear on f16-cast weights) vs our adaln_linear_f16 (f32 serial K=8).

* recompute the gold's adaln f32 output from the checkpoint (f16 cast to f32),
  t_emb and the checkpoint adaln weights, and compare against the gold dumps
  (L0_adaln_out_*.f32).
* compare our own raw adaln f32 (dumped by p13_dump_mod6, from the p13c lib if
  available) if present.

Run on B70.
"""
import json
import sys

import numpy as np
import torch

A = "/tmp/xuan-xpu-p13c/work/adaln_gold/"
CKPT = ("/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/diffusion_models/"
        "minimax_h3_ref2va_pruned_int8_convrot.safetensors")
S, H = 11221, 5376


def rel(a, b):
    a = a.float().double(); b = b.float().double()
    return float((a - b).norm() / (b.norm() + 1e-30))


def main():
    t_emb = torch.from_numpy(np.fromfile(A + "L0_t_emb.f32", dtype=np.float32)).reshape(3, 8)
    from safetensors import safe_open
    with safe_open(CKPT, framework="pt", device="cpu") as f:
        w = f.get_tensor("blocks.0.adaln_proj.linear.weight")   # f16 [96768, 8]
        b = f.get_tensor("blocks.0.adaln_proj.linear.bias")     # f16 [96768]
        q = f.get_tensor("blocks.0.adaln_proj.linear.comfy_quant") if "blocks.0.adaln_proj.linear.comfy_quant" in f.keys() else None
    print("weight dtype", w.dtype, tuple(w.shape), "bias", b.dtype)
    gold = [torch.from_numpy(np.fromfile(A + f"L0_adaln_out_{i}.f32", dtype=np.float32)).reshape(9, H) for i in range(6)]
    gold_stack = torch.stack(gold, dim=1)  # [9, 6, H]
    for nm, ww, bb in [("f32 linear (w f16->f32)", w.float(), b.float()),
                       ("f32 linear (w f16, b f16 -> f32)", w.float(), b.float()),
                       ("bf16 linear", w.to(torch.bfloat16).float(), b.to(torch.bfloat16).float())]:
        y = t_emb @ ww.T + bb
        y2 = y.view(9, 6, H)
        print("%-36s vs gold f32 stack rel %.4e" % (nm, rel(y2, gold_stack)))
    # try: linear output layout [M, modalities*expand*H]? gold: x.view(M*modalities, expand*hidden) -> [9, 6*H] then chunk(6,-1) => [9, 6, H]
    # so from [M, 18*H] flat: row r = flat[r*6H : (r+1)*6H] = x.view(9, 6H) -> chunk -> 6 chunks: row r=(t*3+mod), chunk c.
    # flat index = (t*3+mod)*6H + c*H + col ... = t*(18H) + mod*6H + c*H + col
    # our raw_adaln [M=3 rows of ADALN_N=96768=18H]: flat = t*(18H) + (mod*6+c)*H + col  (ordered mod then c)
    flat = (t_emb @ w.float().T + b.float())  # [3, 96768]
    y2 = flat.view(9, 6, H)
    for c in range(6):
        print("  chunk", c, "rel vs gold out", rel(y2[:, c, :], gold[c]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
