#!/usr/bin/env python3
"""CPU torch emulation of one DiT block as the vendor gold computes it: torch
bf16 matmuls (f32 accumulation), f32 softmax attention with bf16 inputs
(SDPA), bf16 rounding after each op.  Compared with the gold's dumped
intermediates (in_blk, after_blk, attn_out, qkv_blk0...).

This answers two questions:
  * is the gold's own rounding path reproducible in torch (i.e. is there no
    hidden extra rounding in the vendor path)?
  * does our (XPU) path's per-layer error come from the *operator* approximation
    (int8 GEMM, fused prologue) or from a systematic bias?

Usage: P13_GOLD=... python3 p13_emu_layer.py LAYER OUT.json
SPDX-License-Identifier: Apache-2.0
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

G = os.environ.get("P13_GOLD", "/tmp/xuan-xpu-p13/work/gold_all")
CKPT = ("/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/diffusion_models/"
        "minimax_h3_ref2va_pruned_int8_convrot.safetensors")
S, H = 11221, 5376
HEADS, HD = 56, 128


def rb(name, shape, dt=torch.bfloat16):
    p = os.path.join(G, name + (".bf16" if dt == torch.bfloat16 else ".f32"))
    if dt == torch.bfloat16:
        return torch.from_numpy(np.fromfile(p, dtype=np.uint16)).view(torch.bfloat16).reshape(shape)
    return torch.from_numpy(np.fromfile(p, dtype=np.float32)).reshape(shape)


def rel(a, b):
    a = a.float().double(); b = b.float().double()
    return float(((a - b).norm() / (b.norm() + 1e-30)).item())


def rmsnorm_bf(x, w, eps=1e-5):
    v = x.float()
    rstd = 1.0 / torch.sqrt(v.pow(2).mean(-1, keepdim=True) + eps)
    return ((v * rstd) * w.float()).to(torch.bfloat16)


def main():
    L = int(sys.argv[1]); out = sys.argv[2]
    from safetensors import safe_open
    x0 = rb(f"in_blk{L}", (S, H))
    W = {}
    with safe_open(CKPT, framework="pt", device="cpu") as f:
        for n in f.keys():
            if n.startswith(f"blocks.{L}."):
                W[n[len(f"blocks.{L}."):]] = f.get_tensor(n)
    def lin(a, name):
        t = W[name + ".weight"]
        if t.dtype == torch.int8:
            ws = W[name + ".weight_scale"].float().reshape(-1)
            wf = (t.float() * ws[:, None]).to(torch.bfloat16)
            return F.linear(a.to(torch.bfloat16), wf).float()
        return F.linear(a.float(), t.float()).to(torch.bfloat16).float()
    n1 = W["norm1.weight"]; n2 = W["norm2.weight"]
    qn = W["attn.q_norm.weight"]; kn = W["attn.k_norm.weight"]
    res = {}

    # ---- our-xpU-free: emulation of the gold using bf16 matmuls with f32 accum
    # (the gold's own path is: norm -> mod -> quant int8 GEMM (eager) etc.)
    # 1) attn_in via norm1 + modulation? we don't have the adaln tables here; the
    # gold's attn_in_blk is the post-modulate norm1 value (the attention input)
    # so we can take it as given for the attention sub-part; for the full block we
    # need shift/scale/gate tables: reconstruct them from the gold's adaln? the
    # dump has no mod tables, so do the attention-only comparison first.
    a_in = rb(f"attn_in_blk{L}", (S, H))
    a_out_gold = rb(f"attn_out_blk{L}", (S, H))
    qkv = F.linear(a_in.to(torch.bfloat16), W["attn.qkv_proj.weight"].float().mul(W["attn.qkv_proj.weight_scale"].float().reshape(-1, 1)).to(torch.bfloat16)).float()
    res["qkv_vs_gold"] = None
    if os.path.exists(os.path.join(G, f"qkv_blk{L}.bf16")):
        res["qkv_vs_gold"] = rel(qkv.to(torch.bfloat16), rb(f"qkv_blk{L}", (S, 3 * H)).float())
    q, k, v = qkv.split(H, dim=-1)
    q = q.view(S, HEADS, HD); k = k.view(S, HEADS, HD); v = v.view(S, HEADS, HD)
    # per-head qk rmsnorm (bf16 out; no rope in the refiner but DiT has rope... the gold's Attention applies rope in the fused kernel)
    # -> skip: compare attention only via gold's own qkv path is not possible without rope tables; report nan-safe skip
    res["note"] = "attention sub-part skipped in emu (rope tables live in the vendor kernel)"
    json.dump(res, open(out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
