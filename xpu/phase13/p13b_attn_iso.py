#!/usr/bin/env python3
"""Phase-13b: torch emulation of layer-0 attention (qkv given by gold's qkv_blk0
= our fp GEMM) to isolate the attention op's contribution to the isolated
layer error: torch f32 attention vs gold's attention module output.

Run on B70 (has torch + the gold dumps + torch.finfo). Uses gold's attn module
input / qkv / attn module output dumps.
SPDX-License-Identifier: Apache-2.0
"""
import math
import sys

import numpy as np
import torch

A = "/tmp/xuan-xpu-p13b/work/adaln_gold/"
G2 = "/tmp/xuan-xpu-p13b/work/gold_all/"
S, H = 11221, 5376


def rb(p, sh):
    return torch.from_numpy(np.fromfile(p, dtype=np.uint16)).view(torch.bfloat16).reshape(sh).float()


def rel(a, b):
    a = a.double(); b = b.double()
    return float((a - b).norm() / (b.norm() + 1e-30))


def main():
    G2p = G2 if G2.endswith("/") else G2 + "/"
    Ap = A if A.endswith("/") else A + "/"
    attin = rb(Ap + "L0_attn_module_in.bf16", (S, H))
    qkv_g = rb(G2p + "qkv_blk0.bf16", (S, 21504))
    q, k, v = qkv_g.split(7168, dim=-1)
    print("qkv rms %.3f  q/k/v rms %.2f %.2f %.2f" % (
        float(qkv_g.pow(2).mean().sqrt()), float(q.pow(2).mean().sqrt()),
        float(k.pow(2).mean().sqrt()), float(v.pow(2).mean().sqrt())))
    sys.path.insert(0, "/tmp/xuan-xpu-p13b/work/xpu/phase13")
    sys.path.insert(0, "/tmp/xuan-xpu-p13b/work/xpu/phase6")
    import p6_layout as L
    Ltext = 1231
    refs = torch.load("/tmp/xuan-xpu-p13b/work/samples/p9_ref2va/refs/ref_blocks.pt", map_location="cpu", weights_only=False)
    _, lt, at = L.temporal_shape(39)
    layout = L.PackedLayout(Ltext, lt, 48, 32, at, refs=refs)
    CKPT = ("/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/diffusion_models/"
            "minimax_h3_ref2va_pruned_int8_convrot.safetensors")
    from safetensors import safe_open
    with safe_open(CKPT, framework="pt", device="cpu") as f:
        inv = f.get_tensor("rope.inv_freq").float()
        qn = f.get_tensor("blocks.0.attn.q_norm.weight").float()
        kn = f.get_tensor("blocks.0.attn.k_norm.weight").float()
    cs = L.rope_cos_sin(layout.position_ids, inv)
    cosf = cs[0].float(); sinf = cs[1].float()

    def qknorm_rope(t, wgt, cos, sin, heads=56, hd=128, rot=96):
        t = t.view(S, heads, hd)
        r = 1.0 / torch.sqrt(t.pow(2).mean(-1, keepdim=True) + 1e-5)
        t = (t * r * wgt).to(torch.bfloat16).float()
        x0 = t[..., :rot // 2]; x1 = t[..., rot // 2:rot]
        c = cos[..., :rot // 2].unsqueeze(1); s = sin[..., :rot // 2].unsqueeze(1)
        y0 = x0 * c - x1 * s; y1 = x0 * s + x1 * c
        return torch.cat([y0, y1, t[..., rot:]], dim=-1).to(torch.bfloat16).float()

    qq = qknorm_rope(q, qn, cosf, sinf)
    kk = qknorm_rope(k, kn, cosf, sinf)
    print("qk norm+rope: q rms %.3f k rms %.3f" % (float(qq.pow(2).mean().sqrt()), float(kk.pow(2).mean().sqrt())))
    qqh = qq.view(S, 56, 128).permute(1, 0, 2)
    kkh = kk.view(S, 56, 128).permute(1, 0, 2)
    vh = v.view(S, 56, 128).permute(1, 0, 2).float()
    # per-head chunked fp32 attention (avoid 56 x 11221^2 f32 = 28 GB)
    o = torch.empty(S, 56, 128, dtype=torch.float32)
    scale = 1.0 / math.sqrt(128)
    for hh in range(56):
        a = torch.softmax(torch.matmul(qqh[hh], kkh[hh].transpose(0, 1)) * scale, dim=-1)
        o[:, hh] = torch.matmul(a, vh[hh])
    o = o.reshape(S, 7168)
    print("attention (f32) out rms %.3f" % float(o.pow(2).mean().sqrt()))
    with safe_open(CKPT, framework="pt", device="cpu") as f:
        wo = f.get_tensor("blocks.0.attn.out_proj.weight")
        wos = f.get_tensor("blocks.0.attn.out_proj.weight_scale").float().reshape(-1)
    from comfy_kitchen.tensor.int8_utils import _build_hadamard
    h = _build_hadamard(256, "cpu", torch.float32)
    w_un = ((wo.float() * wos[:, None]).reshape(H, -1, 256) @ h.T).reshape(H, 7168).to(torch.bfloat16)
    d = (o.to(torch.bfloat16) @ w_un.T).float()
    aout = rb(Ap + "L0_attn_module_out.bf16", (S, H))
    print("torch attention(f32)+out_proj vs gold attn_module_out rel: %.4e" % rel(d, aout))
    return 0


if __name__ == "__main__":
    sys.exit(main())
