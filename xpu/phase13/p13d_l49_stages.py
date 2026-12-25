#!/usr/bin/env python3
"""Phase-13d: find where the L49 attention branch goes wrong.  Compare our
dumps (qkv, qkv_rope, delta1) against torch references computed from gold's
attn_in_blk49 with the dequantised weights (bf16 GEMM), and against the qk
RMSNorm + RoPE reference."""
import json
import sys

import numpy as np
import torch

D = "/tmp/xuan-xpu-p13d/work/fpstage49/"
G = "/tmp/xuan-xpu-p13d/work/gold_all/"
CKPT = ("/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/diffusion_models/"
        "minimax_h3_ref2va_pruned_int8_convrot.safetensors")
S, H = 11221, 5376
B = 49


def rb(p, sh=None):
    a = torch.from_numpy(np.fromfile(p, dtype=np.uint16)).view(torch.bfloat16)
    return a.reshape(sh) if sh else a


def rel(a, b):
    a = a.float().double(); b = b.float().double()
    return float((a - b).norm() / (b.norm() + 1e-30))


def main():
    sys.path.insert(0, "/home/imbelliz/h3-intel/vendor/ComfyUI")
    import comfy.model_management as mm
    dev = mm.get_torch_device()
    from safetensors import safe_open
    from comfy_kitchen.tensor.int8_utils import _build_hadamard
    sys.path.insert(0, "/tmp/xuan-xpu-p13d/work/xpu/phase13")
    sys.path.insert(0, "/tmp/xuan-xpu-p13d/work/xpu/phase6")
    import p6_layout as L

    h = _build_hadamard(256, "cpu", torch.float32)

    def dequant(name):
        with safe_open(CKPT, framework="pt", device="cpu") as f:
            w = f.get_tensor(name + ".weight")
            ws = f.get_tensor(name + ".weight_scale").float().reshape(-1)
        if w.dtype == torch.int8:
            wu = ((w.float() * ws[:, None]).reshape(w.shape[0], -1, 256) @ h.T).reshape(w.shape[0], w.shape[1]).to(torch.bfloat16)
            return wu.to(dev)
        return w.to(dev)

    attin = rb(G + f"attn_in_blk{B}.bf16", (S, H)).float()
    our_qkv = rb(D + f"xp13b_s{B}_qkv.bf16", (S, 21504)).float()
    our_rope = rb(D + f"xp13b_s{B}_qkv_rope.bf16", (S, 21504)).float()
    wqkv = dequant(f"blocks.{B}.attn.qkv_proj")
    with torch.no_grad():
        qkv_ref = torch.nn.functional.linear(attin.to(dev).to(torch.bfloat16), wqkv).cpu().float()
    print("our qkv vs torch bf16-gemm(gold attn_in): %.4e" % rel(our_qkv, qkv_ref))
    print("our qkv_rope rms %.3f our qkv rms %.3f" % (float(our_rope.pow(2).mean().sqrt()), float(our_qkv.pow(2).mean().sqrt())))
    # qk RMSNorm + rope reference in torch
    with safe_open(CKPT, framework="pt", device="cpu") as f:
        qn = f.get_tensor(f"blocks.{B}.attn.q_norm.weight").float().to(dev)
        kn = f.get_tensor(f"blocks.{B}.attn.k_norm.weight").float().to(dev)
        inv = f.get_tensor("rope.inv_freq").float()
    refs = torch.load("/tmp/xuan-xpu-p13d/work/samples/p9_ref2va/refs/ref_blocks.pt", map_location="cpu", weights_only=False)
    Ltext = 1231
    _, lt, at = L.temporal_shape(39)
    layout = L.PackedLayout(Ltext, lt, 48, 32, at, refs=refs)
    cs = L.rope_cos_sin(layout.position_ids, inv)
    cosf = cs[0].float().to(dev).unsqueeze(1)  # [S,1,48]
    sinf = cs[1].float().to(dev).unsqueeze(1)

    def qknorm_rope(t, wgt):
        # t [S,7168] -> [S,56,128]
        x = t.view(S, 56, 128).to(dev)
        r = torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-5)
        x = (x.float() * r * wgt.view(1, 1, 128)).to(torch.bfloat16).float()
        x0 = x[..., :48]; x1 = x[..., 48:96]
        y0 = x0 * cosf - x1 * sinf
        y1 = x0 * sinf + x1 * cosf
        out = torch.cat([y0, y1, x[..., 96:]], dim=-1)
        return out.to(torch.bfloat16).reshape(S, 7168).cpu().float()

    q, k, v = qkv_ref.split(7168, dim=-1)
    qr = qknorm_rope(q, qn)
    kr = qknorm_rope(k, kn)
    rope_ref = torch.cat([qr, kr, v.to(dev).cpu().float()], dim=-1)
    print("our qkv_rope vs torch qk-norm+rope ref: %.4e" % rel(our_rope, rope_ref))
    # also compare the attention output using our rope vs ref
    return 0


if __name__ == "__main__":
    sys.exit(main())
