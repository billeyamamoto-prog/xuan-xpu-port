#!/usr/bin/env python3
"""Phase-13d: identify the exact arithmetic of comfy_kitchen's
rms_rope_split_half_ (the gold's fused per-head RMSNorm + split-half RoPE).
Try torch variants:
  norm:  x_bf16 * inv_rms * scale (f32) -> bf16  (as the triton reference)
  rope:  bf16 products vs f32 products; bf16 cos/sin table (as the vendor makes)
Compare against the vendor op output."""
import sys

import numpy as np
import torch

WORK = "/tmp/xuan-xpu-p13d/work"


def rel(a, b):
    a = a.float().double(); b = b.float().double()
    return float((a - b).norm() / (b.norm() + 1e-30))


def main():
    sys.path.insert(0, "/home/imbelliz/h3-intel/vendor/ComfyUI")
    import comfy.model_management as mm
    import comfy.quant_ops
    sys.path.insert(0, WORK + "/xpu/phase13")
    sys.path.insert(0, WORK + "/xpu/phase6")
    import p6_layout as L
    dev = mm.get_torch_device()
    S = 11221
    # use random q/k with realistic scale (rms ~ 70 like L49) and 56 heads x 128
    torch.manual_seed(0)
    q = (torch.randn(1, S, 56, 128) * 70).to(torch.bfloat16).to(dev)
    k = (torch.randn(1, S, 56, 128) * 70).to(torch.bfloat16).to(dev)
    qw = (torch.randn(128) * 0.1 + 1).to(torch.float32).to(dev)
    kw = (torch.randn(128) * 0.1 + 1).to(torch.float32).to(dev)
    refs = torch.load(WORK + "/samples/p9_ref2va/refs/ref_blocks.pt", map_location="cpu", weights_only=False)
    _, lt, at = L.temporal_shape(39)
    layout = L.PackedLayout(1231, lt, 48, 32, at, refs=refs)
    inv = torch.load
    from safetensors import safe_open
    CKPT = ("/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/diffusion_models/"
            "minimax_h3_ref2va_pruned_int8_convrot.safetensors")
    with safe_open(CKPT, framework="pt", device="cpu") as f:
        inv = f.get_tensor("rope.inv_freq").float()
    pos = layout.position_ids.to(torch.float32).to(dev)
    per_axis = pos.unsqueeze(-1) * inv.to(dev).view(1, 1, -1)
    tf, hf, wf = per_axis.unbind(dim=1)
    half = torch.cat((tf, hf, wf), dim=-1)
    angles = torch.cat((half, half), dim=-1)
    ang = angles[:, :angles.shape[-1] // 2]
    c, s = torch.cos(ang), torch.sin(ang)
    table_bf = torch.stack([c, -s, s, c], dim=-1).reshape(1, S, 1, ang.shape[1], 2, 2).to(torch.bfloat16)
    with torch.no_grad():
        qv = q.clone(); kv = k.clone()
        q_ref, k_ref = comfy.quant_ops.ck.rms_rope_split_half_(qv, kv, table_bf, qw, kw, epsilon=1e-5, rot_dim=96)
        # variant A: norm bf16, rope f32 cos/sin f32 products -> bf16
        x = q.float()
        inv_rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5)
        xn = (x * inv_rms * qw.view(1, 1, 1, 128)).to(torch.bfloat16).float()
        x0, x1 = xn[..., :48], xn[..., 48:96]
        cf = torch.cos(ang).unsqueeze(0).unsqueeze(2)  # [1,S,1,48]
        sf = torch.sin(ang).unsqueeze(0).unsqueeze(2)
        o0 = cf * x0 - sf * x1
        o1 = sf * x0 + cf * x1
        outA = torch.cat([o0, o1, xn[..., 96:]], dim=-1).to(torch.bfloat16)
        print("A f32 cos/sin, f32 products:", rel(outA, q_ref))
        # variant B: bf16 cos/sin (table), f32 products
        cb = torch.cos(ang).to(torch.bfloat16).float().unsqueeze(0).unsqueeze(2)
        sb = torch.sin(ang).to(torch.bfloat16).float().unsqueeze(0).unsqueeze(2)
        o0 = cb * x0 - sb * x1
        o1 = sb * x0 + cb * x1
        outB = torch.cat([o0, o1, xn[..., 96:]], dim=-1).to(torch.bfloat16)
        print("B bf16 cos/sin, f32 products:", rel(outB, q_ref))
        # variant C: bf16 cos/sin, products rounded to bf16 then added in f32?
        o0 = (cb * x0).to(torch.bfloat16).float() + (-sb * x1).to(torch.bfloat16).float()
        o1 = (sb * x0).to(torch.bfloat16).float() + (cb * x1).to(torch.bfloat16).float()
        outC = torch.cat([o0, o1, xn[..., 96:]], dim=-1).to(torch.bfloat16)
        print("C bf16 cos/sin, products->bf16 then add:", rel(outC, q_ref))
        # variant D: all bf16 arithmetic (bf16 tensor ops in torch)
        xb = xn.to(torch.bfloat16)
        cbt = torch.cos(ang).to(torch.bfloat16).unsqueeze(0).unsqueeze(2)
        sbt = torch.sin(ang).to(torch.bfloat16).unsqueeze(0).unsqueeze(2)
        x0b, x1b = xb[..., :48], xb[..., 48:96]
        o0 = cbt * x0b - sbt * x1b
        o1 = sbt * x0b + cbt * x1b
        outD = torch.cat([o0, o1, xb[..., 96:]], dim=-1)
        print("D all bf16 torch ops:", rel(outD, q_ref))
        # variant E: norm computed as bf16 x * rsqrt (f32) * float(scale_bf16)
        x = q.float()
        inv_rms = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5)
        xn2 = (x * inv_rms * qw.to(torch.bfloat16).float().view(1, 1, 1, 128)).to(torch.bfloat16).float()
        x0, x1 = xn2[..., :48], xn2[..., 48:96]
        o0 = cb * x0 - sb * x1
        o1 = sb * x0 + cb * x1
        outE = torch.cat([o0, o1, xn2[..., 96:]], dim=-1).to(torch.bfloat16)
        print("E like B but scale bf16-rounded:", rel(outE, q_ref))
        print("ref rms", float(q_ref.float().pow(2).mean().sqrt()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
