#!/usr/bin/env python3
"""Phase-13d: reproduce the gold attention branch for a layer with the vendor'd
own ops: bf16 qkv GEMM (dequant weight) -> comfy_kitchen rms_rope_split_half_
(fused per-head RMSNorm + split-half rope with bf16 rotation matrices) ->
torch SDPA (bf16) -> out_proj (bf16 GEMM, dequant weight), and compare with
gold's attn_out_blk{L} dump and with our fp block delta1 dump.

This tells whether the L49 attention-branch discrepancy is in the qk-norm+rope
rounding (bf16 rotation matrices / eps) or elsewhere."""
import sys

import numpy as np
import torch

B = int(sys.argv[1]) if len(sys.argv) > 1 else 49
WORK = "/tmp/xuan-xpu-p13d/work"


def rb(p, sh=None):
    a = torch.from_numpy(np.fromfile(p, dtype=np.uint16)).view(torch.bfloat16)
    return a.reshape(sh) if sh else a


def rel(a, b):
    a = a.float().double(); b = b.float().double()
    return float((a - b).norm() / (b.norm() + 1e-30))


def main():
    sys.path.insert(0, "/home/imbelliz/h3-intel/vendor/ComfyUI")
    import comfy.model_management as mm
    import comfy.quant_ops
    from safetensors import safe_open
    from comfy_kitchen.tensor.int8_utils import _build_hadamard
    sys.path.insert(0, WORK + "/xpu/phase13")
    sys.path.insert(0, WORK + "/xpu/phase6")
    import p6_layout as L

    dev = mm.get_torch_device()
    S, H = 11221, 5376
    CKPT = ("/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/diffusion_models/"
            "minimax_h3_ref2va_pruned_int8_convrot.safetensors")
    h = _build_hadamard(256, "cpu", torch.float32)

    def dequant(name):
        with safe_open(CKPT, framework="pt", device="cpu") as f:
            w = f.get_tensor(name + ".weight")
            ws = f.get_tensor(name + ".weight_scale").float().reshape(-1)
        wu = ((w.float() * ws[:, None]).reshape(w.shape[0], -1, 256) @ h.T).reshape(w.shape[0], w.shape[1]).to(torch.bfloat16)
        return wu.to(dev)

    attin = rb(WORK + f"/gold_all/attn_in_blk{B}.bf16", (S, H)).to(dev)
    gold_attn_out = rb(WORK + f"/gold_all/attn_out_blk{B}.bf16", (S, H)).float()
    wqkv = dequant(f"blocks.{B}.attn.qkv_proj")
    wout = dequant(f"blocks.{B}.attn.out_proj")
    with safe_open(CKPT, framework="pt", device="cpu") as f:
        qw = f.get_tensor(f"blocks.{B}.attn.q_norm.weight").float().to(dev)
        kw = f.get_tensor(f"blocks.{B}.attn.k_norm.weight").float().to(dev)
        inv = f.get_tensor("rope.inv_freq").float()
    refs = torch.load(WORK + "/samples/p9_ref2va/refs/ref_blocks.pt", map_location="cpu", weights_only=False)
    _, lt, at = L.temporal_shape(39)
    layout = L.PackedLayout(1231, lt, 48, 32, at, refs=refs)
    pos = layout.position_ids.to(torch.float32).to(dev)
    per_axis = pos.unsqueeze(-1) * inv.to(dev).view(1, 1, -1)
    tf, hf, wf = per_axis.unbind(dim=1)
    half = torch.cat((tf, hf, wf), dim=-1)
    angles = torch.cat((half, half), dim=-1)
    ang = angles[:, :angles.shape[-1] // 2]
    c, s = torch.cos(ang), torch.sin(ang)
    table = torch.stack([c, -s, s, c], dim=-1).reshape(1, angles.shape[0], 1, ang.shape[1], 2, 2).to(torch.bfloat16)
    with torch.no_grad():
        qkv = torch.nn.functional.linear(attin.to(torch.bfloat16), wqkv)
        q, k, v = qkv.split(7168, dim=-1)
        q = q.view(1, S, 56, 128).clone()
        k = k.view(1, S, 56, 128).clone()
        q2, k2 = comfy.quant_ops.ck.rms_rope_split_half_(q, k, table, qw, kw, epsilon=1e-5, rot_dim=96)
        q2 = q2[0].transpose(0, 1).unsqueeze(0)
        k2 = k2[0].transpose(0, 1).unsqueeze(0)
        vv = v.view(S, 56, 128).transpose(0, 1).unsqueeze(0).contiguous()
        o = torch.nn.functional.scaled_dot_product_attention(q2, k2, vv)
        o = o.squeeze(0).transpose(0, 1).reshape(S, 7168).to(torch.bfloat16)
        out = torch.nn.functional.linear(o, wout).cpu().float()
    print("vendor ops (ck rms_rope + SDPA bf16 + out_proj) vs gold attn_out_blk%d: %.4e" % (B, rel(out, gold_attn_out)))
    # also compare with our kernel's qkv_rope dump (from fpstage<B>)
    dpath = WORK + f"/fpstage49/xp13b_s{B}_qkv_rope.bf16"
    import os
    if os.path.exists(dpath):
        ours = rb(dpath, (S, 21504)).float()
        ref = torch.cat([q2[0].transpose(0, 1).reshape(S, 7168).cpu().float(),
                         k2[0].transpose(0, 1).reshape(S, 7168).cpu().float(),
                         vv[0].transpose(0, 1).reshape(S, 7168).cpu().float()], dim=-1)
        print("our qkv_rope vs vendor qkv_rope: %.4e" % rel(ours, ref))
    return 0


if __name__ == "__main__":
    sys.exit(main())
