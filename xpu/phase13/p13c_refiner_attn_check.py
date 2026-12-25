#!/usr/bin/env python3
"""Phase-13c: the XPU refiner attention error.  After the f32-bias condition_proj
fix the GEMM chain is near-exact (qkv 6.5e-5), but the attention output is
6.1e-3 from gold.  Probe: what do the vendor's torch attention ops give on the
same q/k/v (the refiner qkv is bf16, no rope, 56 heads x 128, 1231 rows)?  Compare
torch SDPA (bf16/f32), our f16 sidecar equivalent in torch, etc. against gold's
refiner_attn0 (= out_proj output) / refiner_blk0_out.
"""
import json
import math
import sys

import numpy as np
import torch

G = "/tmp/xuan-xpu-p13c/work/gold_all/"
TE = "/tmp/xuan-xpu-p13c/work/samples/p9_ref2va/te_refs"
CKPT = ("/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/diffusion_models/"
        "minimax_h3_ref2va_pruned_int8_convrot.safetensors")
sys.path.insert(0, "/home/imbelliz/h3-intel/vendor/ComfyUI")


def rb(p, sh):
    return torch.from_numpy(np.fromfile(p, dtype=np.uint16)).view(torch.bfloat16).reshape(sh)


def rel(a, b):
    a = a.float().double(); b = b.float().double()
    return float((a - b).norm() / (b.norm() + 1e-30))


def main():
    import comfy.sd
    import comfy.model_management as mm
    dev = mm.get_torch_device()
    mp = comfy.sd.load_diffusion_model(CKPT, model_options={"dtype": torch.bfloat16})
    dm = mp.model.diffusion_model
    b0 = dm.token_refiner.blocks[0]
    g_qkv = rb(G + "refiner_qkv0.bf16", (1231, 21504)).float()
    g_attn = rb(G + "refiner_attn0.16", (1, 1)) if False else rb(G + "refiner_attn0.bf16", (1231, 5376)).float()
    g_blk0 = rb(G + "refiner_blk0_out.bf16", (1231, 5376)).float()
    with torch.no_grad():
        # (1) the vendor RefinerBlock.attn on gold's qkv-equivalent input: use b0.attn(h) where h = norm1(gold cond_proj_out)
        x = rb(G + "cond_proj_out.bf16", (1231, 5376)).to(dev)
        h = b0.norm1(x)
        # run the vendor attention in torch (comfy optimized_attention)
        out_vendor = b0.attn(h)
        print("vendor b0.attn(h) vs gold refiner_attn0:", rel(out_vendor.cpu(), g_attn))
        # also: manual SDPA paths on the gold qkv (no rope, no qk-norm? the vendor's refiner attention applies q_norm/k_norm!)
        qkv = b0.attn.qkv_proj(h)
        print("vendor qkv_proj(h) vs gold refiner_qkv0:", rel(qkv.cpu(), g_qkv))
        s = 1231
        q, k, v = qkv.split(7168, dim=-1)
        # vendor refiner attention: q_norm/k_norm per head (RMSNorm, no rope) then optimized_attention
        def rms(t, w):
            t = t.view(s, 56, 128)
            return (t.float() * torch.rsqrt(t.float().pow(2).mean(-1, keepdim=True) + 1e-5) * w.float()).to(torch.bfloat16)
        qn = rms(q, b0.attn.q_norm.weight.to(dev))
        kn = rms(k, b0.attn.k_norm.weight.to(dev))
        vv = v.view(s, 56, 128)
        # torch SDPA f32 (via float upcast)
        qf = qn.float().permute(1, 0, 2).unsqueeze(0); kf = kn.float().permute(1, 0, 2).unsqueeze(0); vf = vv.float().permute(1, 0, 2).unsqueeze(0)
        o32 = torch.nn.functional.scaled_dot_product_attention(qf, kf, vf).squeeze(0).permute(1, 0, 2).reshape(s, 7168)
        o32b = o32.to(torch.bfloat16)
        d32 = (o32b.float() @ b0.attn.out_proj.weight.float().to(dev).T) if False else None
        # out_proj via vendor layer
        with torch.no_grad():
            oo = b0.attn.out_proj(o32b)
        print("manual f32-SDPA + vendor out_proj vs gold refiner_attn0:", rel(oo.cpu(), g_attn))
        # how does the vendor Attention.forward compute? call comfy optimized_attention directly
        from comfy.ldm.modules.attention import optimized_attention
        qa = qn.permute(1, 2, 0)  # ?
        print("(skip direct comfy call)")
        # torch sdpa bf16 (same dtype)
        o16 = torch.nn.functional.scaled_dot_product_attention(qn.permute(1, 0, 2).unsqueeze(0), kn.permute(1, 0, 2).unsqueeze(0), vv.permute(1, 0, 2).unsqueeze(0)).squeeze(0).permute(1, 0, 2).reshape(s, 7168)
        oo2 = b0.attn.out_proj(o16)
        print("bf16-SDPA + vendor out_proj vs gold refiner_attn0:", rel(oo2.cpu(), g_attn))
        # our f16 sidecar equivalent: f16 inputs, f16 accum (approximate in torch: f16 matmul then softmax f16?) - skip
        print("checks done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
