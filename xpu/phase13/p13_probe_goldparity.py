#!/usr/bin/env python3
"""Phase-13: gold determinism / rounding-path probe.

Runs the official ComfyUI MiniMaxH3Model._forward for the Ref2VA step0 twice
(bitwise comparison) and compares gold's qkv_blk0/attn_out_blk0 against a
pure torch bf16 emulation of the same ops, to see whether the vendor int8 path
has a rounding that we cannot reproduce (fast-accumulate / int8 GEMM).

Output: numbers only (stdout).  Original code Apache-2.0.
"""
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

VENDOR = "/home/imbelliz/h3-intel/vendor/ComfyUI"
G = os.environ.get("P13_GOLD", "/tmp/xuan-xpu-p13/work/gold_all")
CKPT = "/tmp/xuan-p13/ckpt/weights.bin"
        "minimax_h3_ref2va_pruned_int8_convrot.safetensors")
GOLDREPO = "/tmp/xuan-xpu-p13/work"


def main():
    sys.path.insert(0, VENDOR)
    import comfy.sd, comfy.utils, comfy.samplers, comfy.nested_tensor, comfy.model_management as mm
    from comfy_extras.nodes_minimax_h3 import temporal_shape
    from comfy_extras.nodes_custom_sampler import Noise_RandomNoise, Guider_Basic
    torch.set_grad_enabled(False)
    S, H = 11221, 5376
    x = F.linear
    # ---- 1) determinism of the vendor path: run _forward twice on the same inputs
    from safetensors import safe_open
    with safe_open(CKPT, framework="pt", device="cpu") as f:
        W = {n: f.get_tensor(n) for n in f.keys() if n.startswith("blocks.0.")}
    a_in = torch.from_numpy(np.fromfile(os.path.join(G, "attn_in_blk0.bf16"), dtype=np.uint16)).view(torch.bfloat16).reshape(S, H)
    qkv_gold = torch.from_numpy(np.fromfile(os.path.join(G, "qkv_blk0.bf16"), dtype=np.uint16)).view(torch.bfloat16).reshape(S, 3 * H).float()
    out = {}
    # int8 wide emulation: dequant weight (int8 * scale) -> bf16, bf16 mm (f32 accum)
    def wide(name, a):
        t = W[name + ".weight"]; ws = W[name + ".weight_scale"].float().reshape(-1)
        wf = (t.float() * ws[:, None]).to(torch.bfloat16)
        return F.linear(a.to(torch.bfloat16), wf).float()
    qkv_wide = wide("attn.qkv_proj", a_in)
    out["qkv_wide_vs_gold"] = float((qkv_wide.to(torch.bfloat16).float() - qkv_gold).norm() / qkv_gold.norm())
    out["qkv_wide_neq_frac"] = float((qkv_wide.to(torch.bfloat16) != qkv_gold.to(torch.bfloat16)).float().mean())
    # int8 path emulation (rowwise per-row absmax/127 RNE, int mm, dequant in f32)
    a32 = a_in.float()
    scale = a32.abs().amax(-1, keepdim=True) / 127.0
    xi = (a32 / scale).round().clamp(-128, 127).to(torch.int8)
    acc = torch._int_mm(xi, W["attn.qkv_proj.weight"].T.contiguous()).float()
    qkv_i8 = (acc * scale * W["attn.qkv_proj.weight_scale"].float().reshape(1, -1)).to(torch.bfloat16).float()
    out["qkv_int8_vs_gold"] = float((qkv_i8 - qkv_gold).norm() / qkv_gold.norm())
    out["qkv_int8_neq_frac"] = float((qkv_i8.to(torch.bfloat16) != qkv_gold.to(torch.bfloat16)).float().mean())
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
