#!/usr/bin/env python3
"""Phase-13c: the gold attention input (attn_in_blk0 = L0_attn_module_in) vs the
vendor's own _mod_scale_shift formula in torch.  Investigate the 6e-3 gap:
maybe the vendor applies the modulation with a fused kernel using fp32
(not the bf16 rounding we assumed)."""
import json
import sys

import numpy as np
import torch

G = "/tmp/xuan-xpu-p13c/work/gold_all/"
A = "/tmp/xuan-xpu-p13c/work/adaln_gold/"
S, H = 11221, 5376


def rb(p, sh):
    return torch.from_numpy(np.fromfile(p, dtype=np.uint16)).view(torch.bfloat16).reshape(sh).float()


def rel(a, b):
    a = a.float().double(); b = b.float().double()
    return float((a - b).norm() / (b.norm() + 1e-30))


def main():
    n1 = rb(A + "L0_norm1_out.bf16", (S, H))
    attin = rb(A + "L0_attn_module_in.bf16", (S, H))
    g = [torch.from_numpy(np.fromfile(A + f"L0_adaln_out_{i}.f32", dtype=np.float32)).reshape(9, H) for i in range(6)]
    segs = json.load(open(A + "L0_mod_segments.json"))
    # variant 1: h = norm1_out (bf16); mul_(1 + scale_bf16); add_(shift_bf16)  [our assumption]
    v1 = torch.empty_like(n1)
    # variant 2: mul_(1 + scale_f32 -> bf16 rounding after product) : (h * (1+scale_f32)) then cast bf16
    v2 = torch.empty_like(n1)
    # variant 3: f32 all: bf16(n1_f32 * (1+scale_f32) + shift_f32)
    v3 = torch.empty_like(n1)
    for a0, b0, row in segs:
        sc = g[1][row]; sh = g[0][row]
        v1[a0:b0] = ((n1[a0:b0] * (1.0 + sc).to(torch.bfloat16)).to(torch.bfloat16) + sh.to(torch.bfloat16)).to(torch.bfloat16)
        v2[a0:b0] = (n1[a0:b0] * (1.0 + sc)).to(torch.bfloat16).float() + sh.to(torch.bfloat16).float()
        v2[a0:b0] = v2[a0:b0].to(torch.bfloat16)
        v3[a0:b0] = (n1[a0:b0] * (1.0 + sc) + sh).to(torch.bfloat16)
    for nm, v in [("v1 bf16 ops", v1), ("v2 mul f32", v2), ("v3 all f32", v3)]:
        print(nm, "vs gold attn_in:", rel(v, attin), " eq", float((v == attin).float().mean()))
    # find rows where the difference is largest
    d = (v3 - attin).abs().amax(dim=1)
    top = torch.topk(d, 5)
    print("v3 worst rows:", [(int(i), round(float(x), 3)) for i, x in zip(top.indices, top.values)])
    i = int(top.indices[0])
    print("row", i, "segment row tag:", [s for s in segs if s[0] <= i < s[1]])
    print("n1 rms %.3f attin rms %.3f" % (float(n1.pow(2).mean().sqrt()), float(attin.pow(2).mean().sqrt())))
    # try: maybe the vendor's norm1 is not our norm1_out? compare norm1_out with rms_norm(in_blk0) computed by torch
    xin = rb(G + "in_blk0.bf16", (S, H))
    nw = rb(A + "L0_norm1_weight.bf16", (H,))
    import torch.nn.functional as F
    torch_n1 = F.rms_norm(xin.to(torch.bfloat16), (H,), nw.to(torch.bfloat16), 1e-5)
    print("torch rms_norm(bf16) vs gold norm1_out:", rel(torch_n1.float(), n1), " eq", float((torch_n1.float() == n1).float().mean()))
    print("torch rms_norm f32 emu vs gold norm1_out:", rel((xin * torch.rsqrt(xin.pow(2).mean(-1, keepdim=True) + 1e-5) * nw).to(torch.bfloat16).float(), n1))
    # do with the vendor's _mod_scale_shift function directly (vendor code)
    sys.path.insert(0, "/home/imbelliz/h3-intel/vendor/ComfyUI")
    try:
        from comfy.ldm.minimax.model import _mod_scale_shift
        out = _mod_scale_shift(torch_n1.clone(), [torch.from_numpy(np.fromfile(A + f"L0_adaln_out_{i}.f32", dtype=np.float32)).reshape(9, H) for i in range(6)][0],
                               [torch.from_numpy(np.fromfile(A + f"L0_adaln_out_{i}.f32", dtype=np.float32)).reshape(9, H) for i in range(6)][1], segs)
        print("vendor _mod_scale_shift(torch_n1, shift, scale, segs) vs gold attn_in:", rel(out.float(), attin), " eq", float((out.float() == attin).float().mean()))
    except Exception as e:
        print("vendor _mod_scale_shift err:", e)
    return 0


if __name__ == "__main__":
    sys.exit(main())
