#!/usr/bin/env python3
"""Phase-13c: dump the condition_proj inputs (cond bf16, condition_proj weight
bf16, bias bf16, gold cond_proj_out bf16) to files for the oneDNN bias-probe."""
import json

import numpy as np
import torch

TE = "/tmp/xuan-xpu-p13c/work/samples/p9_ref2va/te_refs"
G = "/tmp/xuan-xpu-p13c/work/gold_all/"
CKPT = ("/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/diffusion_models/"
        "minimax_h3_ref2va_pruned_int8_convrot.safetensors")
O = "/tmp/xuan-xpu-p13c/work/"


def save(name, t):
    a = t.reshape(-1).to(torch.bfloat16).view(torch.uint16).numpy()
    a.tofile(O + name)


cond = torch.from_numpy(np.fromfile(TE + "/cond.bf16", dtype=np.uint16)).view(torch.bfloat16).reshape(1231, 5120)
save("bias_cond.bf16", cond)
from safetensors import safe_open
with safe_open(CKPT, framework="pt", device="cpu") as f:
    w = f.get_tensor("condition_proj.weight")
    b = f.get_tensor("condition_proj.bias")
save("bias_w.bf16", w)
save("bias_b.bf16", b)
g = torch.from_numpy(np.fromfile(G + "cond_proj_out.bf16", dtype=np.uint16)).view(torch.bfloat16)
save("bias_gold.bf16", g)
print("w", tuple(w.shape), w.dtype, "b", tuple(b.shape), b.dtype)
