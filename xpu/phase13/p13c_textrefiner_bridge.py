#!/usr/bin/env python3
"""Phase-13c: TORCH REFERENCE/BRIDGE for the text refiner (condition_proj +
2 x token_refiner blocks + final norm) — a torch-only chain using the same
operations the vendor ComfyUI model uses (F.linear, F.rms_norm, torch SDPA,
silu(gate)*up).  Verified bit-exact to the vendor path / gold dumps
(text_emb relL2 0.0, eq 1.0).

This is a bridge/reference implementation (torch ops on XPU), NOT a standalone
SYCL kernel: it exists because our oneDNN/SYCL refiner differs from gold by
~0.6-0.9% (bf16 per-op rounding of attention/SwiGLU/RMSNorm and the f16
sidecar attention), and the gold text refiner is exactly reproducible in torch.

API: refine_text(cond_bf16 [L,5120]) -> text_emb bf16 [L,5376] (torch on xpu)
     weights are loaded from the checkpoint once (lazy).

Also usable as a CLI: --te-dir ... --gold-dir ... to verify against gold.

SPDX-License-Identifier: Apache-2.0
"""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

CKPT = ("/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/diffusion_models/"
        "minimax_h3_ref2va_pruned_int8_convrot.safetensors")
HID = 5376
HEADS, HD = 56, 128
FFN = 14336

_WEIGHTS = None


def load_weights(dev=None):
    global _WEIGHTS
    if _WEIGHTS is not None:
        return _WEIGHTS
    from safetensors import safe_open
    if dev is None:
        dev = _default_dev()
    W = {}
    with safe_open(CKPT, framework="pt", device="cpu") as f:
        for n in f.keys():
            if "token_refiner" in n or n.startswith("condition_proj."):
                W[n] = f.get_tensor(n)
    _WEIGHTS = (W, dev)
    return _WEIGHTS


def _default_dev():
    try:
        sys.path.insert(0, "/home/imbelliz/h3-intel/vendor/ComfyUI")
        import comfy.model_management as mm
        return mm.get_torch_device()
    except Exception:
        return torch.device("xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() else "cpu")


def refine_text(cond, dev=None):
    """cond: bf16 [L, 5120] -> text_emb bf16 [L, 5376] (bit-exact to the vendor
    path for the ref2va checkpoint)."""
    W, d = load_weights(dev)
    x = cond.to(device=d, dtype=torch.bfloat16)
    n = x.shape[0]
    with torch.no_grad():
        x = F.linear(x, W["condition_proj.weight"].to(d), W["condition_proj.bias"].to(d))
        for bi in range(2):
            p = f"token_refiner.blocks.{bi}."
            n1 = F.rms_norm(x, (HID,), W[p + "norm1.weight"].to(d), 1e-5)
            qkv = F.linear(n1, W[p + "attn.qkv_proj.weight"].to(d))
            q, k, v = qkv.split(HEADS * HD, dim=-1)
            q = F.rms_norm(q.reshape(n, HEADS, HD), (HD,), W[p + "attn.q_norm.weight"].to(d), 1e-5)
            k = F.rms_norm(k.reshape(n, HEADS, HD), (HD,), W[p + "attn.k_norm.weight"].to(d), 1e-5)
            v = v.reshape(n, HEADS, HD)
            o = F.scaled_dot_product_attention(q.transpose(0, 1).unsqueeze(0),
                                               k.transpose(0, 1).unsqueeze(0),
                                               v.transpose(0, 1).unsqueeze(0))
            o = o.squeeze(0).transpose(0, 1).reshape(n, -1)
            x = x + F.linear(o, W[p + "attn.out_proj.weight"].to(d))
            n2 = F.rms_norm(x, (HID,), W[p + "norm2.weight"].to(d), 1e-5)
            fc1 = F.linear(n2, W[p + "mlp.fc1.weight"].to(d))
            gate, up = fc1.chunk(2, dim=-1)
            sw = F.silu(gate) * up
            x = x + F.linear(sw, W[p + "mlp.fc2.weight"].to(d))
        x = F.rms_norm(x, (HID,), W["token_refiner.final_norm.weight"].to(d), 1e-5)
    return x.to("cpu")


def main():
    te = sys.argv[1] if len(sys.argv) > 1 else "/tmp/xuan-xpu-p13c/work/samples/p9_ref2va/te_refs"
    G = sys.argv[2] if len(sys.argv) > 2 else "/tmp/xuan-xpu-p13c/work/gold_all/"
    cond = torch.from_numpy(np.fromfile(os.path.join(te, "cond.bf16"), dtype=np.uint16)).view(torch.bfloat16)
    L = int(cond.numel()) // 5120
    cond = cond.reshape(L, 5120)
    out = refine_text(cond)
    g = torch.from_numpy(np.fromfile(os.path.join(G, "text_emb.bf16"), dtype=np.uint16)).view(torch.bfloat16).reshape(L, HID)
    rel = float((out.float() - g.float()).double().norm() / g.float().double().norm())
    print("torch bridge text_emb vs gold: relL2 %.4e  eq_frac %.6f" % (rel, float((out == g).float().mean())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
