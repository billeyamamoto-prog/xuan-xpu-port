#!/usr/bin/env python3
"""Phase-13d: why is the L49 attention branch 5.7e-2 off gold attn_out_blk49?
Take our L49 qkv_rope dump: compute the attention with torch SDPA (bf16 and
f32) + the bf16 out_proj (dequantised weight) and compare against our f16
sidecar delta1 and gold's attn_out_blk49.

Also check the sensitivity: does the attention output depend chaotically on
small q/k changes at L49 (huge logits)?"""
import sys

import numpy as np
import torch

D = "/tmp/xuan-xpu-p13d/work/fpstage49/"
G = "/tmp/xuan-xpu-p13d/work/gold_all/"
CKPT = ("/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/diffusion_models/"
        "minimax_h3_ref2va_pruned_int8_convrot.safetensors")
S, H = 11221, 5376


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
    qkv = rb(D + "xp13b_s49_qkv_rope.bf16", (S, 21504))
    q, k, v = qkv.split(7168, dim=-1)
    qq = q.view(S, 56, 128).transpose(0, 1).unsqueeze(0).to(dev)
    kk = k.view(S, 56, 128).transpose(0, 1).unsqueeze(0).to(dev)
    vv = v.view(S, 56, 128).transpose(0, 1).unsqueeze(0).to(dev)
    with safe_open(CKPT, framework="pt", device="cpu") as f:
        wo = f.get_tensor("blocks.49.attn.out_proj.weight")
        wos = f.get_tensor("blocks.49.attn.out_proj.weight_scale").float().reshape(-1)
    h = _build_hadamard(256, "cpu", torch.float32)
    w_un = ((wo.float() * wos[:, None]).reshape(H, -1, 256) @ h.T).reshape(H, 7168).to(torch.bfloat16).to(dev)
    gold = rb(G + "attn_out_blk49.bf16", (S, H)).float()
    ours_d1 = rb(D + "xp13b_s49_delta1.bf16", (S, H)).float()
    with torch.no_grad():
        print("our delta1 vs gold attn_out_blk49: %.4e" % rel(ours_d1, gold))
        for nm, fn in [("SDPA bf16", lambda: torch.nn.functional.scaled_dot_product_attention(qq, kk, vv)),
                       ("SDPA f32 ", lambda: torch.nn.functional.scaled_dot_product_attention(qq.float(), kk.float(), vv.float()).to(torch.bfloat16))]:
            o = fn().squeeze(0).transpose(0, 1).reshape(S, 7168).to(torch.bfloat16)
            out = torch.nn.functional.linear(o, w_un).cpu().float()
            print("%s -> out_proj vs gold attn_out: %.4e  vs our delta1: %.4e" % (nm, rel(out, gold), rel(out, ours_d1)))
        # mass of attention: check the max softmax entropy / max logit magnitude
        sc = (qq[0, 0, :5].float() @ kk[0, 0].float().transpose(0, 1)) / (128 ** 0.5)
        print("sample logits head0 rows0-4: max %.2f min %.2f" % (float(sc.max()), float(sc.min())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
