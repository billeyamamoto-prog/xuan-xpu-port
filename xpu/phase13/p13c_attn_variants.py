#!/usr/bin/env python3
"""Phase-13c: attention operator comparison for the DiT block (layer 0):
take our fp block's qkv_rope dump (1.03e-4 from gold) and compute the attention
with several operators on the XPU, then the out_proj (bf16 GEMM with the
dequantised weight) and compare with gold oproj_out_blk0 / attn_module_out:

  * torch SDPA bf16     (vendor's attention_pytorch: what gold uses)
  * torch SDPA f32      (upcast)
  * our f16 sidecar     (sdp_fp16 via the p7 bridge; done in C++ - here we only
                         know its dumped result xp13b_s0_attn.bf16, compared via
                         out_proj in the stage cmp)
"""
import sys

import numpy as np
import torch

D = "/tmp/xuan-xpu-p13c/work/fpstage/"
G = "/tmp/xuan-xpu-p13c/work/gold_all/"
CKPT = ("/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/diffusion_models/"
        "minimax_h3_ref2va_pruned_int8_convrot.safetensors")
S, H = 11221, 5376
sys.path.insert(0, "/home/imbelliz/h3-intel/vendor/ComfyUI")


def rb(p, sh=None):
    a = torch.from_numpy(np.fromfile(p, dtype=np.uint16)).view(torch.bfloat16)
    return a.reshape(sh) if sh else a


def rel(a, b):
    a = a.float().double(); b = b.float().double()
    return float((a - b).norm() / (b.norm() + 1e-30))


def main():
    import comfy.model_management as mm
    dev = mm.get_torch_device()
    qkv = rb(D + "xp13b_s0_qkv_rope.bf16", (S, 21504))
    q, k, v = qkv.split(7168, dim=-1)
    qq = q.view(S, 56, 128).transpose(0, 1).unsqueeze(0).to(dev)
    kk = k.view(S, 56, 128).transpose(0, 1).unsqueeze(0).to(dev)
    vv = v.view(S, 56, 128).transpose(0, 1).unsqueeze(0).to(dev)
    gold = torch.from_numpy(np.fromfile(G + "oproj_out_blk0.f32", dtype=np.float32)).reshape(S, H)
    from safetensors import safe_open
    sys.path.insert(0, "/home/imbelliz/h3-intel/.venv-xpu/lib/python3.12/site-packages")
    from comfy_kitchen.tensor.int8_utils import _build_hadamard
    with safe_open(CKPT, framework="pt", device="cpu") as f:
        wo = f.get_tensor("blocks.0.attn.out_proj.weight")
        wos = f.get_tensor("blocks.0.attn.out_proj.weight_scale").float().reshape(-1)
    h = _build_hadamard(256, "cpu", torch.float32)
    w_un = ((wo.float() * wos[:, None]).reshape(H, -1, 256) @ h.T).reshape(H, 7168).to(torch.bfloat16)
    w_dev = w_un.to(dev)
    with torch.no_grad():
        for nm, fn in [("torch SDPA bf16", lambda: torch.nn.functional.scaled_dot_product_attention(qq, kk, vv)),
                       ("torch SDPA f32 ", lambda: torch.nn.functional.scaled_dot_product_attention(qq.float(), kk.float(), vv.float()).to(torch.bfloat16))]:
            o = fn()
            o2 = o.squeeze(0).transpose(0, 1).reshape(S, 7168).to(torch.bfloat16)
            out = torch.nn.functional.linear(o2, w_dev)
            print("%s -> out_proj vs gold oproj_out: rel %.4e  eq %.4f" % (
                nm, rel(out.cpu(), gold), float((out.cpu() == gold.to(torch.bfloat16)).float().mean())))
        # our dumped attention output (f16 sidecar) through the same out_proj
        a = rb(D + "xp13b_s0_attn.bf16", (S, 7168)).to(dev)
        out = torch.nn.functional.linear(a, w_dev)
        print("our f16 sidecar attn -> out_proj vs gold oproj_out: rel %.4e  eq %.4f" % (
            rel(out.cpu(), gold), float((out.cpu() == gold.to(torch.bfloat16)).float().mean())))
    return 0


if __name__ == "__main__":
    sys.exit(main())
