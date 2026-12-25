#!/usr/bin/env python3
"""Phase-13c: a manual torch chain replicating the vendor text refiner
(condition_proj + 2 token_refiner blocks) with torch ops only (F.linear,
F.rms_norm, torch SDPA, swiglu) — can it reproduce gold's text_emb bit-exactly?

If yes, this is a "torch reference/bridge" implementation of the text refiner
that would make our packed x text rows bit-exact to gold.
Compare with gold text_emb / refiner_blk0_out / refiner_qkv0.
"""
import json
import sys

import numpy as np
import torch
import torch.nn.functional as F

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
    import comfy.model_management as mm
    dev = mm.get_torch_device()
    L = 1231
    cond = rb(TE + "/cond.bf16", (L, 5120)).to(dev)
    from safetensors import safe_open
    W = {}
    with safe_open(CKPT, framework="pt", device="cpu") as f:
        for n in f.keys():
            if "token_refiner" in n or "condition_proj" in n:
                W[n] = f.get_tensor(n).to(dev)
    g = {k: rb(G + k + ".bf16", sh) for k, sh in [
        ("cond_proj_out", (L, 5376)), ("refiner_qkv0", (L, 21504)), ("refiner_attn0", (L, 5376)),
        ("refiner_blk0_out", (L, 5376)), ("refiner_blk1_out", (L, 5376)), ("text_emb", (L, 5376))]}
    with torch.no_grad():
        x = F.linear(cond, W["condition_proj.weight"], W["condition_proj.bias"])
        print("cond_proj rel vs gold:", rel(x.cpu(), g["cond_proj_out"]), "eq", float((x.cpu() == g["cond_proj_out"]).float().mean()))
        for bi in range(2):
            p = f"token_refiner.blocks.{bi}."
            n1 = F.rms_norm(x, (5376,), W[p + "norm1.weight"], 1e-5)
            qkv = F.linear(n1, W[p + "attn.qkv_proj.weight"])
            q, k, v = qkv.split(7168, dim=-1)
            q = q.view(L, 56, 128); k = k.view(L, 56, 128); v = v.view(L, 56, 128)
            q = F.rms_norm(q, (128,), W[p + "attn.q_norm.weight"], 1e-5)
            k = F.rms_norm(k, (128,), W[p + "attn.k_norm.weight"], 1e-5)
            # torch SDPA bf16 (as the vendor does via attention_pytorch)
            qq = q.transpose(0, 1).unsqueeze(0); kk = k.transpose(0, 1).unsqueeze(0); vv = v.transpose(0, 1).unsqueeze(0)
            o = F.scaled_dot_product_attention(qq, kk, vv).squeeze(0).transpose(0, 1).reshape(L, 7168)
            ao = F.linear(o, W[p + "attn.out_proj.weight"])
            x = x + ao
            if bi == 0:
                print("block0 qkv rel vs gold:", rel(qkv.cpu(), g["refiner_qkv0"]))
                print("block0 attn out rel vs gold refiner_attn0:", rel(ao.cpu(), g["refiner_attn0"]))
                print("block0 out rel vs gold refiner_blk0_out:", rel(x.cpu(), g["refiner_blk0_out"]), "eq", float((x.cpu() == g["refiner_blk0_out"]).float().mean()))
            n2 = F.rms_norm(x, (5376,), W[p + "norm2.weight"], 1e-5)
            fc1 = F.linear(n2, W[p + "mlp.fc1.weight"])
            gate, up = fc1.chunk(2, dim=-1)
            sw = (F.silu(gate) * up)   # bf16
            fc2 = F.linear(sw, W[p + "mlp.fc2.weight"])
            x = x + fc2
            if bi == 0:
                print("block0 fc1/swiglu done; block0 out rel:", rel(x.cpu(), g["refiner_blk0_out"]))
        x = F.rms_norm(x, (5376,), W["token_refiner.final_norm.weight"], 1e-5)
        print("text_emb rel vs gold:", rel(x.cpu(), g["text_emb"]), "eq", float((x.cpu() == g["text_emb"]).float().mean()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
