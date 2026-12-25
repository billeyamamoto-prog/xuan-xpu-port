#!/usr/bin/env python3
"""Phase-13c: where does the XPU text refiner differ from the gold (which is
bit-exact reproducible by the vendor torch modules)?  Compare our oneDNN bf16
GEMM (the p6 condition_proj path) with torch's bf16 F.linear on the XPU for the
same input, then the rmsnorm/qk/attention/swiglu op by op.

We call the vendor modules on the gold cond (bit-exact to gold: verified) and
compare intermediate tensors with a manual torch bf16 chain replicating the
vendor ops (to identify which op is order-sensitive).
"""
import json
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
    Ltext = int(json.load(open(TE + "/cond_meta.json"))["L"])
    cond = rb(TE + "/cond.bf16", (Ltext, 5120)).float()
    mp = comfy.sd.load_diffusion_model(CKPT, model_options={"dtype": torch.bfloat16})
    dm = mp.model.diffusion_model
    g = {k: rb(G + k + ".bf16", sh) for k, sh in [
        ("cond_proj_out", (Ltext, 5376)), ("refiner_qkv0", (Ltext, 21504)),
        ("refiner_attn0", (Ltext, 5376)), ("refiner_blk0_out", (Ltext, 5376)),
        ("refiner_blk1_out", (Ltext, 5376)), ("text_emb", (Ltext, 5376))]}
    b0 = dm.token_refiner.blocks[0]
    with torch.no_grad():
        # vendor ops on xpu vs gold
        xb = cond.to(dev).to(torch.bfloat16)
        cpo = dm.condition_proj(xb).float().cpu()
        print("vendor condition_proj (xpu torch bf16 linear) vs gold cond_proj_out: %.4e" % rel(cpo, g["cond_proj_out"]))
        x = cpo.to(dev).to(torch.bfloat16)  # cond_proj is bit-exact to gold
        h = b0.norm1(x)
        print("vendor norm1(gold cond_proj_out) rms", float(h.float().pow(2).mean().sqrt()))
        qkv = b0.attn.qkv_proj(h).float().cpu()
        print("vendor qkv_proj(norm1(gold cp_out)) vs gold refiner_qkv0: %.4e" % rel(qkv, g["refiner_qkv0"]))
        # torch chain using F.linear vs module: same?
        w = b0.attn.qkv_proj.weight
        print("qkv_proj weight type", type(w).__name__, w.dtype, w.device)
        y = torch.nn.functional.linear(h, w.to(dev))
        print("F.linear(h, weight) vs module:", float((y.float().cpu() - qkv).abs().max()))
        # is the vendor qkv_proj a QuantizedTensor (full precision dequant) or plain bf16 parameter?
        print("qkv_proj module:", type(b0.attn.qkv_proj).__name__, "weight class:", type(b0.attn.qkv_proj.weight).__name__)
        # compare re-running qkv with the same call twice: deterministic?
        qkv2 = b0.attn.qkv_proj(h).float().cpu()
        print("repeat equal:", bool(torch.equal(qkv2, qkv)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
