#!/usr/bin/env python3
"""Phase-13c: can the gold text refiner (condition_proj + token_refiner) be
reproduced bit-exact by torch bf16 ops on the XPU?  Compare against the gold
dumps: cond_proj_out, refiner_qkv0, refiner_attn0, refiner_blk0_out,
refiner_blk1_out, text_emb.

Try the vendor's own modules: load the model through comfy.sd (vendor, read
only), call dm.condition_proj / dm.token_refiner on the same TE cond, and
compare against the dumps.  Also compare with a manual torch chain.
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
    with torch.no_grad():
        # the vendor's preprocess: text_states [1,L,5120] bf16 -> condition_proj -> token_refiner
        cpo = dm.condition_proj(cond.to(dev).to(torch.bfloat16))
        print("vendor condition_proj vs gold cond_proj_out:", rel(cpo.cpu(), g["cond_proj_out"]))
        te = dm.token_refiner(cpo)
        print("vendor token_refiner(vendor cond_proj_out) vs gold text_emb:", rel(te.cpu(), g["text_emb"]))
        # by the vendor's own path: preprocess_text_embeds(cond.unsqueeze(0))
        te2 = dm.preprocess_text_embeds(cond.to(dev).to(torch.bfloat16).unsqueeze(0))
        print("vendor preprocess_text_embeds vs gold text_emb:", rel(te2.cpu().reshape(Ltext, 5376), g["text_emb"]))
        # run the refiner on the gold cond_proj_out
        te3 = dm.token_refiner(g["cond_proj_out"].to(dev).to(torch.bfloat16))
        print("vendor token_refiner(gold cond_proj_out) vs gold text_emb:", rel(te3.cpu(), g["text_emb"]))
        # each block separately on gold's input
        b0 = dm.token_refiner.blocks[0]
        x = g["cond_proj_out"].to(dev).to(torch.bfloat16)
        x1 = b0(x)
        print("vendor refiner block0(gold cond_proj_out) vs gold refiner_blk0_out:", rel(x1.cpu(), g["refiner_blk0_out"]))
        # attention sub-op on gold input
        h = b0.norm1(x)
        att = b0.attn(h)
        print("vendor refiner attn(norm1(gold cond_proj_out)) vs gold refiner_attn0:", rel(att.cpu(), g["refiner_attn0"]))
        qkv = b0.attn.qkv_proj(h)
        print("vendor refiner qkv_proj(norm1(gold cond_proj_out)) vs gold refiner_qkv0:", rel(qkv.cpu(), g["refiner_qkv0"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
