#!/usr/bin/env python3
"""Phase-13c: is the XPU bf16 GEMM order-sensitive?  Compare our p6 oneDNN
Bf16Gemm (via p13c_refiner_dump's cond_proj stage output) with the vendor's
torch F.linear bf16 (bit-exact to gold) on the same input.

Plan: get our cond_proj_out (dumped) and the vendor's F.linear(cond) (gold).
Then check a few alternative torch calls on the XPU to see which reproduces
our oneDNN result and which reproduces gold:
  * F.linear(cond_bf16, w)               (vendor path, gold)
  * torch.matmul(cond, w.T)
  * torch.matmul with contiguous w.T
"""
import numpy as np
import torch
import sys

G = "/tmp/xuan-xpu-p13c/work/gold_all/"
TE = "/tmp/xuan-xpu-p13c/work/samples/p9_ref2va/te_refs"
CKPT = ("/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/diffusion_models/"
        "minimax_h3_ref2va_pruned_int8_convrot.safetensors")
sys.path.insert(0, "/home/imbelliz/h3-intel/vendor/ComfyUI")


def rb(p, sh):
    return torch.from_numpy(np.fromfile(p, dtype=np.uint16)).view(torch.bfloat16).reshape(sh)


def rel(a, b):
    a = a.float().cpu().double(); b = b.float().cpu().double()
    return float((a - b).norm() / (b.norm() + 1e-30))


def main():
    import comfy.sd
    import comfy.model_management as mm
    dev = mm.get_torch_device()
    cond = rb(TE + "/cond.bf16", (1231, 5120))
    gold = rb(G + "cond_proj_out.bf16", (1231, 5376))
    our = rb("/tmp/xuan-xpu-p13c/work/refiner_dump/xp_cond_proj_out_ours.bf16", (1231, 5376))
    print("our vs gold:", rel(our, gold), " eq", float((our.cpu() == gold).float().mean()))
    mp = comfy.sd.load_diffusion_model(CKPT, model_options={"dtype": torch.bfloat16})
    dm = mp.model.diffusion_model
    w = dm.condition_proj.weight.detach().to(dev)
    b = dm.condition_proj.bias.detach().to(dev)
    x = cond.to(dev)
    with torch.no_grad():
        for nm, fn in [("F.linear", lambda: torch.nn.functional.linear(x, w, b)),
                       ("matmul(x,w.T)", lambda: torch.matmul(x, w.T) + b),
                       ("matmul(x,w.T.contig)", lambda: torch.matmul(x, w.T.contiguous()) + b),
                       ("x@w.T", lambda: x @ w.T + b),
                       ("F.linear no bias", lambda: torch.nn.functional.linear(x, w))]:
            try:
                o = fn()
                print("%-24s vs gold rel %.4e eq %.4f | vs our rel %.4e eq %.4f" % (
                    nm, rel(o, gold), float((o.cpu() == gold).float().mean()), rel(o, our), float((o.cpu() == our).float().mean())))
            except Exception as e:
                print(nm, "err", str(e)[:120])
        o = torch.nn.functional.linear(x, w)
        ob = o + b
        print("F.linear+(bias as bf16 add) vs F.linear(w,bias):", float((ob != torch.nn.functional.linear(x, w, b)).float().mean()))
        print("F.linear bias path vs gold:", rel(torch.nn.functional.linear(x, w, b), gold))
        print("F.linear no-bias + bias vs gold:", rel(ob, gold), "eq", float((ob.cpu()==gold).float().mean()))
        # is our result equal to F.linear without bias + bias?
        print("our vs F.linear no-bias+bias:", rel(our, ob), " eq", float((our == ob.cpu()).float().mean()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
