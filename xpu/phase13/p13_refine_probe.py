#!/usr/bin/env python3
"""Phase-13 analysis: text-refiner parity probe (local CPU, gold intermediates
dumped by p13_gold_dump.py).

Compares our CPU re-implementation of the bf16 refiner (emulating the XPU
path: bf16 round after every op, fp32 accumulate in matmul, torch bf16
torch.matmul for the linear layers) against the gold's intermediate tensors:
cond_proj_out, refiner_qkv0, refiner_attn0, text_emb.

Also reports dtype / rounding statistics of the gold intermediates.

Usage: p13_refine_probe.py GOLDDIR
SPDX-License-Identifier: Apache-2.0
"""
import sys
import numpy as np
import torch

G = sys.argv[1] if len(sys.argv) > 1 else "/tmp/xuan-p13/gold"


def rd(name, shape, dtype="bf16"):
    p = f"{G}/{name}." + ("bf16" if dtype == "bf16" else "f32")
    if dtype == "bf16":
        a = np.fromfile(p, dtype=np.uint16).view(np.uint16)
        t = torch.from_numpy(a).view(torch.bfloat16).reshape(shape)
    else:
        t = torch.from_numpy(np.fromfile(p, dtype=np.float32)).reshape(shape)
    return t.float()


def rel(a, b):
    a = a.float().double()
    b = b.float().double()
    return float((a - b).norm() / (b.norm() + 1e-30))


def bf(t):
    return t.to(torch.bfloat16)


H = 5376
L = 1231
# ---- gold intermediates
cpi = rd("cond_proj_in", (L, 5120))
cpo = rd("cond_proj_out", (L, H))
rq0 = rd("refiner_qkv0", (L, 21504))
ra0 = rd("refiner_attn0", (L, H))
ri = rd("refiner_in", (L, H))
te = rd("text_emb", (L, H))

# weights (f32 exact from the checkpoint)
def w(name, shape):
    return torch.from_numpy(np.fromfile(f"{G}/{name}.f32", dtype=np.float32)).reshape(shape)

cond_proj_w = w("condition_proj.weight", (H, 5120))
cond_proj_b = w("condition_proj.bias", (H,))
RH = 5376
r0_qkv = w("token_refiner.blocks.0.attn.qkv_proj.weight", (21504, RH))
r0_o = w("token_refiner.blocks.0.attn.out_proj.weight", (RH, 7168))
r0_fc1 = w("token_refiner.blocks.0.mlp.fc1.weight", (2 * 14336, RH))
r0_fc2 = w("token_refiner.blocks.0.mlp.fc2.weight", (RH, 14336))
r0_n1 = w("token_refiner.blocks.0.norm1.weight", (RH,))
r0_n2 = w("token_refiner.blocks.0.norm2.weight", (RH,))
r0_qn = w("token_refiner.blocks.0.attn.q_norm.weight", (128,))
r0_kn = w("token_refiner.blocks.0.attn.k_norm.weight", (128,))
final_norm = w("token_refiner.final_norm.weight", (RH,))

print("=== gold dtype/rounding statistics ===")
for nm, t in [("cond_proj_in", cpi), ("cond_proj_out", cpo), ("refiner_qkv0", rq0), ("refiner_attn0", ra0),
              ("text_emb", te), ("packed_h", rd("packed_h", (11221, H)))]:
    # are the gold values exactly representable as bf16? (i.e. was the stored tensor bf16?)
    r = (t - t.to(torch.bfloat16).float()).abs().max().item()
    print(f"  {nm}: shape {tuple(t.shape)} rms {t.pow(2).mean().sqrt():.4f} absmax {t.abs().max():.3f} "
          f"bf16_exact={r == 0.0} (max resid {r:.3g})")

# ---- our CPU emulation of the refiner
def rmsnorm_bf(x, wgt, eps=1e-5):
    # emulate XPU kernel: f32 accumulation, bf16 rounding of the output
    v = x.float()
    sq = (v * v).sum(-1, keepdim=True)
    rstd = 1.0 / torch.sqrt(sq / x.shape[-1] + eps)
    return bf((v * rstd) * wgt.float())

print("=== cond_proj ===")
for mode in ("f32gemm", "bf16gemm"):
    if mode == "f32gemm":
        y = cpi @ cond_proj_w.T + cond_proj_b
    else:
        y = torch.matmul(cpi.to(torch.bfloat16), cond_proj_w.to(torch.bfloat16).T).float() + cond_proj_b
    print(f"  {mode}: vs gold cond_proj_out relL2 {rel(y, cpo):.4e}   (no-round)")
    yb = bf(y)
    print(f"  {mode}: bf16-rounded -> relL2 {rel(yb, cpo):.4e}  neq {(yb != cpo).float().mean():.3f}")
    if mode == "bf16gemm":
        cpo_ours = yb
print("ours cond_proj_out vs gold:", rel(cpo_ours, cpo), " gold rms", cpo.pow(2).mean().sqrt().item(),
      " ours rms", cpo_ours.pow(2).mean().sqrt().item())

print("=== refiner inputs in agreement ===")
print("  gold cond_proj_out vs gold refiner_in:", rel(cpo, ri), "(should be 0)")
print("  our cpo vs gold refiner_in:", rel(cpo_ours, ri))

# refiner block 0
def refiner_attn(x, wqkv, wo, qn, kn, nh=56, hd=128):
    n = x.shape[0]
    h = rmsnorm_bf(x, r0_n1)
    qkv = bf(torch.matmul(h.to(torch.bfloat16), bf(wqkv).T).float())
    q, k, v = qkv.split(7168, dim=-1)
    q = q.view(n, nh, 128)
    k = k.view(n, nh, 128)
    v = v.view(n, nh, 128)
    # qk rmsnorm (per head, f32 accum, bf16 out)
    def qknorm(t, wgt):
        sq = t.float().pow(2).sum(-1, keepdim=True)
        r = 1.0 / torch.sqrt(sq / 128 + 1e-5)
        return bf(t.float() * r * wgt.float())
    q = qknorm(q, qn)
    k = qknorm(k, kn)
    qq = q.transpose(0, 1).float()  # [nh, n, 128]
    kk = k.transpose(0, 1).float()
    vv = v.transpose(0, 1).float()
    att = torch.softmax(torch.matmul(qq, kk.transpose(-1, -2)) / (128 ** 0.5), dim=-1)
    out = torch.matmul(att, vv).transpose(0, 1).reshape(n, 7168)
    return bf(torch.matmul(bf(out), bf(wo).T).float()), qkv, out

def swiglu(t):
    g, u = t.chunk(2, dim=-1)
    s = g.float() * torch.sigmoid(g.float())
    return bf(s * u.float())

x0 = cpo_ours
# attention branch
a0, qkv0, attout = refiner_attn(x0, r0_qkv, r0_o, r0_qn, r0_kn)
print("=== refiner block 0 ===")
print("  our qkv (bf16) vs gold refiner_qkv0:", rel(qkv0, rq0), " neq", (qkv0 != rq0).float().mean().item())
print("  our attn out(raw) rms", attout.pow(2).mean().sqrt().item(), tuple(attout.shape), " gold ra0 rms", ra0.pow(2).mean().sqrt().item(), tuple(ra0.shape))
print("  our out_proj(attnout) vs gold refiner_attn0:", rel(a0, ra0), " neq", (a0 != ra0).float().mean().item())
x1 = bf(x0.float() + a0)
print("  x after block0 (ours) vs gold refiner_blk0_out:", rel(x1, rd("refiner_blk0_out", (L, H))), " neq", (x1 != rd("refiner_blk0_out", (L, H))).float().mean().item())
# mlp branch
hm = rmsnorm_bf(x1, r0_n2)
fc1 = bf(torch.matmul(hm.to(torch.bfloat16), bf(r0_fc1).T).float())
sw = swiglu(fc1)
fc2 = bf(torch.matmul(sw.to(torch.bfloat16), bf(r0_fc2).T).float())
x2 = bf(x1.float() + fc2)
print("  after block0 mlp (ours) vs gold refiner_blk0_out:", rel(x2, rd("refiner_blk0_out", (L, H))))

# ---- full refiner from the gold cond_proj_out (isolated: how far off is our
#      emulated refiner when it gets the gold input)
def rmsnorm_bf2(x, wgt, eps=1e-5):
    v = x.float()
    sq = (v * v).sum(-1, keepdim=True)
    rstd = 1.0 / torch.sqrt(sq / x.shape[-1] + eps)
    return bf((v * rstd) * wgt.float())

def block(x, p):
    global RH
    n = x.shape[0]
    h = rmsnorm_bf2(x, p["n1"])
    qkv = bf(torch.matmul(h.to(torch.bfloat16), bf(p["qkv"]).T).float())
    q, k, v = qkv.split(7168, dim=-1)
    q = q.view(n, 56, 128); k = k.view(n, 56, 128); v = v.view(n, 56, 128)
    def qkn(t, w):
        sq = t.float().pow(2).sum(-1, keepdim=True)
        r = 1.0 / torch.sqrt(sq / 128 + 1e-5)
        return bf(t.float() * r * w.float())
    q = qkn(q, p["qn"]); k = qkn(k, p["kn"])
    qq = q.transpose(0, 1).float(); kk = k.transpose(0, 1).float(); vv = v.transpose(0, 1).float()
    att = torch.softmax(torch.matmul(qq, kk.transpose(-1, -2)) / (128 ** 0.5), dim=-1)
    o = torch.matmul(att, vv).transpose(0, 1).reshape(n, 7168)
    a = bf(torch.matmul(bf(o), bf(p["o"]).T).float())
    x = bf(x.float() + a)
    h = rmsnorm_bf2(x, p["n2"])
    f1 = bf(torch.matmul(h.to(torch.bfloat16), bf(p["fc1"]).T).float())
    g, u = f1.chunk(2, dim=-1)
    sw = bf((g.float() * torch.sigmoid(g.float())) * u.float())
    f2 = bf(torch.matmul(sw.to(torch.bfloat16), bf(p["fc2"]).T).float())
    x = bf(x.float() + f2)
    return x

b0 = {"n1": r0_n1, "n2": r0_n2, "qn": r0_qn, "kn": r0_kn, "qkv": r0_qkv, "o": r0_o, "fc1": r0_fc1, "fc2": r0_fc2}
r1_n1 = w("token_refiner.blocks.1.norm1.weight", (H,))
r1_n2 = w("token_refiner.blocks.1.norm2.weight", (H,))
r1_qn = w("token_refiner.blocks.1.attn.q_norm.weight", (128,))
r1_kn = w("token_refiner.blocks.1.attn.k_norm.weight", (128,))
r1_qkv = w("token_refiner.blocks.1.attn.qkv_proj.weight", (21504, H))
r1_o = w("token_refiner.blocks.1.attn.out_proj.weight", (H, 7168))
r1_fc1 = w("token_refiner.blocks.1.mlp.fc1.weight", (2 * 14336, H))
r1_fc2 = w("token_refiner.blocks.1.mlp.fc2.weight", (H, 14336))
b1 = {"n1": r1_n1, "n2": r1_n2, "qn": r1_qn, "kn": r1_kn, "qkv": r1_qkv, "o": r1_o, "fc1": r1_fc1, "fc2": r1_fc2}

# (a) from gold cond_proj_out (exact input)
y = block(cpo, b0)
print("  [gold input] after block0:", rel(y, rd("refiner_blk0_out", (L, H))))
y2 = block(y, b1)
print("  [gold input] after block1:", rel(y2, rd("refiner_blk1_out", (L, H))))
# final norm
sq = (y2.float() ** 2).sum(-1, keepdim=True)
fn = bf(y2.float() * (1.0 / torch.sqrt(sq / H + 1e-5)) * final_norm.float())
print("  [gold input] text_emb (final_norm):", rel(fn, te), " neq", (fn != te).float().mean().item())
# (b) our cpo (bf16 gemm) as input
y = block(cpo_ours, b0)
print("  [our input] after block0:", rel(y, rd("refiner_blk0_out", (L, H))))
y2 = block(y, b1)
print("  [our input] after block1:", rel(y2, rd("refiner_blk1_out", (L, H))))
sq = (y2.float() ** 2).sum(-1, keepdim=True)
fn2 = bf(y2.float() * (1.0 / torch.sqrt(sq / H + 1e-5)) * final_norm.float())
print("  [our input] text_emb:", rel(fn2, te), " neq", (fn2 != te).float().mean().item())
# what if gold cond_proj_out rounded exactly? f32 gemm value -> bf16 == gold (9e-6) ; bf16 gemm gives 7.6e-4
print("  rms gold text_emb", te.pow(2).mean().sqrt().item(), " absmax", te.abs().max().item())
print("  text_emb ours rms", fn2.pow(2).mean().sqrt().item(), " absmax", fn2.abs().max().item())
