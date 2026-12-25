#!/usr/bin/env python3
"""Sanity check: simulate xuan-style ConvRot INT8 (weight rotated along K in groups of 256, int8 with per-row scale)
and compare rotated integer dot vs float dequantized dot. This is the math the XPU kernel implements."""
import torch
torch.manual_seed(0)
M, N, K = 64, 128, 1024
x = torch.randn(M, K, dtype=torch.float32)
w = torch.randn(N, K, dtype=torch.float32)

def hadamard_rot(a, group):
    # fast Walsh-Hadamard (radix-4 stage like xuan's hadamard4/hadamard256), normalized by 1/sqrt(group)
    out = a.clone()
    stride = 1
    while stride < group:
        out = out.reshape(-1, group//(4*stride), 4, stride) if False else out
        stride *= 4
    return out

def fwht4(x, G):
    # x shape [..., G]; apply radix-4 Hadamard stage-wise: identical to repeated 2x2 Hadamard (H/G = hadamard matrix)
    y = x.reshape(-1, G // 4, 4).clone()
    # one 4-point hadamard stage on last dim
    a, b, c, d = y[..., 0], y[..., 1], y[..., 2], y[..., 3]
    y = torch.stack([a + b + c - d, a + b - c + d, a - b + c + d, -a + b + c + d], dim=-1)
    return y.reshape(x.shape)

def hadamard_matrix(G):
    H = torch.ones(1, 1)
    while H.shape[0] < G:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    return H / (G ** 0.5)

H = hadamard_matrix(256)
def rotate(t, G):  # t [rows, K]
    r = t.reshape(-1, G) @ H.t()
    return r.reshape(t.shape)
xr = rotate(x, 256); wr = rotate(w, 256)
# int8 quant per row: scale = max/127
sx = xr.abs().amax(dim=1, keepdim=True) / 127; sw = wr.abs().amax(dim=1, keepdim=True) / 127
xq = torch.round(xr / sx).clamp(-127, 127).to(torch.int8)
wq = torch.round(wr / sw).clamp(-127, 127).to(torch.int8)
acc = xq.to(torch.int32) @ wq.to(torch.int32).t()
out = acc.float() * sx * sw.t()
ref = x @ w.t()
print("rotated-int8 convrot relL2 vs fp32:", ((out - ref).norm() / ref.norm()).item())
print("max |acc|:", acc.abs().max().item(), " (int32 safe:", acc.abs().max().item() < 2**31)
