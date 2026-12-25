#!/usr/bin/env python3
"""Confirm ConvRot format convention: weight rotated along K by H^T (x @ H). Compare with omni_xpu_kernel reference."""
import torch, omni_xpu_kernel as ok
from omni_xpu_kernel.int8 import _reference as ref
torch.manual_seed(0)
w = torch.randn(256, 1024, dtype=torch.float32)
h = ref._build_hadamard(256)
wr = ref._rotate_weight(w, h, 256)
wq, ws = ok.int8.quantize_int8_convrot_weight(w.to('xpu'), group_size=256, stochastic_rounding=0)
# dequant omni output -> should approximate wr
wq_deq = wq.float() * ws[:, None].float()
print("rel err omni dequant vs W@H^T (per row scale):", ((wq_deq.cpu() - wr).norm()/wr.norm()).item())
# xuan convention: activation rotated as x @ H (since xr = F(x), wr = F(w) for symmetric FWHT it is its own)
x = torch.randn(32, 1024)
xr = ref._rotate_activation(x, h, 256)
# check x@w^T == xr @ wr^T
print("rotation invariance:", ((x @ w.t() - xr @ wr.t()).norm() / (x @ w.t()).norm()).item())
