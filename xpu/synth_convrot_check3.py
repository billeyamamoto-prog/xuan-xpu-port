#!/usr/bin/env python3
"""Check omni convrot conventions: dequant(q, ws) should return original W (dequantize does q*scale then rotate)."""
import torch, omni_xpu_kernel as ok
torch.manual_seed(0)
w = torch.randn(256, 1024, dtype=torch.float32)
wq, ws = ok.int8.quantize_int8_convrot_weight(w.to('xpu'), group_size=256, stochastic_rounding=0)
wback = ok.int8.dequantize_int8_convrot_weight(wq, ws, group_size=256)
print("rel err dequant(quant(w)) vs w:", ((wback.cpu() - w).norm()/w.norm()).item())
r = ok.int8.rotate_convrot(w.to('xpu'), 256)
print("rel err rotate(w) vs w:", ((r.cpu()-w).norm()/w.norm()).item(), " abs:", ((r.cpu()-w).abs().max()).item())
print("rotate twice rel err:", ((ok.int8.rotate_convrot(r,256).cpu()-w).norm()/w.norm()).item())
