#!/usr/bin/env python3
"""Reference: omni_xpu_kernel int8_linear with convrot=True (uses oneDNN DPAS with on-the-fly rotation on XPU).
Quality check vs dequantized CPU reference for a small matrix."""
import torch, omni_xpu_kernel as ok, time, statistics
torch.manual_seed(0)
M, N, K = 1024, 5376, 7168
x = torch.randn(M, K, dtype=torch.bfloat16, device='xpu') * 0.5
w_f = torch.randn(N, K, dtype=torch.float32) * 0.05
# quantize convrot weight on XPU
wq, ws = ok.int8.quantize_int8_convrot_weight(w_f.to('xpu'), group_size=256, stochastic_rounding=0)
print("wq", wq.dtype, tuple(wq.shape), ws.dtype, ws.shape)
def run():
    return ok.int8.int8_linear(x, wq, ws, None, torch.bfloat16, convrot=True, convrot_groupsize=256)
try:
    y = run(); torch.xpu.synchronize()
    print("out", y.dtype, tuple(y.shape), float(y.abs().max()), float(y.float().abs().mean()))
    for _ in range(5): run()
    torch.xpu.synchronize()
    ts=[]
    for _ in range(15):
        s=torch.xpu.Event(enable_timing=True); e=torch.xpu.Event(enable_timing=True); s.record(); run(); e.record(); torch.xpu.synchronize(); ts.append(s.elapsed_time(e))
    med=statistics.median(ts)
    print(f"omni int8_linear convrot=True M={M} N={N} K={K}: {med:.3f} ms {2*M*N*K/(med*1e9):.1f} TOPS")
    # reference: dequant weight and rotate back? dequantize_int8_convrot_weight gives inverse-rotated f32
    wdf = ok.int8.dequantize_int8_convrot_weight(wq, ws, group_size=256)
    print("deq", wdf.dtype, tuple(wdf.shape))
    ref = (x.float() @ wdf.float().t())
    diff = (y.float() - ref)
    rel = (diff.norm()/ref.norm()).item()
    print("relL2 vs fp32 dequant ref:", rel)
except Exception as ex:
    import traceback; traceback.print_exc()
