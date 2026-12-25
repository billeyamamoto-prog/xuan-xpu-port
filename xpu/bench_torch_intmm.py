#!/usr/bin/env python3
"""Benchmark torch._int_mm / torch._scaled_mm and omni_xpu_kernel int8_linear on B70.
Used as a reference yardstick for the xuan INT8 ConvRot GEMM PoC."""
import sys, statistics
import torch

def bench(fn, iters=15, warmup=4):
    for _ in range(warmup):
        fn()
    torch.xpu.synchronize()
    ts = []
    for _ in range(iters):
        s = torch.xpu.Event(enable_timing=True); e = torch.xpu.Event(enable_timing=True)
        s.record(); fn(); e.record(); torch.xpu.synchronize()
        ts.append(s.elapsed_time(e))
    return statistics.median(ts)

SHAPES_4 = [(21504, 21504, 5376), (21504, 5376, 7168), (21504, 28672, 5376), (21504, 5376, 14336)]
SHAPES_SMALL = [(1024, 21504, 5376), (1024, 5376, 7168), (1024, 28672, 5376), (1024, 5376, 14336)]

def run(shape, label):
    M, N, K = shape
    a = torch.randint(-127, 128, (M, K), dtype=torch.int8, device='xpu')
    w = torch.randint(-127, 128, (N, K), dtype=torch.int8, device='xpu')
    w_t = w.t()  # [K,N] view; row-major [N,K] weight viewed transposed
    try:
        fn = lambda: torch._int_mm(a, w_t)
        out = fn(); torch.xpu.synchronize()
        med = bench(fn)
        tops = 2.0 * M * N * K / (med * 1e9)
        print(f"torch._int_mm  [{label} M={M} N={N} K={K}] median={med:.3f} ms  {tops:.1f} TOPS  out={tuple(out.shape)} {out.dtype}", flush=True)
    except Exception as ex:
        print(f"torch._int_mm FAILED {label}: {ex}", flush=True)
    try:
        bs = torch.rand(N, dtype=torch.float32, device='xpu')
        as_ = torch.rand(M, dtype=torch.float32, device='xpu')
        fn = lambda: torch._scaled_mm(a, w_t, scale_a=as_, scale_b=bs, out_dtype=torch.bfloat16)
        out = fn(); torch.xpu.synchronize(); med = bench(fn)
        tops = 2.0 * M * N * K / (med * 1e9)
        print(f"torch._scaled_mm(bf16, rowwise/percol) [{label}] median={med:.3f} ms  {tops:.1f} TOPS", flush=True)
    except Exception as ex:
        print(f"torch._scaled_mm FAILED {label}: {type(ex).__name__} {str(ex)[:200]}", flush=True)

def run_omni(shape, label):
    try:
        import omni_xpu_kernel as ok
    except Exception as ex:
        print("omni_xpu_kernel unavailable", ex); return
    M, N, K = shape
    x = torch.randn(M, K, dtype=torch.bfloat16, device='xpu')
    w = torch.randint(-127, 128, (N, K), dtype=torch.int8, device='xpu')
    ws = torch.rand(N, dtype=torch.float32, device='xpu') * 0.01
    try:
        fn = lambda: ok.int8.int8_linear(x, w, ws, None, torch.bfloat16, convrot=False)
        out = fn(); torch.xpu.synchronize(); med = bench(fn)
        tops = 2.0 * M * N * K / (med * 1e9)
        print(f"omni_xpu_kernel.int8_linear(convrot=False) [{label}] median={med:.3f} ms  {tops:.1f} TOPS", flush=True)
    except Exception as ex:
        print(f"omni_xpu_kernel.int8_linear FAILED {label}: {type(ex).__name__} {str(ex)[:300]}", flush=True)

if __name__ == "__main__":
    print(torch.__version__, torch.xpu.get_device_name(0), flush=True)
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    for label, shapes in (("S21504", SHAPES_4), ("S1024", SHAPES_SMALL)):
        for shp in shapes:
            run(shp, label)
            if which == "all":
                run_omni(shp, label)
