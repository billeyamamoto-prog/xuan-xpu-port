#!/usr/bin/env python3
"""Phase-12 real layer-0 qkv quality check: SYCL Spark (p12_spark_f16v on XPU
f16 tensors) vs dense (XPU dense fp32 kernel) and torch CPU dense/spark_ref.
qkvrope dump = packed [S, 3*H*128] bf16 (p10 P10_DUMP_QKVROPE, layer 0)."""
import ctypes, sys, os
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import xuan_ref as X
from spark_ref import spark_attention, dense_attention
lib = ctypes.CDLL("/tmp/xuan-xpu-p12/build/libp12spark.so")
lib.p12_last_error.restype = ctypes.c_char_p
lib.p12_spark_f16v.restype = ctypes.c_int
lib.p12_spark_f16v.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                               ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
                               ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                               ctypes.c_float, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_int]
lib.p12_dense_f16v.restype = ctypes.c_int
lib.p12_dense_f16v.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                               ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_double)]
path = sys.argv[1]; S = int(sys.argv[2]); H = 56
raw = np.fromfile(path, dtype=np.uint16)
assert raw.size == S * 3 * H * 128, (raw.size, S * 3 * H * 128)
f = (raw.astype(np.uint32) << 16).view(np.float32).reshape(S, 3, H, 128)
qt = torch.from_numpy(np.ascontiguousarray(f[:, 0].transpose(1, 0, 2)))   # [H,S,128] f32 (bf16 values)
kt = torch.from_numpy(np.ascontiguousarray(f[:, 1].transpose(1, 0, 2)))
vt = torch.from_numpy(np.ascontiguousarray(f[:, 2].transpose(1, 0, 2)))
print("S", S, "q absmax", float(qt.abs().max()), "k absmax", float(kt.abs().max()), "v absmax", float(vt.abs().max()), flush=True)
# XPU f16 tensors (row-major [S,H*128]) in the p10 layout
qx = qt.permute(1, 0, 2).reshape(S, H * 128).to(torch.float16).contiguous().xpu()
kx = kt.permute(1, 0, 2).reshape(S, H * 128).to(torch.float16).contiguous().xpu()
vx = vt.permute(1, 0, 2).reshape(S, H * 128).to(torch.float16).contiguous().xpu()
# padded k/v to ceil64
Sp = ((S + 63) // 64) * 64
if Sp > S:
    kp = torch.zeros(Sp, H * 128, dtype=torch.float16, device="xpu"); kp[:S] = kx; kx = kp
    vp = torch.zeros(Sp, H * 128, dtype=torch.float16, device="xpu"); vp[:S] = vx; vx = vp
out = np.zeros((S, H * 128), dtype=np.float32); d = ctypes.c_double(0)
rc = lib.p12_dense_f16v(qx.data_ptr(), kx.data_ptr(), vx.data_ptr(), out.ctypes.data, S, S, H, 1, ctypes.byref(d))
dense_xpu = out.copy()
print("dense_xpu rc", rc, lib.p12_last_error(), "ms", round(d.value, 2), flush=True)
def rel(a, b):
    a = np.asarray(a, np.float64).ravel(); b = np.asarray(b, np.float64).ravel()
    return float(np.linalg.norm(a - b) / np.linalg.norm(b)), float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b)))
# torch fp32 dense reference on the bf16 values (f32)
ref_t = dense_attention(qt, kt, vt).numpy().transpose(1, 0, 2).reshape(S, -1)
r, c = rel(dense_xpu, ref_t)
print(f"XPU dense f16-in vs torch fp32 dense: relL2 {r:.4e} cos {c:.7f} finite {np.isfinite(dense_xpu).all()}", flush=True)
for topk, cap in ((1.0, 0), (1.0, 1), (0.5, 1), (0.2, 1), (0.1, 1)):
    rc = lib.p12_spark_f16v(qx.data_ptr(), kx.data_ptr(), vx.data_ptr(), out.ctypes.data, S, S, H,
                            topk, 0, 0, 1, 0, 1.0, 1, ctypes.byref(d), cap)
    got = out.copy()
    r, c = rel(got, ref_t)
    xr = X.spark_attention_xuan(qt, kt, vt, topk_ratio=topk, cap_topk=bool(cap)).numpy().transpose(1, 0, 2).reshape(S, -1)
    r2, c2 = rel(got, xr)
    sr = spark_attention(qt, kt, vt, topk_ratio=topk, include_tail=True).numpy().transpose(1, 0, 2).reshape(S, -1)
    r3, c3 = rel(got, sr)
    print(f"topk={topk} cap={cap}: rc {rc} ms {d.value:.1f} | vs torch dense relL2 {r:.4e} cos {c:.6f} | vs xuan_ref {r2:.4e} | vs spark_ref {r3:.4e} | finite {np.isfinite(got).all()}", flush=True)
