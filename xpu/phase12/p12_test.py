#!/usr/bin/env python3
"""Phase-12 Spark/Sol XPU test + quality check (B70, owner venv read-only).

Runs the phase-12 SYCL Spark attention (libp12spark.so: p12_attn_bf16 /
p12_spark_f16v / p12_dense_bf16 / p12_dense_f16v) and compares against:
  * the torch CPU spark_ref (xpu/phase10/spark_ref.py) on the same tensors
  * the torch CPU dense fp32 reference (dense_attention)
  * the XPU dense fp32 kernel (p12_dense_bf16 / p12_dense_f16v)

Modes:
  synth <S> [H] [seed]             random bf16 qkv [S,3*H*128] (S%64==0)
  real <qkv_u16_file> <S> [H]      real layer0 qkv dump (uint16 bf16 packed rows)
  f16v <S> [H] [topk] [vscale]     f16-view entry + vscale test (V prescale)

All host<->device I/O is staged through sycl::malloc_host inside the library
(kernels only ever receive device pointers).
SPDX-License-Identifier: Apache-2.0
"""
import ctypes, math, os, sys, time
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.environ.get("P12_BUILD", "/tmp/xuan-xpu-p12/build")
for cand in (HERE, os.path.join(HERE, "site", "phase10"), "/tmp/xuan-xpu-p12/site/phase10",
             os.path.join(HERE, "..", "phase10")):
    if os.path.exists(os.path.join(cand, "spark_ref.py")):
        sys.path.insert(0, cand)
        break
from spark_ref import spark_attention, dense_attention

lib = ctypes.CDLL(os.path.join(BUILD, "libp12spark.so"))
lib.p12_last_error.restype = ctypes.c_char_p
lib.p12_attn_bf16.restype = ctypes.c_int
lib.p12_attn_bf16.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                              ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                              ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_int,
                              ctypes.c_int]
lib.p12_dense_bf16.restype = ctypes.c_int
lib.p12_dense_bf16.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                               ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_int]
lib.p12_spark_f16v.restype = ctypes.c_int
lib.p12_spark_f16v.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                               ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
                               ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                               ctypes.c_float, ctypes.c_int, ctypes.POINTER(ctypes.c_double),
                               ctypes.c_int]
lib.p12_dense_f16v.restype = ctypes.c_int
lib.p12_dense_f16v.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                               ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                               ctypes.POINTER(ctypes.c_double)]


def rel(a, b):
    a = np.asarray(a, dtype=np.float64).ravel(); b = np.asarray(b, dtype=np.float64).ravel()
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    return float(np.linalg.norm(a - b) / max(nb, 1e-30)), float((a * b).sum() / max(na * nb, 1e-30))


def bf16_to_f32(u16):
    return (np.asarray(u16, dtype=np.uint32) << 16).view(np.float32)


def packed_to_hsd(qkv_u16, S, H):
    """packed qkv rows [S, 3*H*128] bf16(u16) -> q,k,v [H,S,128] f32 torch."""
    f = bf16_to_f32(qkv_u16).reshape(S, 3, H, 128)
    return (torch.from_numpy(np.ascontiguousarray(f[:, 0].transpose(1, 0, 2))),
            torch.from_numpy(np.ascontiguousarray(f[:, 1].transpose(1, 0, 2))),
            torch.from_numpy(np.ascontiguousarray(f[:, 2].transpose(1, 0, 2))))


def hsd_to_flat(x):
    """[H,S,D] (torch or numpy) -> [S, H*D] numpy f32."""
    x = x.numpy() if torch.is_tensor(x) else np.asarray(x)
    return np.ascontiguousarray(x.transpose(1, 0, 2)).reshape(x.shape[1], -1)


def run_synth(S, H=56, seed=0):
    g = torch.Generator("cpu").manual_seed(seed)
    q = torch.randn(S, H * 128, generator=g).to(torch.bfloat16)
    k = torch.randn(S, H * 128, generator=g).to(torch.bfloat16)
    v = torch.randn(S, H * 128, generator=g).to(torch.bfloat16)
    qkv = torch.cat([q, k, v], dim=1).contiguous()
    qkv_u16 = qkv.view(torch.uint16).numpy()
    qt, kt, vt = packed_to_hsd(qkv_u16, S, H)

    ref = dense_attention(qt, kt, vt).numpy()                       # [H,S,D] fp32 torch
    ref_flat = hsd_to_flat(ref)

    out = np.zeros((S, H * 128), dtype=np.float32)
    d = ctypes.c_double(0.0)
    rc = lib.p12_dense_bf16(qkv_u16.ctypes.data, out.ctypes.data, S, H, 1, ctypes.byref(d), 1)
    print("dense_xpu rc", rc, lib.p12_last_error(), "ms", round(d.value, 2), flush=True)
    r, c = rel(out, ref_flat)
    print(f"XPU dense(fp32) vs torch dense: relL2 {r:.4e} cos {c:.7f} finite {np.isfinite(out).all()}", flush=True)

    def run_spark(topk, cap=1, extra=""):
        o16 = np.zeros((S, H * 128), dtype=np.uint16)
        d2 = ctypes.c_double(0.0)
        rc = lib.p12_attn_bf16(qkv_u16.ctypes.data, o16.ctypes.data, S, H, topk, 0, 0, 1, 1, ctypes.byref(d2), 0, cap)
        got = bf16_to_f32(o16).reshape(S, H * 128)
        r, c = rel(got, ref_flat)
        print(f"spark_xpu topk={topk} cap={cap}{extra}: rc {rc} ms {d2.value:.2f} relL2(vs torch dense) {r:.4e} cos {c:.6f} finite {np.isfinite(got).all()} absmax {np.abs(got).max():.3e}", flush=True)
        if S <= 2048 and H <= 8:
            sr = spark_attention(qt, kt, vt, topk_ratio=topk, include_tail=True).numpy().transpose(1, 0, 2).reshape(S, H * 128)
            r2, c2 = rel(got, sr)
            print(f"    spark_xpu vs torch spark_ref: relL2 {r2:.4e} cos {c2:.6f}", flush=True)

    run_spark(1.0, cap=0, extra=" (all-exact dense-equiv)")
    for topk in (1.0, 0.5, 0.2, 0.1):
        run_spark(topk)


def run_real(path, S, H=56):
    raw = np.fromfile(path, dtype=np.uint16)
    assert raw.size == S * 3 * H * 128, (raw.size, S * 3 * H * 128)
    qkv_u16 = raw.reshape(S, 3 * H * 128)
    qt, kt, vt = packed_to_hsd(qkv_u16, S, H)
    ref = dense_attention(qt, kt, vt).numpy()
    ref_flat = hsd_to_flat(ref)

    out = np.zeros((S, H * 128), dtype=np.float32)
    d = ctypes.c_double(0.0)
    rc = lib.p12_dense_bf16(qkv_u16.ctypes.data, out.ctypes.data, S, H, 1, ctypes.byref(d), 1)
    print("dense_xpu rc", rc, lib.p12_last_error(), "ms", round(d.value, 2), flush=True)
    r, c = rel(out, ref_flat)
    print(f"XPU dense(fp32) vs torch dense: relL2 {r:.4e} cos {c:.7f} finite {np.isfinite(out).all()}", flush=True)
    for topk, cap in ((1.0, 0), (1.0, 1), (0.5, 1), (0.2, 1), (0.1, 1)):
        o16 = np.zeros((S, H * 128), dtype=np.uint16)
        d2 = ctypes.c_double(0.0)
        rc = lib.p12_attn_bf16(qkv_u16.ctypes.data, o16.ctypes.data, S, H, topk, 0, 0, 1, 1, ctypes.byref(d2), 0, cap)
        got = bf16_to_f32(o16).reshape(S, H * 128)
        r, c = rel(got, ref_flat)
        print(f"spark_xpu topk={topk} cap={cap}: rc {rc} ms {d2.value:.2f} relL2 {r:.4e} cos {c:.6f} finite {np.isfinite(got).all()} absmax {np.abs(got).max():.3e}", flush=True)
        if S <= 1024:
            sr = spark_attention(qt, kt, vt, topk_ratio=topk, include_tail=True).numpy().transpose(1, 0, 2).reshape(S, H * 128)
            r2, c2 = rel(got, sr)
            print(f"    spark_xpu vs torch spark_ref: relL2 {r2:.4e} cos {c2:.6f}", flush=True)


def run_f16v(S, H=8, topk=0.2, vscale=1.0):
    """f16-view entry: V pre-scaled by vscale in the tensors; out_scale 1/vscale."""
    g = torch.Generator("cpu").manual_seed(0)
    q = (torch.randn(S, H * 128, generator=g) * 0.1).float()
    k = (torch.randn(S, H * 128, generator=g) * 0.1).float()
    v = (torch.randn(S, H * 128, generator=g) * 0.1).float()
    q16np = q.to(torch.float16).numpy(); k16np = k.to(torch.float16).numpy()
    v16np = (v * vscale).to(torch.float16).numpy()
    out = np.zeros((S, H * 128), dtype=np.float32)
    d = ctypes.c_double(0.0)
    rc = lib.p12_dense_f16v(q16np.ctypes.data, k16np.ctypes.data, v16np.ctypes.data, out.ctypes.data, S, S, H, 1, ctypes.byref(d))
    dense = out / vscale
    rc = lib.p12_spark_f16v(q16np.ctypes.data, k16np.ctypes.data, v16np.ctypes.data, out.ctypes.data, S, S, H,
                            topk, 0, 0, 1, 0, 1.0 / vscale, 1, ctypes.byref(d), 1)
    print("spark_f16v rc", rc, lib.p12_last_error(), "ms", round(d.value, 2), flush=True)
    r, c = rel(out, dense)
    print(f"f16v topk={topk} vscale={vscale}: spark vs XPU dense relL2 {r:.4e} cos {c:.6f} finite {np.isfinite(out).all()}", flush=True)
    qt = torch.from_numpy(q.to(torch.float16).float().numpy().reshape(S, H, 128).transpose(1, 0, 2).copy())
    kt = torch.from_numpy(k.to(torch.float16).float().numpy().reshape(S, H, 128).transpose(1, 0, 2).copy())
    vt = torch.from_numpy((v * vscale).to(torch.float16).float().numpy().reshape(S, H, 128).transpose(1, 0, 2).copy())
    sr = spark_attention(qt, kt, vt, topk_ratio=topk, include_tail=True).numpy().transpose(1, 0, 2).reshape(S, H * 128)
    r2, c2 = rel(out, sr)
    print(f"f16v topk={topk}: spark vs torch spark_ref relL2 {r2:.4e} cos {c2:.6f}", flush=True)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "synth":
        run_synth(int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 56, int(sys.argv[4]) if len(sys.argv) > 4 else 0)
    elif mode == "real":
        run_real(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]) if len(sys.argv) > 4 else 56)
    elif mode == "f16v":
        run_f16v(int(sys.argv[2]), int(sys.argv[3]) if len(sys.argv) > 3 else 8,
                 float(sys.argv[4]) if len(sys.argv) > 4 else 0.2, float(sys.argv[5]) if len(sys.argv) > 5 else 1.0)
    else:
        raise SystemExit("mode synth|real|f16v")
