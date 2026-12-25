#!/usr/bin/env python3
"""Phase-12 semantics edge tests: partial last block (S%64!=0), topk_ratio 0,
sink blocks, include_tail=0, chunked qb_diag_offset.  Uses the f16-view entry
p12_spark_f16v / p12_dense_f16v (device tensors via torch xpu)."""
import ctypes, sys, os
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import xuan_ref as X
lib = ctypes.CDLL("/tmp/xuan-xpu-p12/build/libp12spark.so")
lib.p12_last_error.restype = ctypes.c_char_p
lib.p12_spark_f16v.restype = ctypes.c_int
lib.p12_spark_f16v.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                               ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float,
                               ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                               ctypes.c_float, ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_int]
lib.p12_dense_f16v.restype = ctypes.c_int
lib.p12_dense_f16v.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
                               ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                               ctypes.POINTER(ctypes.c_double)]

def rel(a,b):
    a=np.asarray(a,np.float64).ravel(); b=np.asarray(b,np.float64).ravel()
    return float(np.linalg.norm(a-b)/np.linalg.norm(b))

def run(S_q, S_kv, H, topk, sink0=0, sink1=0, tail=1, qb_diag_offset=0, vscale=1.0, seed=0, label=""):
    g = torch.Generator("cpu").manual_seed(seed)
    q = (torch.randn(S_q, H*128, generator=g) * 0.5).to(torch.float16)
    k = (torch.randn(S_kv, H*128, generator=g) * 0.5).to(torch.float16)
    v = (torch.randn(S_kv, H*128, generator=g) * 0.5).to(torch.float16)
    Sp = ((S_kv + 63)//64)*64
    qd = q.xpu(); kd = k.xpu(); vd = v.xpu()
    # pad k/v to Sp zeros on xpu
    if Sp > S_kv:
        kp = torch.zeros(Sp, H*128, dtype=torch.float16); kp[:S_kv] = k
        vp = torch.zeros(Sp, H*128, dtype=torch.float16); vp[:S_kv] = v
        kd, vd = kp.xpu(), vp.xpu()
    out = np.zeros((S_q, H*128), dtype=np.float32)
    d = ctypes.c_double(0)
    rc = lib.p12_spark_f16v(qd.data_ptr(), kd.data_ptr(), vd.data_ptr(), out.ctypes.data, S_q, S_kv, H,
                            topk, sink0, sink1, tail, qb_diag_offset, 1.0, 1, ctypes.byref(d), 1)
    # torch fp16 reference (same numeric class as XPU f16 inputs) with xuan-exact selection
    # xuan_ref works on [H,S,D] f32-of-f16 values
    qf = q.float().numpy().reshape(S_q,H,128).transpose(1,0,2).copy()
    kf = k.float().numpy().reshape(S_kv,H,128).transpose(1,0,2).copy()
    vf = v.float().numpy().reshape(S_kv,H,128).transpose(1,0,2).copy()
    qt,kt,vt = torch.from_numpy(qf), torch.from_numpy(kf), torch.from_numpy(vf)
    # reference: since S_q may != S_kv and diag offset; emulate by using xuan_ref with padded S=S_kv only when equal
    xr = None
    if S_q == S_kv:
        # xuan cap (topk <= NK-1) is what the kernel does by default here
        xr = X.spark_attention_xuan(qt, kt, vt, topk_ratio=topk, sink0=sink0, sink1=sink1,
                                    include_tail=bool(tail), cap_topk=True)
        xr = xr.numpy().transpose(1,0,2).reshape(S_q, -1)
    print(f"{label} S_q={S_q} S_kv={S_kv} H={H} topk={topk} sink=({sink0},{sink1}) tail={tail} diagoff={qb_diag_offset}: rc {rc} ms {d.value:.1f} finite {np.isfinite(out).all()}"
          + (f" vs xuan_ref relL2 {rel(out, xr):.4e}" if xr is not None else ""), flush=True)
    return out

if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    # partial last block: S_kv=884 (NK=14, last block 52 rows), S_q=884
    run(64, 884, 4, 0.2, label="partial-NK (S_q!=S_kv)")
    run(884, 884, 4, 0.2, label="partial-S884")
    run(884, 884, 4, 0.5, label="partial-S884")
    run(884, 884, 4, 0.1, label="partial-S884")
    # topk=0 (diag only) and sinks
    run(256, 256, 4, 0.0, label="topk0")
    run(256, 256, 4, 0.2, sink0=0, sink1=2, label="sink01")
    run(256, 256, 4, 0.2, tail=0, label="notail")
    run(256, 256, 4, 1.0, label="topk1cap")
