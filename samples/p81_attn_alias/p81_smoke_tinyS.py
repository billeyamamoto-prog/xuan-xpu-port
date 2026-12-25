#!/usr/bin/env python3
"""Phase-74 smoke: p10 ABI tiny-S forward (old vs micro flags) — parity + no crash.
One handle per process; run separately for each P11_ATTN_MICRO value.
usage: P11_ATTN_MICRO=<v> python p74_smoke.py <lib.so> <out.npy> [S] [chunk]
"""
import ctypes, os, sys, time
import numpy as np
CK = "/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors"
lib = ctypes.CDLL(sys.argv[1]); outp = sys.argv[2]
S = int(sys.argv[3]) if len(sys.argv) > 3 else 128
chunk = int(sys.argv[4]) if len(sys.argv) > 4 else 0
lib.p10_last_error.restype = ctypes.c_char_p
lib.p10_open.argtypes=[ctypes.c_char_p,ctypes.c_int,ctypes.c_int]; lib.p10_open.restype=ctypes.c_int
lib.p10_reset.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_int]; lib.p10_reset.restype=ctypes.c_int
lib.p10_upload.argtypes=[ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p]; lib.p10_upload.restype=ctypes.c_int
lib.p10_forward.argtypes=[ctypes.c_int,ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p]; lib.p10_forward.restype=ctypes.c_int
lib.p10_mem_info.argtypes=[ctypes.c_int,ctypes.c_void_p]
lib.p10_close.argtypes=[ctypes.c_int]
lib.p10_attn_bench.argtypes=[ctypes.c_int,ctypes.c_int,ctypes.c_void_p]; lib.p10_attn_bench.restype=ctypes.c_int
t=time.time(); h=lib.p10_open(CK.encode(), 50, 1); print("open", h, round(time.time()-t,2), lib.p10_last_error(), flush=True)
if h < 0: sys.exit(3)
print("attn_bench before reset:", lib.p10_attn_bench(h,1,None), flush=True)
M=2
rng=np.random.default_rng(42)
x=(rng.standard_normal((S,5376)).astype(np.float32)*0.5).astype(np.float16).view(np.uint16)  # not bf16; use float32->bf16 bits below
# proper bf16: take f32, round to bf16 via torch
import torch
xbf=torch.from_numpy(rng.standard_normal((S,5376)).astype(np.float32)).bfloat16().view(torch.uint16).numpy()
seg=np.array([[0,S//2,0],[S//2,S,2]],dtype=np.int32)  # tag 0 video, 2 audio-ish
tvals=np.array([0.5,0.25],dtype=np.float32)
cosf=np.ones((S,48),dtype=np.float32)*0.5; sinf=np.ones((S,48),dtype=np.float32)*0.5
print("reset", lib.p10_reset(h,S,M,chunk), lib.p10_last_error(), flush=True)
rc=lib.p10_upload(h, xbf.ctypes.data, seg.ctypes.data, 2, M, tvals.ctypes.data, cosf.ctypes.data, sinf.ctypes.data)
print("upload rc", rc, lib.p10_last_error(), flush=True)
mi=(ctypes.c_longlong*3)(); lib.p10_mem_info(h,mi); print("mem MiB", [round(v/2**20,1) for v in mi], flush=True)
vr=list(range(0,S//2)); ar=list(range(S//2,S))
vr=np.asarray(vr,dtype=np.int32); ar=np.asarray(ar,dtype=np.int32)
vo=np.zeros((S//2,96),dtype=np.float32); ao=np.zeros((S//2,32),dtype=np.float32)
ms=(ctypes.c_double*5)()
t=time.time(); rc=lib.p10_forward(h, vr.ctypes.data, len(vr), ar.ctypes.data, len(ar), vo.ctypes.data, ao.ctypes.data, ms)
print("forward rc", rc, "wall", round(time.time()-t,2), "ms", [round(v,1) for v in ms], lib.p10_last_error(), flush=True)
print("finite", bool(np.isfinite(vo).all()), bool(np.isfinite(ao).all()), "absmax", float(np.abs(vo).max()), float(np.abs(ao).max()), flush=True)
np.save(outp+".vo.npy", vo); np.save(outp+".ao.npy", ao)
lib.p10_close(h)
print("done", flush=True)
