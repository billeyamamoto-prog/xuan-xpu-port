#!/usr/bin/env python3
"""Compare SYCL Spark (libp12spark.so) against the xuan-exact torch reference
(xuan_ref.spark_attention_xuan: ordered-fp16 proxy, xuan cap topk<=NK-1,
histogram over non-sink blocks, diag union).  Same inputs; fp32 numpy both."""
import ctypes, sys, os
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from xuan_ref import spark_attention_xuan, dense_attention
lib = ctypes.CDLL("/tmp/xuan-xpu-p12/build/libp12spark.so")
lib.p12_last_error.restype = ctypes.c_char_p
lib.p12_attn_bf16.restype = ctypes.c_int
lib.p12_attn_bf16.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                              ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                              ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_int]
S = int(sys.argv[1]) if len(sys.argv) > 1 else 256
H = int(sys.argv[2]) if len(sys.argv) > 2 else 8
seed = int(sys.argv[3]) if len(sys.argv) > 3 else 0
g = torch.Generator("cpu").manual_seed(seed)
q = torch.randn(S, H*128, generator=g).to(torch.bfloat16)
k = torch.randn(S, H*128, generator=g).to(torch.bfloat16)
v = torch.randn(S, H*128, generator=g).to(torch.bfloat16)
qkv = torch.cat([q,k,v], dim=1).contiguous()
u16 = qkv.view(torch.uint16).numpy()
f = (u16.astype(np.uint32) << 16).view(np.float32).reshape(S, 3, H, 128)
qt = torch.from_numpy(np.ascontiguousarray(f[:,0].transpose(1,0,2)))
kt = torch.from_numpy(np.ascontiguousarray(f[:,1].transpose(1,0,2)))
vt = torch.from_numpy(np.ascontiguousarray(f[:,2].transpose(1,0,2)))
ref = dense_attention(qt, kt, vt).numpy().transpose(1,0,2).reshape(S, -1)
def rel(a,b):
    a=np.asarray(a,np.float64).ravel(); b=np.asarray(b,np.float64).ravel()
    return float(np.linalg.norm(a-b)/np.linalg.norm(b))
for topk, cap in ((1.0,0),(1.0,1),(0.5,1),(0.2,1),(0.1,1)):
    o16 = np.zeros((S, H*128), dtype=np.uint16); d=ctypes.c_double(0)
    rc = lib.p12_attn_bf16(u16.ctypes.data, o16.ctypes.data, S, H, topk, 0, 0, 1, 1, ctypes.byref(d), 0, cap)
    got = ((o16.astype(np.uint32) << 16).view(np.float32)).reshape(S, -1)
    xr = spark_attention_xuan(qt, kt, vt, topk_ratio=topk, cap_topk=bool(cap)).numpy().transpose(1,0,2).reshape(S, -1)
    print(f"topk={topk} cap={cap}: SYCL vs xuan_ref relL2 {rel(got, xr):.4e}  | SYCL vs dense {rel(got, ref):.4e}  xuan_ref vs dense {rel(xr, ref):.4e}", flush=True)
