import ctypes, sys, os
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
from xuan_ref import spark_attention_xuan, ord16
from spark_ref import dense_attention
lib = ctypes.CDLL("/tmp/xuan-xpu-p12/build/libp12spark.so")
lib.p12_last_error.restype = ctypes.c_char_p
lib.p12_attn_bf16.restype = ctypes.c_int
lib.p12_attn_bf16.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                              ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                              ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_int]
lib.p12_dump_sel.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int,
                             ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
S, H = int(sys.argv[1]), int(sys.argv[2])
g = torch.Generator("cpu").manual_seed(0)
q = torch.randn(S, H*128, generator=g).to(torch.bfloat16)
k = torch.randn(S, H*128, generator=g).to(torch.bfloat16)
v = torch.randn(S, H*128, generator=g).to(torch.bfloat16)
u16 = torch.cat([q,k,v], dim=1).contiguous().view(torch.uint16).numpy()
f = (u16.astype(np.uint32) << 16).view(np.float32).reshape(S, 3, H, 128)
qt = torch.from_numpy(np.ascontiguousarray(f[:,0].transpose(1,0,2)))
kt = torch.from_numpy(np.ascontiguousarray(f[:,1].transpose(1,0,2)))
vt = torch.from_numpy(np.ascontiguousarray(f[:,2].transpose(1,0,2)))
r = float(sys.argv[3]) if len(sys.argv) > 3 else 0.2
o16 = np.zeros((S, H*128), dtype=np.uint16); d=ctypes.c_double(0)
rc = lib.p12_attn_bf16(u16.ctypes.data, o16.ctypes.data, S, H, r, 0, 0, 1, 1, ctypes.byref(d), 0, 1)
got = ((o16.astype(np.uint32) << 16).view(np.float32)).reshape(S, H, 128)
xr = spark_attention_xuan(qt, kt, vt, topk_ratio=r, cap_topk=True).numpy().transpose(1,0,2)  # [S,H,D]
dn = dense_attention(qt, kt, vt).numpy().transpose(1,0,2)
# per q-block relL2 vs ref
for qb in range(S//64):
    sl = slice(qb*64, (qb+1)*64)
    a = got[sl].reshape(-1); b = xr[sl].reshape(-1); c = dn[sl].reshape(-1)
    print(f"qb={qb}: SYCL vs xuan_ref relL2 {np.linalg.norm(a-b)/np.linalg.norm(b):.4e} | SYCL vs dense {np.linalg.norm(a-c)/np.linalg.norm(c):.4e} | ref vs dense {np.linalg.norm(b-c)/np.linalg.norm(c):.4e}")
# per head
for hh in range(min(H,4)):
    a = got[:,hh]; b = xr[:,hh]; c = dn[:,hh]
    print(f"h={hh}: SYCL vs ref {np.linalg.norm(a-b)/np.linalg.norm(b):.4e} | SYCL vs dense {np.linalg.norm(a-c)/np.linalg.norm(c):.4e} | ref vs dense {np.linalg.norm(b-c)/np.linalg.norm(c):.4e}")
# tail_ml compare
NQ=(S+63)//64
cnt = np.zeros((H,NQ), dtype=np.int32); sel = np.zeros((H,NQ), dtype=np.uint32); tml = np.zeros((H,NQ,2), dtype=np.float32)
rc = lib.p12_dump_sel(u16.ctypes.data, S, H, r, 0, 0, 1, 1, cnt.ctypes.data, sel.ctypes.data, tml.ctypes.data)
print("SYCL tail_ml[0]:", tml[0])
