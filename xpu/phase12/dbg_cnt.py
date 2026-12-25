import ctypes, sys, os
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from xuan_ref import ord16
from spark_ref import dense_attention
lib = ctypes.CDLL("/tmp/xuan-xpu-p12/build/libp12spark.so")
lib.p12_last_error.restype = ctypes.c_char_p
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
NQ = (S+63)//64
for r in (0.5, 0.2):
    cnt = np.zeros((H,NQ), dtype=np.int32); sel = np.zeros((H,NQ), dtype=np.uint32); tml = np.zeros((H,NQ,2), dtype=np.float32)
    rc = lib.p12_dump_sel(u16.ctypes.data, S, H, r, 0, 0, 1, 1, cnt.ctypes.data, sel.ctypes.data, tml.ctypes.data)
    # reference counts (xuan-exact)
    def bmean(x):
        pad = torch.zeros(H, NQ*64, 128); pad[:, :S] = x; return pad.reshape(H, NQ, 64, 128).mean(2)
    qm = bmean(qt); km = bmean(kt); kmc = km - kt.mean(1, keepdim=True)
    s = ord16((qm @ kmc.transpose(1,2)) * (1/128**0.5 * 1.4426950408889634))
    nk = NQ
    ks = max(1, min(int(round(r*nk)), nk-1))
    kb = torch.arange(nk); qb = torch.arange(nk)[:,None]
    diag = ((kb[None,:]-qb).abs() <= 1)[None].expand(H,nk,nk)
    kth = s.sort(-1, descending=True).values[:,:,ks-1].unsqueeze(-1)
    ex = diag | (s >= kth)
    refcnt = ex.sum(-1).to(torch.int32).numpy()
    print(f"r={r}: SYCL cnt == ref cnt? {(cnt==refcnt).all()}  n_diff={(cnt!=refcnt).sum()}  SYCL[0] {cnt[0]} ref[0] {refcnt[0]}")
    if not (cnt==refcnt).all():
        print("  diff idx", np.argwhere(cnt!=refcnt)[:10])
        h0,q0 = np.argwhere(cnt!=refcnt)[0]
        print("  h,q", h0, q0, "SYCL row", s[h0,q0], "thr sel", hex(int(sel[h0,q0])))
        print("  ref kth", kth[h0,q0,0].item())
