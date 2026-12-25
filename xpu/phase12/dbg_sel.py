import ctypes, numpy as np, torch, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
lib = ctypes.CDLL("/tmp/xuan-xpu-p12/build/libp12spark.so")
lib.p12_last_error.restype = ctypes.c_char_p
lib.p12_dump_sel.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int,
                             ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
lib.p12_dump_sel.restype = ctypes.c_int
S, H = 256, 8
g = torch.Generator("cpu").manual_seed(0)
q = torch.randn(S, H*128, generator=g).to(torch.bfloat16)
k = torch.randn(S, H*128, generator=g).to(torch.bfloat16)
v = torch.randn(S, H*128, generator=g).to(torch.bfloat16)
qkv = torch.cat([q,k,v], dim=1).contiguous()
u16 = qkv.view(torch.uint16).numpy()
NQ = (S+63)//64
for r in (0.5, 0.2):
    cnt = np.zeros((H,NQ), dtype=np.int32); sel = np.zeros((H,NQ), dtype=np.uint32); tml = np.zeros((H,NQ,2), dtype=np.float32)
    rc = lib.p12_dump_sel(u16.ctypes.data, S, H, r, 0, 0, 1, 1, cnt.ctypes.data, sel.ctypes.data, tml.ctypes.data)
    print("r",r,"rc",rc,lib.p12_last_error())
    print(" cnt[0]:", cnt[0], "sel[0]", [hex(int(x)) for x in sel[0]], "tml[0]", tml[0])
    print(" cnt all:", cnt.ravel())
# also compute the numpy/torch xuan reference selection counts for comparison
B=64; nk=NQ
f = (u16.astype(np.uint32) << 16).view(np.float32).reshape(S, 3, H, 128)
qf = torch.from_numpy(np.ascontiguousarray(f[:,0].transpose(1,0,2))).float()
kf = torch.from_numpy(np.ascontiguousarray(f[:,1].transpose(1,0,2))).float()
def bmean(x):
    pad = torch.zeros(H, nk*B, 128); pad[:, :S] = x; return pad.reshape(H, nk, B, 128).mean(2)
qm = bmean(qf); km = bmean(kf); kmc = km - kf.mean(1, keepdim=True)
s = (qm @ kmc.transpose(1,2)) * (1/128**0.5 * 1.4426950408889634)
s = s.to(torch.float16).float()
for r in (0.5, 0.2):
    ks = max(1, min(int(round(r*nk)), nk-1))
    kb = torch.arange(nk); qb = torch.arange(nk)[:,None]
    diag = (kb[None,:]-qb).abs() <= 1
    mask_diag = diag[None].expand(H,nk,nk)
    s_ns = s.masked_fill(mask_diag, float('-inf'))
    kth = s_ns.sort(-1, descending=True).values[:,:,ks-1].unsqueeze(-1)
    top = s_ns >= kth
    ex = mask_diag | top
    print("torch r",r,"k_select",ks,"exact cnt[0]", ex[0].sum(-1).tolist())

print("---- xuan-exact (no diag mask in topk) ----")
for r in (0.5, 0.2):
    ks = max(1, min(int(round(r*nk)), nk-1))
    kb = torch.arange(nk); qb = torch.arange(nk)[:,None]
    diag = ((kb[None,:]-qb).abs() <= 1)[None].expand(H,nk,nk)
    kth = s.sort(-1, descending=True).values[:,:,ks-1].unsqueeze(-1)
    ex = diag | (s >= kth)
    print("r",r,"xuan-exact cnt[0]", ex[0].sum(-1).tolist())
