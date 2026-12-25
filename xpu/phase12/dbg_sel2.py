import ctypes, numpy as np, torch, sys, os, math
np.set_printoptions(precision=4, suppress=True)
S, H = 256, 8
g = torch.Generator("cpu").manual_seed(0)
q = torch.randn(S, H*128, generator=g).to(torch.bfloat16)
k = torch.randn(S, H*128, generator=g).to(torch.bfloat16)
v = torch.randn(S, H*128, generator=g).to(torch.bfloat16)
qkv = torch.cat([q,k,v], dim=1).contiguous()
u16 = qkv.view(torch.uint16).numpy()
f = (u16.astype(np.uint32) << 16).view(np.float32).reshape(S, 3, H, 128)
qf = torch.from_numpy(np.ascontiguousarray(f[:,0].transpose(1,0,2))).float()
kf = torch.from_numpy(np.ascontiguousarray(f[:,1].transpose(1,0,2))).float()
B=64; nk=4
def bmean(x):
    pad = torch.zeros(H, nk*B, 128); pad[:, :S] = x; return pad.reshape(H, nk, B, 128).mean(2)
qm = bmean(qf); km = bmean(kf); kmc = km - kf.mean(1, keepdim=True)
s = (qm @ kmc.transpose(1,2)) * (1/128**0.5 * 1.4426950408889634)
print("s[0] f32:\n", s[0])
print("s[0] ord16:\n", s[0].to(torch.float16).float())
# what does the SYCL dump produce? add a dump of sblk and thr: use p12_dump_sel sel bits
lib = ctypes.CDLL("/tmp/xuan-xpu-p12/build/libp12spark.so")
lib.p12_last_error.restype = ctypes.c_char_p
lib.p12_dump_sel.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int,
                             ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
for r in (0.5, 0.2):
    cnt = np.zeros((H,nk), dtype=np.int32); sel = np.zeros((H,nk), dtype=np.uint32); tml = np.zeros((H,nk,2), dtype=np.float32)
    rc = lib.p12_dump_sel(u16.ctypes.data, S, H, r, 0, 0, 1, 1, cnt.ctypes.data, sel.ctypes.data, tml.ctypes.data)
    print("r",r,"cnt[0]",cnt[0],"sel[0]",[hex(int(x)) for x in sel[0]])
    # decode thr
    for x in sel[0]:
        thr = int(x) & 0xFFFF
        # ordered u16 -> f32
        raw = (thr ^ 0x8000) if (thr & 0x8000) else (~thr & 0xFFFF)
        fb = np.uint16(raw)
        print("   thr bits", hex(thr), "f32", float(np.frombuffer(fb.tobytes(), dtype=np.float16)[0]))
print("expected thr r=0.5 (2nd largest):", s[0].flatten().sort(descending=True).values[1].item(), "r=0.2 (1st):", s[0].flatten().max().item())
