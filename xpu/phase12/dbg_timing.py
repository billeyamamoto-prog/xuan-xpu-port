import ctypes, time, numpy as np, torch, sys
S,H = int(sys.argv[1]), int(sys.argv[2])
lib = ctypes.CDLL("/tmp/xuan-xpu-p12/build/libp12spark.so")
lib.p12_last_error.restype = ctypes.c_char_p
lib.p12_attn_bf16.restype = ctypes.c_int
lib.p12_attn_bf16.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
                              ctypes.c_float, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                              ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_int]
g = torch.Generator("cpu").manual_seed(0)
q = torch.randn(S, H*128, generator=g).to(torch.bfloat16)
k = torch.randn(S, H*128, generator=g).to(torch.bfloat16)
v = torch.randn(S, H*128, generator=g).to(torch.bfloat16)
u16 = torch.cat([q,k,v],1).contiguous().view(torch.uint16).numpy()
o = np.zeros((S,H*128), dtype=np.uint16)
d = ctypes.c_double(0)
for topk in (0.2, 1.0):
    for cap in (1, 0):
        if topk != 1.0 and cap == 0: continue
        for it in (1, 3):
            t=time.time()
            rc = lib.p12_attn_bf16(u16.ctypes.data, o.ctypes.data, S, H, topk, 0, 0, 1, it, ctypes.byref(d), 1, cap)
            print(f"S={S} H={H} topk={topk} cap={cap} iters={it}: rc {rc} ms {d.value:.1f} wall {time.time()-t:.2f}", flush=True)
