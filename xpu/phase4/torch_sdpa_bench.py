import torch, torch.nn.functional as F, time, numpy as np
for S in (64,1024,4096,21504):
    q = torch.randn(1,56,S,128, device="xpu", dtype=torch.bfloat16)
    for _ in range(3): o = F.scaled_dot_product_attention(q,q,q)
    torch.xpu.synchronize()
    it = 20 if S<=1024 else 5
    ts=[]
    for _ in range(it):
        t0=time.perf_counter(); o=F.scaled_dot_product_attention(q,q,q); torch.xpu.synchronize(); ts.append((time.perf_counter()-t0)*1e3)
    ts.sort(); print(f"S={S} torch sdpa bf16 median={ts[len(ts)//2]:.4f} ms")
