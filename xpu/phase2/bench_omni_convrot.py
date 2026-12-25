import torch, time
import omni_xpu_kernel
from omni_xpu_kernel import int8 as I8
dev="xpu"
def bench(fn, iters=20):
    for _ in range(5): fn()
    torch.xpu.synchronize()
    ts=[]
    for _ in range(iters):
        t0=time.perf_counter(); fn(); torch.xpu.synchronize(); ts.append((time.perf_counter()-t0)*1e3)
    ts.sort(); return ts[len(ts)//2]
torch.manual_seed(0)
for S in (1024, 21504):
    tot=0; totp=0
    for name,N,K in (("qkv",21504,5376),("out",5376,7168),("fc1",28672,5376),("fc2",5376,14336)):
        wq=torch.randint(-127,128,(N,K),dtype=torch.int8,device=dev)
        ws=torch.rand(N,1,device=dev,dtype=torch.float32)*0.01+0.001
        x=torch.randn(S,K,device=dev,dtype=torch.bfloat16)
        t=bench(lambda: I8.int8_linear(x,wq,ws,bias=None,out_dtype=torch.bfloat16,convrot=True,convrot_groupsize=256))
        # prequantized path using our own rotation+quant via omni native rotate + quantize? use int8_linear_prequantized requires x_int8; use omni quantize_int8_convrot_fused if exposed
        t2=bench(lambda: I8.int8_linear(x,wq,ws,bias=None,out_dtype=torch.bfloat16,convrot=False,convrot_groupsize=256))
        fl=2*S*N*K/1e9
        print(f"S={S} {name}: convrot=True {t:.3f} ms {fl/t:.1f} TOPS | convrot=False {t2:.3f} ms {fl/t2:.1f} TOPS")
        tot+=t; totp+=t2
    print(f"S={S} 4-GEMM total convrot=True: {tot:.3f} ms ({16573.0 if S==21504 else 16573.0*1024/21504:.0f} GFLOP -> {16573.0 if S==21504 else 16573.0*1024/21504:.1f} GFLOP / {tot:.3f} = {16573.0 if S==21504 else 16573.0*1024/21504:.1f} TOPS)")
