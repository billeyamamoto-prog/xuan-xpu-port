import numpy as np, torch, torch.nn.functional as F, sys
S=int(sys.argv[1]) if len(sys.argv)>1 else 64
H=56; D=128; inner=H*D
def bf(u): return (u.astype(np.uint32)<<16).view(np.float32)
qkv=torch.from_numpy(bf(np.fromfile('/tmp/xuan-xpu-p4/in_attn_qkv.bf16',dtype=np.uint16)).reshape(S,3*inner).copy())
out=torch.from_numpy(bf(np.fromfile('/tmp/xuan-xpu-p4/out_attn_fast.bf16',dtype=np.uint16)).reshape(S,inner).copy())
q=qkv[:,:inner].view(S,H,D).transpose(0,1).unsqueeze(0)
k=qkv[:,inner:2*inner].view(S,H,D).transpose(0,1).unsqueeze(0)
v=qkv[:,2*inner:].view(S,H,D).transpose(0,1).unsqueeze(0)
ref=F.scaled_dot_product_attention(q,k,v,scale=1/np.sqrt(D)).squeeze(0).transpose(0,1).reshape(S,inner)
diff=(out-ref).float()
rel=(diff.norm()/ref.float().norm()).item()
print(f"vs torch sdpa (fp32 ref): relL2={rel:.4e} maxabs={diff.abs().max().item():.3e} finite={torch.isfinite(out).all().item()}")
