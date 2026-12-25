import torch
out="/tmp/xuan-xpu-p2/real"
def rd(n,dt): return torch.frombuffer(bytearray(open(f"{out}/{n}","rb").read()),dtype=dt)
hh=torch.tensor([[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]],dtype=torch.float32); H=hh
while H.shape[0]<256: H=torch.kron(H,hh)
Hn=H/16.0
x=rd("b0_x.bf16",torch.uint16).view(torch.bfloat16).reshape(64,5376).float()
qkv=rd("b0_qkv_rope.bf16",torch.uint16).view(torch.bfloat16).reshape(64,21504).float()
qn=rd("b0_qnorm.bf16",torch.uint16).view(torch.bfloat16).float()
kn=rd("b0_knorm.bf16",torch.uint16).view(torch.bfloat16).float()
cos=rd("b0_cos.f32",torch.float32).reshape(64,48); sin=rd("b0_sin.f32",torch.float32).reshape(64,48)
# reference: fp32 qkv linear from dequantised unrotated weights
wq=rd("b0_wqkv_rot.i8",torch.int8).reshape(21504,5376).float()*rd("b0_wqkv_rot_ws.f32",torch.float32).reshape(-1,1)
# our rotated weights correspond to W_rot=W@H; so unrotate to get original: W = W_rot@H (since H orthogonal sym)
W=wq.reshape(21504,-1,256)@Hn; W=W.reshape(21504,5376)
yref=x@W.T   # fp32 qkv (before norm+rope)
# our qkv actual before norm+rope not directly dumped; recompute expected after norm+rope from yref
def rmsrope(y):
    y=y.clone().reshape(64,3*56,128)  # H=56 heads: q 56, k 56, v 56
    for hd in (0,1):
        nw = qn if hd==0 else kn
        start=hd*56; stop=(hd+1)*56
        seg=y[:,start:stop,:]
        rstd=(seg.pow(2).mean(-1,keepdim=True)+1e-5).rsqrt()
        seg=seg*rstd*nw
        half=48
        x0=seg[...,:half]; x1=seg[...,half:96]
        c=cos[:,None,:]; s=sin[:,None,:]
        seg=torch.cat([x0*c-x1*s, x0*s+x1*c, seg[...,96:]],dim=-1)
        y[:,start:stop,:]=seg
    return y.reshape(64,21504)
ref=rmsrope(yref.clone())
# our qkv differs from ref only by int8 quant noise (~1.3e-2 relL2); compare full
print("qkv-rope vs fp32 reference relL2:", ((qkv-ref).norm()/ref.norm()).item())
# also compare v-part (no rope/norm) vs fp32 v
vi=slice(112*128,168*128)
print("v-part relL2 vs fp32:", ((qkv[:,vi]-yref[:,vi]).norm()/yref[:,vi].norm()).item())
# and q part
print("q-part vs fp32:", ((qkv[:,:56*128]-ref[:,:56*128]).norm()/ref[:,:56*128].norm()).item())
