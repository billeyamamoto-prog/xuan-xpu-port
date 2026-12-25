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
wq=rd("b0_wqkv_rot.i8",torch.int8).reshape(21504,5376); sws=rd("b0_wqkv_rot_ws.f32",torch.float32).reshape(-1,1)
xr=(x.reshape(64,-1,256)@Hn).reshape(64,5376); xs=xr.abs().amax(1,keepdim=True)/127.0
xq=torch.round(xr/xs).clamp(-127,127).to(torch.int8)
y=(xq.float()@wq.float().T)*xs*sws.reshape(1,-1)
yb=y.to(torch.bfloat16).float()
def rmsrope(v):
    v=v.clone().reshape(64,3*56,128)
    for hd,nw in ((0,qn),(1,kn)):
        seg=v[:,hd*56:(hd+1)*56,:]
        rstd=(seg.pow(2).mean(-1,keepdim=True)+1e-5).rsqrt()
        seg=seg*rstd*nw
        x0=seg[...,:48]; x1=seg[...,48:96]
        c=cos[:,None,:]; s=sin[:,None,:]
        seg=torch.cat([x0*c-x1*s, x0*s+x1*c, seg[...,96:]],dim=-1)
        v[:,hd*56:(hd+1)*56,:]=seg
    return v.reshape(64,21504)
ref=rmsrope(yb)
print("our qkv-rope vs exact-int8-emulation-with-bf16-boundary relL2:", ((qkv-ref).norm()/ref.norm()).item(), "maxabs", (qkv-ref).abs().max().item())
