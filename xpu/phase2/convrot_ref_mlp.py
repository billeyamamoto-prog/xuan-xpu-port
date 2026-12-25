import torch
out="/tmp/xuan-xpu-p2/real"
def rd(n,dt): return torch.frombuffer(bytearray(open(f"{out}/{n}","rb").read()),dtype=dt)
hh=torch.tensor([[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]],dtype=torch.float32); H=hh
while H.shape[0]<256: H=torch.kron(H,hh)
Hn=H/16.0
x=rd("b0_x.bf16",torch.uint16).view(torch.bfloat16).reshape(64,5376).float()
z=rd("b0_ref_mlp.f32",torch.float32).reshape(64,5376)
w1=rd("b0_fc1.i8",torch.int8).reshape(28672,5376).float()*rd("b0_fc1_ws.f32",torch.float32).reshape(-1,1)
w2=rd("b0_fc2.i8",torch.int8).reshape(5376,14336).float()*rd("b0_fc2_ws.f32",torch.float32).reshape(-1,1)
# emulate exact: rotate x, quant to int8; rotate W in the same basis (W@H) and quantise again? our C++ used pre-rotated+quantised W (b0_fc*_rot.i8)
q1=rd("b0_fc1_rot.i8",torch.int8).reshape(28672,5376)
s1=rd("b0_fc1_rot_ws.f32",torch.float32).reshape(-1,1)
q2=rd("b0_fc2_rot.i8",torch.int8).reshape(5376,14336)
s2=rd("b0_fc2_rot_ws.f32",torch.float32).reshape(-1,1)
xr=(x.reshape(64,-1,256)@Hn).reshape(64,5376); xs=xr.abs().amax(1,keepdim=True)/127.0
xq=torch.round(xr/xs).clamp(-127,127)
y=(xq@q1.float().T)*xs*s1.reshape(1,-1)
# swiglu from bf16-rounded fc1 output
yb=y.to(torch.bfloat16).float(); g,u=yb.chunk(2,dim=1); sw=torch.nn.functional.silu(g)*u
swb=sw.to(torch.bfloat16).float()
sr=(swb.reshape(64,-1,256)@Hn).reshape(64,14336); ss=sr.abs().amax(1,keepdim=True)/127.0
sq=torch.round(sr/ss).clamp(-127,127)
zq=(sq@q2.float().T)*ss*s2.reshape(1,-1)
zb=zq.to(torch.bfloat16).float()
print("torch emulation of our ConvRot MLP vs fp32 ref relL2:", ((zb-z).norm()/z.norm()).item())
# fc1 only vs fp32 fc1 ref:
yref=x@(w1).T
print("fc1 convrot vs fp32 relL2:", ((y-yref).norm()/yref.norm()).item())
