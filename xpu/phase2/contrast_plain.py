import torch
out="/tmp/xuan-xpu-p2/real"
def rd(n,dt): return torch.frombuffer(bytearray(open(f"{out}/{n}","rb").read()),dtype=dt)
w1=rd("b0_fc1.i8",torch.int8).reshape(28672,5376).float()*rd("b0_fc1_ws.f32",torch.float32).reshape(-1,1)
w2=rd("b0_fc2.i8",torch.int8).reshape(5376,14336).float()*rd("b0_fc2_ws.f32",torch.float32).reshape(-1,1)
x=rd("b0_x.bf16",torch.uint16).view(torch.bfloat16).reshape(64,5376).float()
z=rd("b0_ref_mlp.f32",torch.float32).reshape(64,5376)
# plain rowwise quant path (no rotation) for contrast
def qrow(t):
    s=t.abs().amax(1,keepdim=True)/127.0
    return torch.round(t/s).clamp(-127,127), s
xq,sx=qrow(x); y=(xq@w1.T)*sx; g,u=y.chunk(2,dim=1); sw=torch.nn.functional.silu(g)*u
sq,ss=qrow(sw); zq=(sq@w2.T)*ss
print("plain rowwise no-rot vs fp32 relL2:", ((zq-z).norm()/z.norm()).item())
print("ConvRot (our C++ path) vs fp32 relL2: 2.3585e-02 (from block0-mlp log)")
