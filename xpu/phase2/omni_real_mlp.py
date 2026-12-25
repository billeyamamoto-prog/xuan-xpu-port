import torch
from omni_xpu_kernel import int8 as I8
out="/tmp/xuan-xpu-p2/real"
def rd(n,dt): return torch.frombuffer(bytearray(open(f"{out}/{n}","rb").read()),dtype=dt)
x=rd("b0_x.bf16",torch.uint16).view(torch.bfloat16).reshape(64,5376).to("xpu")
z=rd("b0_ref_mlp.f32",torch.float32).reshape(64,5376)
# omni convrot linear with weights treated as convrot-stored: use quantised weights (rotated ones from our dump)
w1q=rd("b0_fc1_rot.i8",torch.int8).reshape(28672,5376).to("xpu"); w1s=rd("b0_fc1_rot_ws.f32",torch.float32).reshape(-1,1).to("xpu")
w2q=rd("b0_fc2_rot.i8",torch.int8).reshape(5376,14336).to("xpu"); w2s=rd("b0_fc2_rot_ws.f32",torch.float32).reshape(-1,1).to("xpu")
y=I8.int8_linear(x,w1q,w1s,bias=None,out_dtype=torch.bfloat16,convrot=True,convrot_groupsize=256).float()
g,u=y.chunk(2,dim=1); sw=(torch.nn.functional.silu(g)*u).to(torch.bfloat16)
z2=I8.int8_linear(sw,w2q,w2s,bias=None,out_dtype=torch.bfloat16,convrot=True,convrot_groupsize=256).float().cpu()
print("omni convrot MLP path vs fp32 ref relL2:", ((z2-z).norm()/z.norm()).item())
print("our C++ path vs fp32 relL2: 2.3585e-02")
