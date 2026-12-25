import torch
out="/tmp/xuan-xpu-p2/real"
def rd(n,dt): return torch.frombuffer(bytearray(open(f"{out}/{n}","rb").read()),dtype=dt)
x=rd("b0_x.bf16",torch.uint16).view(torch.bfloat16).reshape(64,5376).float()
attn=rd("b0_attn_ref.f32",torch.float32).reshape(64,7168)
wq=rd("b0_wo_rot.i8",torch.int8).reshape(5376,7168).float()*rd("b0_wo_rot_ws.f32",torch.float32).reshape(-1,1)
hh=torch.tensor([[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]],dtype=torch.float32); H=hh
while H.shape[0]<256: H=torch.kron(H,hh)
W=(wq.reshape(5376,-1,256)@(H/16.0)).reshape(5376,7168)
ref=x+attn.to(torch.bfloat16).float()@W.T   # fp32 reference: bf16 attn? model would use bf16 attn output
got=rd("b0_x_after_attn.bf16",torch.uint16).view(torch.bfloat16).reshape(64,5376).float()
print("attn_out+residual (gate=1) vs fp32 relL2:", ((got-ref).norm()/ref.norm()).item())
print("x magnitude:", x.norm().item(), "ref magnitude:", ref.norm().item())
