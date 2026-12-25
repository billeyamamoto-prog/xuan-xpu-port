import torch
out="/tmp/xuan-xpu-p2/real"
def rd(n,dt): return torch.frombuffer(bytearray(open(f"{out}/{n}","rb").read()),dtype=dt)
qkv=rd("b0_qkv_rope.bf16",torch.uint16).view(torch.bfloat16).reshape(64,21504).float()
# split q,k,v; torch SDPA reference (dense, causal=False) on CPU float32
q,k,v=qkv.split(56*128,dim=1)
q=q.reshape(64,56,128).transpose(0,1).unsqueeze(0)
k=k.reshape(64,56,128).transpose(0,1).unsqueeze(0)
v=v.reshape(64,56,128).transpose(0,1).unsqueeze(0)
o=torch.nn.functional.scaled_dot_product_attention(q,k,v)
o=o.squeeze(0).transpose(0,1).reshape(64,56*128)
o.contiguous().numpy().tofile(f"{out}/b0_attn_ref.f32")
# compare to fp32-original attention output
wq=rd("b0_wqkv_rot.i8",torch.int8).reshape(21504,5376).float()*rd("b0_wqkv_rot_ws.f32",torch.float32).reshape(-1,1)
hh=torch.tensor([[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]],dtype=torch.float32); H=hh
while H.shape[0]<256: H=torch.kron(H,hh)
W=(wq.reshape(21504,-1,256)@(H/16.0)).reshape(21504,5376)
