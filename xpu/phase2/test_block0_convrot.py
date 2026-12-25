import torch, numpy as np, subprocess, os, sys
out="/tmp/xuan-xpu-p2/real"
hh=torch.tensor([[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]],dtype=torch.float32); H=hh
while H.shape[0]<256: H=torch.kron(H,hh)
Hn=H/16.0
# Verify ConvRot weight rotation in our own convention: W_rot = W @ H^T (== W@H since H symmetric orthogonal), quantise rowwise -> int8 + scale
def q_rot_weights(W):
    Wr=(W.reshape(W.shape[0],-1,256)@Hn.T).reshape(W.shape)
    s=Wr.abs().amax(1,keepdim=True)/127.0
    q=torch.round(Wr/s).clamp(-127,127).to(torch.int8)
    return q, s.reshape(-1)
# block0 mlp weights (unrotated int8 already quantised in checkpoint): dequantise to fp32 then rotate+quantise ourselves
def rd(n,dt): return torch.frombuffer(bytearray(open(f"{out}/{n}","rb").read()),dtype=dt)
w1=rd("b0_fc1.i8",torch.int8).reshape(28672,5376).float()*rd("b0_fc1_ws.f32",torch.float32).reshape(-1,1)
w2=rd("b0_fc2.i8",torch.int8).reshape(5376,14336).float()*rd("b0_fc2_ws.f32",torch.float32).reshape(-1,1)
q1,s1=q_rot_weights(w1); q2,s2=q_rot_weights(w2)
q1.contiguous().numpy().tofile(f"{out}/b0_fc1_rot.i8"); s1.contiguous().numpy().tofile(f"{out}/b0_fc1_rot_ws.f32")
q2.contiguous().numpy().tofile(f"{out}/b0_fc2_rot.i8"); s2.contiguous().numpy().tofile(f"{out}/b0_fc2_rot_ws.f32")
x=rd("b0_x.bf16",torch.uint16).view(torch.bfloat16).reshape(64,5376)
print("weights rotated+quantised; x shape", x.shape)
# reference fp32 MLP
W1=w1; W2=w2
y=x.float()@W1.T; g,u=y.chunk(2,dim=1); sw=torch.nn.functional.silu(g)*u; z=sw@W2.T
z.contiguous().numpy().tofile(f"{out}/b0_ref_mlp.f32")
print("ref is fp32 of original dequantised weights; relL2 of quantised path will be computed in C++ harness")
