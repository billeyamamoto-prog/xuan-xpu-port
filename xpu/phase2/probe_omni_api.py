import torch, math
import omni_xpu_kernel
from omni_xpu_kernel import int8 as I8
print("omni", omni_xpu_kernel.__version__)
dev="xpu"
torch.manual_seed(0)
M,K,N=16,1024,256
# fake rotated int8 weights: random i8 with per-col scale
wq=torch.randint(-127,128,(N,K),dtype=torch.int8,device=dev)
ws=torch.rand(N,1,device=dev,dtype=torch.float32)*0.01+0.001
x=(torch.randn(M,K,device=dev,dtype=torch.bfloat16))
# fp32 reference of the *rotated* linear: x @ (wq*ws)^T is NOT what convrot would be; test omni convrot=True
out_c=I8.int8_linear(x, wq, ws, bias=None, out_dtype=torch.bfloat16, convrot=True, convrot_groupsize=256)
out_0=I8.int8_linear(x, wq, ws, bias=None, out_dtype=torch.bfloat16, convrot=False, convrot_groupsize=256)
print("convrot vs noconvrot relL2", ((out_c.float()-out_0.float()).norm()/out_0.float().norm()).item())
# reference: rotate x with H then quantise rowwise then matmul exact
from omni_xpu_kernel.int8._reference import _build_hadamard, _rotate_activation
h=_build_hadamard(256, device=dev, dtype=torch.float32)
xr=_rotate_activation(x.float(), h, 256)
xs=xr.abs().amax(dim=1,keepdim=True)/127.0
xq=torch.clamp(torch.round(xr/xs),-127,127).to(torch.int8)
acc=(xq.to(torch.int32).float() @ wq.to(torch.int32).float().T).float()
ref=acc*xs*ws.reshape(1,-1)
print("convrot vs ref(H-rotated exact) relL2", ((out_c.float()-ref).norm()/ref.norm()).item())
# without activation rotation
xs0=x.float().abs().amax(dim=1,keepdim=True)/127.0
xq0=torch.clamp(torch.round(x.float()/xs0),-127,127).to(torch.int8)
ref0=(xq0.float() @ wq.float().T)*xs0*ws.reshape(1,-1)
print("noconvrot vs ref(no rot) relL2", ((out_0.float()-ref0).norm()/ref0.norm()).item())
