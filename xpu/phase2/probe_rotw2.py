import torch
from omni_xpu_kernel import int8 as I8
torch.manual_seed(0)
N, K = 8, 256
W = (torch.randn(N, K) * 0.5).to(torch.bfloat16).to("xpu")
wq, ws = I8.quantize_int8_convrot_weight(W, group_size=256)
dq = I8.dequantize_int8_convrot_weight(wq, ws, group_size=256).cpu().float()
Wf = W.float().cpu()
hh = torch.tensor([[1, 1, 1, -1], [1, 1, -1, 1], [1, -1, 1, 1], [-1, 1, 1, 1]], dtype=torch.float32)
H = hh
while H.shape[0] < 256:
    H = torch.kron(H, hh)
Hn = H / 16.0
rot = (Wf.reshape(N, -1, 256) @ Hn.T).reshape(N, K)
print("dq vs W:", ((dq - Wf).norm() / Wf.norm()).item())
print("dq vs W@H^T:", ((dq - rot).norm() / rot.norm()).item())
print("dq@H vs W:", (((dq.reshape(N, -1, 256) @ Hn).reshape(N, K) - Wf).norm() / Wf.norm()).item())
x = (torch.randn(16, K) * 0.5).to(torch.bfloat16).to("xpu")
o = I8.int8_linear(x, wq, ws, bias=None, out_dtype=torch.bfloat16, convrot=True, convrot_groupsize=256).float().cpu()
ref = x.float().cpu() @ Wf.T
print("omni convrot pipeline vs fp32:", ((o - ref).norm() / ref.norm()).item())
# emulated: non-rotated quant of x @ dq (unrotated dequantised) = "plain"
xs = x.float().cpu().abs().amax(1, keepdim=True) / 127.0
xq = torch.round(x.float().cpu() / xs).clamp(-127, 127)
em = (xq @ dq.T) * xs
print("emulated plain (quant x @ dq) vs omni convrot:", ((o - em).norm() / em.norm()).item())
# emulated: rotated x with wq (wq is rotated!)
xr = (x.float().cpu().reshape(16, -1, 256) @ Hn).reshape(16, K)
xs = xr.abs().amax(1, keepdim=True) / 127.0
xq = torch.round(xr / xs).clamp(-127, 127)
em2 = (xq @ wq.float().cpu().T) * xs * ws.float().cpu().reshape(1, -1)
print("emulated rotated-x @ wq vs omni convrot:", ((o - em2).norm() / em2.norm()).item())
print("em2 vs fp32:", ((em2 - ref).norm() / ref.norm()).item())
