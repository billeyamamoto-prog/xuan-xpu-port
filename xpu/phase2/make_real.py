import torch, struct, json, os, sys
torch.manual_seed(0)
out="/tmp/xuan-xpu-p2/real"; os.makedirs(out, exist_ok=True)
p="/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors"
import numpy as np
with open(p,"rb") as f:
    n=struct.unpack("<Q", f.read(8))[0]
    hdr=json.loads(f.read(n)); base=8+n
# pick block 0 qkv + fc1; read raw bytes directly
def read_tensor(name):
    h=hdr[name]; o=h["data_offsets"]
    with open(p,"rb") as f:
        f.seek(base+o[0]); b=f.read(o[1]-o[0])
    if h["dtype"]=="I8": return torch.frombuffer(bytearray(b), dtype=torch.int8).reshape(h["shape"])
    if h["dtype"]=="F32": return torch.frombuffer(bytearray(b), dtype=torch.float32).reshape(h["shape"])
    raise SystemExit(h["dtype"])
wq=read_tensor("blocks.0.attn.qkv_proj.weight")
ws=read_tensor("blocks.0.attn.qkv_proj.weight_scale").reshape(-1)
print("qkv", wq.shape, wq.dtype, ws.shape, "wq absmax", wq.abs().max().item(), "ws range", ws.min().item(), ws.max().item())
wq[:1024].contiguous().numpy().tofile(f"{out}/qkv_wq_1024.i8")
ws[:21504].float().contiguous().numpy().tofile(f"{out}/qkv_ws.f32")
# full weight for S=1024 qkv
wq.contiguous().numpy().tofile(f"{out}/qkv_wq.i8")
# activations: bf16 random (mean 0, std 0.5) -> bf16 raw uint16
x=(torch.randn(1024,5376)*0.5).to(torch.bfloat16)
x.view(torch.uint16).contiguous().numpy().tofile(f"{out}/x_1024_5376.bf16")
# reference for linear: dequant W * x^T via torch float (CPU) on a slice of N=512 for speed
xr=x[:16].float()
W=wq[:512].float()*ws[:512].unsqueeze(1)
ref=xr@W.T
ref.contiguous().numpy().tofile(f"{out}/ref_16x512_qkv.f32")
print("ref absmax", ref.abs().max().item())
