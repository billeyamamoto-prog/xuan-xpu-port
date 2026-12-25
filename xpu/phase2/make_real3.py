import torch, struct, json, os
out="/tmp/xuan-xpu-p2/real"
p="/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors"
with open(p,"rb") as f:
    n=struct.unpack("<Q", f.read(8))[0]; hdr=json.loads(f.read(n)); base=8+n
def read(name):
    h=hdr[name]; o=h["data_offsets"]
    with open(p,"rb") as f:
        f.seek(base+o[0]); b=f.read(o[1]-o[0])
    if h["dtype"]=="I8": return torch.frombuffer(bytearray(b), dtype=torch.int8).reshape(h["shape"])
    if h["dtype"]=="F32": return torch.frombuffer(bytearray(b), dtype=torch.float32).reshape(h["shape"])
    return torch.frombuffer(bytearray(b), dtype=torch.uint16)
def rd(n,dt): return torch.frombuffer(bytearray(open(f"{out}/{n}","rb").read()),dtype=dt)
hh=torch.tensor([[1,1,1,-1],[1,1,-1,1],[1,-1,1,1],[-1,1,1,1]],dtype=torch.float32); H=hh
while H.shape[0]<256: H=torch.kron(H,hh)
Hn=H/16.0
def q_rot_weights(W):
    Wr=(W.reshape(W.shape[0],-1,256)@Hn.T).reshape(W.shape)
    s=Wr.abs().amax(1,keepdim=True)/127.0
    q=torch.round(Wr/s).clamp(-127,127).to(torch.int8)
    return q, s.reshape(-1)
# out_proj weights rotated
wo=read("blocks.0.attn.out_proj.weight").float()*read("blocks.0.attn.out_proj.weight_scale").reshape(-1,1)
qo,so=q_rot_weights(wo)
qo.contiguous().numpy().tofile(f"{out}/b0_wo_rot.i8"); so.contiguous().numpy().tofile(f"{out}/b0_wo_rot_ws.f32")
# qkv weights rotated (from raw unrotated dequant)
wq=read("blocks.0.attn.qkv_proj.weight").float()*read("blocks.0.attn.qkv_proj.weight_scale").reshape(-1,1)
qq,sq=q_rot_weights(wq)
qq.contiguous().numpy().tofile(f"{out}/b0_wqkv_rot.i8"); sq.contiguous().numpy().tofile(f"{out}/b0_wqkv_rot_ws.f32")
# q_norm/k_norm bf16, rope inv_freq f32, norm1 weight bf16
read("blocks.0.attn.q_norm.weight").numpy().tofile(f"{out}/b0_qnorm.bf16")
read("blocks.0.attn.k_norm.weight").numpy().tofile(f"{out}/b0_knorm.bf16")
read("blocks.0.norm1.weight").numpy().tofile(f"{out}/b0_norm1.bf16")
inv=read("rope.inv_freq").float()
# rope freqs: cos/sin [S, 48] using inv_freq[16]? rot_dim = 16*6=96 -> half_rot=48. Check xuan formula: likely freq = pos * inv_freq repeated/interleaved
print("inv", inv.shape, inv[:4])
# construct rope freqs: rot_dim=96 -> half 48. Probably inv_freq repeated 3x (16*3=48)
pos=torch.arange(64).float()
freq=pos[:,None]*inv[None,:]  # [64,16]
freq3=freq.repeat(1,3)  # [64,48]
cos=torch.cos(freq3).float(); sin=torch.sin(freq3).float()
cos.contiguous().numpy().tofile(f"{out}/b0_cos.f32"); sin.contiguous().numpy().tofile(f"{out}/b0_sin.f32")
