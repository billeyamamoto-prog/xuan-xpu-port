import torch, struct, json, os
out="/tmp/xuan-xpu-p2/real"; os.makedirs(out, exist_ok=True)
p="/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors"
with open(p,"rb") as f:
    n=struct.unpack("<Q", f.read(8))[0]
    hdr=json.loads(f.read(n)); base=8+n
def read(name):
    h=hdr[name]; o=h["data_offsets"]
    with open(p,"rb") as f:
        f.seek(base+o[0]); b=f.read(o[1]-o[0])
    if h["dtype"]=="I8": return torch.frombuffer(bytearray(b), dtype=torch.int8).reshape(h["shape"])
    if h["dtype"]=="F32": return torch.frombuffer(bytearray(b), dtype=torch.float32).reshape(h["shape"])
    raise SystemExit(h["dtype"])
torch.manual_seed(7)
S=64; H=5376
# activation x bf16
x=(torch.randn(S,H)*0.7).to(torch.bfloat16)
x.view(torch.uint16).contiguous().numpy().tofile(f"{out}/b0_x.bf16")
# block0 mlp weights (i8, unrotated) + scales
for nm in ("fc1","fc2"):
    wq=read(f"blocks.0.mlp.{nm}.weight"); ws=read(f"blocks.0.mlp.{nm}.weight_scale").reshape(-1)
    wq.contiguous().numpy().tofile(f"{out}/b0_{nm}.i8"); ws.float().contiguous().numpy().tofile(f"{out}/b0_{nm}_ws.f32")
    print(nm, wq.shape, ws.shape)
# reference: fp32 MLP path with dequantised weights: fc1: y=x@W1^T [S,2*14336]; swiglu= silu(gate)*up; fc2: z = sw*W2^T
w1=read("blocks.0.mlp.fc1.weight").float(); s1=read("blocks.0.mlp.fc1.weight_scale").reshape(-1).float()
w2=read("blocks.0.mlp.fc2.weight").float(); s2=read("blocks.0.mlp.fc2.weight_scale").reshape(-1).float()
W1=w1*s1.unsqueeze(1); W2=w2*s2.unsqueeze(1)
y=x.float()@W1.T
g,u=y.chunk(2,dim=1)
sw=torch.nn.functional.silu(g)*u
z=sw@W2.T
z.contiguous().numpy().tofile(f"{out}/b0_ref_mlp.f32")
print("ref mlp absmax", z.abs().max().item())
# also the non-convrot quant reference path for comparison (q rowwise no rotation)
xs=x.float().abs().amax(1,keepdim=True)/127.0
xq=torch.round(x.float()/xs).clamp(-127,127)
rq=((xq@W1.T)*xs)
gq,uq=rq.chunk(2,dim=1); swq=torch.nn.functional.silu(gq)*uq
xs2=swq.abs().amax(1,keepdim=True)/127.0
q2=torch.round(swq/xs2).clamp(-127,127)
refq=((q2@W2.T)*xs2)
print("simple rowwise quant (no rot) vs fp32 relL2", ((refq-z).norm()/z.norm()).item())
