# CPU-only torch reference of the encoder forward (scalar semantics), for validating the
# C++ host harness.  Runs on CPU (no xpu calls).
import json, struct, sys, math, time
import torch, torch.nn.functional as F

p="/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/vae/minimax_h3_video_vae_fp16.safetensors"
T,H,W = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])

f=open(p,"rb"); n=struct.unpack("<Q",f.read(8))[0]; h=json.loads(f.read(n))
base=8+n
w={}
for k,v in h.items():
    if k=="__metadata__": continue
    s,e=v["shape"], v["data_offsets"]
    if not k.startswith("encoder") and not k.startswith("quant") and k not in ("latents_mean","latents_std"): continue
    dt = torch.float16 if v["dtype"].startswith("F16") else torch.float32
    t = torch.frombuffer(bytearray(f.read(e[1]-e[0])), dtype=torch.uint8) if False else None
f.seek(base)
def get(k):
    v=h[k]; s,e=v["data_offsets"]
    f.seek(base+s)
    raw=f.read(e-s)
    dt = torch.float16 if v["dtype"].startswith("F16") else torch.float32
    return torch.frombuffer(raw, dtype=dt).reshape(v["shape"]).float().clone()

def reflect_coord(i, L):
    if L<=1: return 0
    per=2*(L-1); i%=per
    if i<0: i+=per
    if i>=L: i=per-i
    return i

def conv3d(x, wk, bk, st, front, pt, pb, pl, pr):
    if isinstance(st,int): st=(st,st,st)
    st_t,st_h,st_w=st
    # x [C,T,H,W]; causal front zeros (front), reflect spatial
    wgt=get(wk); b=torch.zeros(wgt.shape[0]) if bk is None or bk not in h else get(bk)
    C,Tt,Hh,Ww=x.shape
    xp=torch.zeros((C,front+Tt,Hh+pt+pb,Ww+pl+pr),dtype=torch.float32)
    ys=torch.tensor([reflect_coord(i-pt,Hh) for i in range(Hh+pt+pb)])
    xs=torch.tensor([reflect_coord(i-pl,Ww) for i in range(Ww+pl+pr)])
    xp[:,front:front+Tt]=x[:,:,ys][:,:,:,xs]
    # valid conv with stride: unfold via F.conv3d
    kt,kh,kw=wgt.shape[2],wgt.shape[3],wgt.shape[4]
    ot=(Tt+front-kt)//st_t+1; oh=(Hh+pt+pb-kh)//st_h+1; ow=(Ww+pl+pr-kw)//st_w+1
    out=torch.zeros((wgt.shape[0],ot,oh,ow))
    # use F.conv3d on padded input with stride: valid conv == stride on padded
    y=F.conv3d(xp.unsqueeze(0), wgt, bias=b, stride=(st_t,st_h,st_w), padding=0)[0]
    return y

def gn_silu(x, wk, bk):
    C,Tt,Hh,Ww=x.shape
    g=32; cpg=C//g
    gamma=get(wk); beta=get(bk)
    xg=x.reshape(g,cpg,Tt*Hh*Ww)  # group over C
    mean=xg.mean(dim=(1,2),keepdim=False)
    # per (group) over cpg*hw, per t? temporal-isolated: per (t,group)
    x2=x.reshape(C,Tt,Hh*Ww)
    for t in range(Tt):
        pass
    # do per (t, group)
    out=torch.zeros_like(x)
    for t in range(Tt):
        xt=x[:,t]  # [C,hw]
        xr=xt.reshape(g,cpg,Hh*Ww)
        m=xr.mean(dim=(1,2),keepdim=True)
        v=xr.var(dim=(1,2),unbiased=False,keepdim=True)
        xn=(xt.reshape(g,cpg,Hh*Ww)-m)/torch.sqrt(v+1e-6)
        xn=xn.reshape(C,Hh*Ww)
        y=xn*gamma[:,None]+beta[:,None]
        out[:,t]=y.reshape(C,Hh,Ww)
    return out*torch.sigmoid(out)

def read_f32(v):
    return v

torch.manual_seed(0)
idx=torch.arange(3*T*H*W, dtype=torch.float64)
rr=((idx*7+1)%101)/101.0
x=(-2.0+4.0*rr).float().reshape(3,T,H,W)

t0=time.time()
y=conv3d(x,"encoder.conv_in.weight","encoder.conv_in.bias",1,2,1,1,1,1)
print("conv_in",tuple(y.shape), float(y.abs().max()))
cur=y; cur_c=128
for lv in range(6):
    maxb={0:1,1:1,2:2,3:3,4:3,5:1}[lv]
    for bi in range(maxb+1):
        bp=f"encoder.down.{lv}.block.{bi}"
        if f"{bp}.conv1.weight" not in h:
            continue
        kt=h[bp+".conv1.weight"]["shape"][2]; sp=h[bp+".conv1.weight"]["shape"][3]//2
        h1=gn_silu(cur,bp+".norm1.weight",bp+".norm1.bias")
        h2=conv3d(h1,bp+".conv1.weight",bp+".conv1.bias",1,kt-1,sp,sp,sp,sp)
        out_c=h2.shape[0]
        if f"{bp}.nin_shortcut.weight" in h:
            kts=h[bp+".nin_shortcut.weight"]["shape"][2]
            sc=conv3d(cur,bp+".nin_shortcut.weight",bp+".nin_shortcut.bias",1,kts-1,0,0,0,0)
        else:
            sc=cur
        h3=gn_silu(h2,bp+".norm2.weight",bp+".norm2.bias")
        kt2=h[bp+".conv2.weight"]["shape"][2]
        h4=conv3d(h3,bp+".conv2.weight",bp+".conv2.bias",1,kt2-1,kt2//2,kt2//2,kt2//2,kt2//2)
        cur=h4+sc; cur_c=out_c
        print(f"  {bp} out {tuple(cur.shape)} absmax {float(cur.abs().max()):.4f}")
    dp=f"encoder.down.{lv}.downsample.conv.weight"
    if dp in h:
        kt=h[dp]["shape"][2]
        st_t=2 if lv in (1,2) else 1
        st_s=2 if lv in (0,1,2,3) else 1
        cur=conv3d(cur,dp,f"encoder.down.{lv}.downsample.conv.bias",(st_t,st_s,st_s),kt-1,0,1,0,1)
        print(f"  downsample lv{lv} out {tuple(cur.shape)} absmax {float(cur.abs().max()):.4f}")
h1=gn_silu(cur,"encoder.norm_out.weight","encoder.norm_out.bias")
cur=conv3d(h1,"encoder.conv_out.weight","encoder.conv_out.bias",1,2,1,1,1,1)
print("conv_out",tuple(cur.shape), float(cur.abs().max()))
cur=conv3d(cur,"quant_conv.weight","quant_conv.bias",1,0,0,0,0,0)
print("quant",tuple(cur.shape),"absmax",float(cur.abs().max()), "mean_half_absmax", float(cur[:24].abs().max()))
if len(sys.argv)>4:
    import json as J
    J.dump({"out":list(cur.shape),"values":cur.flatten().tolist()}, open(sys.argv[4],"w"))
print("torch oracle done in", time.time()-t0)
