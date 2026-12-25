import sys, io, zipfile, numpy as np
sys.path.insert(0,"/home/imbelliz/h3-intel/vendor/ComfyUI")
import torch
torch.set_grad_enabled(False)
import comfy.sd, comfy.samplers, comfy.nested_tensor
from comfy_extras.nodes_custom_sampler import Guider_Basic
CKPT="/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors"
g="/tmp/xuan-xpu-p49_out/gold_t2va/"
xv=torch.from_numpy(np.load(g+"init_video.npy")); xa=torch.from_numpy(np.load(g+"init_audio.npy"))
z=zipfile.ZipFile("/tmp/xuan-xpu-p49_out/gold.npz"); hid=np.load(io.BytesIO(z.read("hidden_f32.npy"))).reshape(-1,5120).astype(np.float32)
S=7; cond=torch.from_numpy(hid).unsqueeze(0); tags=torch.ones(S,dtype=torch.int64)
mp=comfy.sd.load_diffusion_model(CKPT, model_options={"dtype": torch.bfloat16})
dm=mp.model.diffusion_model
seen={}
def hk_mod(m,a,o):
    seen['mod']=[t.detach().float().cpu().clone() for t in o]
def hk_n1(m,a,o): seen['norm1']=o.detach().float().cpu().clone()
def hk_attn_pre(m,a,k): 
    xx=(k.get("x") if isinstance(k,dict) else None) or (a[0] if a else None); seen['attn_in']=xx.detach().float().cpu().clone()
blk=dm.blocks[0]
blk.adaln_proj.register_forward_hook(hk_mod)
blk.norm1.register_forward_hook(hk_n1)
blk.attn.register_forward_pre_hook(hk_attn_pre, with_kwargs=True)
orig=dm._embed_and_pack
def he(*a,**k):
    h=orig(*a,**k); seen['packed_h']=h.detach().float().cpu().clone(); return h
dm._embed_and_pack=he
guider=Guider_Basic(mp); guider.set_conds([[cond,{"minimax_token_tags":tags}]])
sampler=comfy.samplers.sampler_object("euler"); sigmas=torch.tensor([1.0,0.0],dtype=torch.float32)
noise=comfy.nested_tensor.NestedTensor((xv,xa))
latent={"samples": comfy.nested_tensor.NestedTensor((torch.zeros_like(xv),torch.zeros_like(xa)))}
guider.sample(noise, latent["samples"], sampler, sigmas, seed=42)
np.save("/tmp/p50_goldk_packed_h.npy", seen['packed_h'].numpy())
np.save("/tmp/p50_goldk_norm1.npy", seen['norm1'].numpy())
np.save("/tmp/p50_goldk_attn_in.npy", seen['attn_in'].numpy())
for i,t in enumerate(seen['mod']): np.save("/tmp/p50_goldk_mod%d.npy"%i, t.numpy())
print("saved; mod shapes", [tuple(t.shape) for t in seen['mod']], "mod means", [ [round(float(r.mean()),4) for r in t] for t in seen['mod']])
