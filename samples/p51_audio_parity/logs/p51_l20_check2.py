import sys, io, zipfile, numpy as np, torch, struct, json
sys.path.insert(0, "/home/imbelliz/h3-intel/vendor/ComfyUI")
torch.set_grad_enabled(False)
import comfy.sd, comfy.samplers, comfy.nested_tensor
from comfy_extras.nodes_custom_sampler import Guider_Basic
CKPT = "/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors"
g = "/tmp/xuan-xpu-p49_out/gold_t2va/"
xv = torch.from_numpy(np.load(g + "init_video.npy")); xa = torch.from_numpy(np.load(g + "init_audio.npy"))
z = zipfile.ZipFile("/tmp/xuan-xpu-p49_out/gold.npz"); hid = np.load(io.BytesIO(z.read("hidden_f32.npy"))).reshape(-1, 5120).astype(np.float32)
cond = torch.from_numpy(hid).unsqueeze(0); tags = torch.ones(7, dtype=torch.int64)
mp = comfy.sd.load_diffusion_model(CKPT, model_options={"dtype": torch.bfloat16}); dm = mp.model.diffusion_model
L = 20; blk = dm.blocks[L]
cap = {}
def pre(m, a):
    cap["x20"] = a[0].detach().float().cpu().numpy(); cap["mod_segments"] = a[2]
blk.register_forward_pre_hook(pre)
blk.attn.register_forward_pre_hook(lambda m, a: cap.__setitem__("attn_in", a[0].detach().float().cpu().numpy()))
blk.norm1.register_forward_hook(lambda m, a, o: cap.__setitem__("norm1_obj", o))
guider = Guider_Basic(mp); guider.set_conds([[cond, {"minimax_token_tags": tags}]])
sampler = comfy.samplers.sampler_object("euler"); sigmas = torch.tensor([1.0, 0.0], dtype=torch.float32)
noise = comfy.nested_tensor.NestedTensor((xv, xa))
latent = {"samples": comfy.nested_tensor.NestedTensor((torch.zeros_like(xv), torch.zeros_like(xa)))}
guider.sample(noise, latent["samples"], sampler, sigmas, seed=42)
np.save("/tmp/xuan-xpu-p51_tmp/golddump2/l20_x_fresh.npy", cap["x20"])
np.save("/tmp/xuan-xpu-p51_tmp/golddump2/l20_attn_in_fresh.npy", cap["attn_in"])
n1 = np.load("/tmp/xuan-xpu-p51_tmp/golddump2/l20_norm1.npy"); ai = np.load("/tmp/xuan-xpu-p51_tmp/golddump2/l20_attn_in.npy")
print("x20 fresh == saved in_blk20:", np.array_equal(cap["x20"], np.load("/tmp/xuan-xpu-p51_tmp/golddump/xp_gold_in_blk20.npy")))
print("attn_in fresh == saved:", np.array_equal(cap["attn_in"], ai))
# now compute gold norm1 = torch rms_norm on bf16 x with weight
x = torch.from_numpy(cap["x20"]).to(torch.bfloat16)
w = dm.blocks[L].norm1.weight.detach().float().cpu()
nw = (cap["x20"].astype(np.float32) * (1.0/np.sqrt((cap["x20"]**2).mean(axis=1)+1e-5))[:,None] * w.numpy()[None,:])
print("nw float vs attn_in rel:", float(np.sqrt(((nw-ai)**2).sum()/(ai**2).sum())))
print("x20 rms per region: audio %.1f video %.1f text %.1f" % (np.sqrt((cap["x20"][7:17]**2).mean()), np.sqrt((cap["x20"][17:37]**2).mean()), np.sqrt((cap["x20"][0:7]**2).mean())))
# check the norm1 module eps/format: is it torch RMSNorm with weight in bf16? print dtype of weight
print("norm1 weight dtype", dm.blocks[L].norm1.weight.dtype, "eps", dm.blocks[L].norm1.eps)
