import sys, io, zipfile, numpy as np, torch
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
cap = {}
def pre(m, a, k):
    img = k["img"] if (isinstance(k, dict) and "img" in k) else (a[0] if a else None)
    cap["img"] = img.detach().float().cpu().numpy()
    cap["a0"] = a[0].detach().float().cpu().numpy() if a else None
    cap["k"] = list(k.keys())
def post(m, a, k, out):
    cap["post"] = out.detach().float().cpu().numpy()
dm.blocks[20].register_forward_pre_hook(pre, with_kwargs=True)
dm.blocks[20].register_forward_hook(post, with_kwargs=True)
guider = Guider_Basic(mp); guider.set_conds([[cond, {"minimax_token_tags": tags}]])
sampler = comfy.samplers.sampler_object("euler"); sigmas = torch.tensor([1.0, 0.0], dtype=torch.float32)
noise = comfy.nested_tensor.NestedTensor((xv, xa))
latent = {"samples": comfy.nested_tensor.NestedTensor((torch.zeros_like(xv), torch.zeros_like(xa)))}
guider.sample(noise, latent["samples"], sampler, sigmas, seed=42)
s = np.load("/tmp/xuan-xpu-p51_tmp/golddump/xp_gold_in_blk20.npy")
print("k keys", cap["k"])
print("img==saved", np.array_equal(cap["img"], s), "a0==saved", np.array_equal(cap["a0"], s), "img rms %.3f a0 rms %.3f saved %.3f" % (np.sqrt((cap["img"]**2).mean()), np.sqrt((cap["a0"]**2).mean()), np.sqrt((s**2).mean())))
a = np.load("/tmp/xuan-xpu-p51_tmp/golddump/xp_gold_after_blk20.npy")
print("post==after20", np.array_equal(cap["post"], a), "post rms %.3f" % np.sqrt((cap["post"]**2).mean()))
