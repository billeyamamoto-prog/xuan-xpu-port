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
def pre(m, a, k):
    print("PRE kwargs keys", list(k.keys()) if isinstance(k, dict) else type(k), flush=True)
    print("PRE positional n", len(a), flush=True)
    if a: print("arg0 type", type(a[0]), tuple(a[0].shape) if hasattr(a, "shape") or hasattr(a[0], "shape") and False else "", flush=True)
dm.blocks[20].register_forward_pre_hook(pre, with_kwargs=True)
guider = Guider_Basic(mp); guider.set_conds([[cond, {"minimax_token_tags": tags}]])
sampler = comfy.samplers.sampler_object("euler"); sigmas = torch.tensor([1.0, 0.0], dtype=torch.float32)
noise = comfy.nested_tensor.NestedTensor((xv, xa))
latent = {"samples": comfy.nested_tensor.NestedTensor((torch.zeros_like(xv), torch.zeros_like(xa)))}
guider.sample(noise, latent["samples"], sampler, sigmas, seed=42)
