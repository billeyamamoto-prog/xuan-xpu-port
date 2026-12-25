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
mode = sys.argv[1] if len(sys.argv) > 1 else "none"
cap = {}
def save_hook(m, a, o):
    t = o.detach().float().cpu()
    return None
for L in (0, 1, 10, 30, 40, 49):
    if mode == f"norm{L}": dm.blocks[L].norm1.register_forward_hook(save_hook)
    if mode == f"attnpre{L}": dm.blocks[L].attn.register_forward_pre_hook(lambda m, a, k: None, with_kwargs=True)
    if mode == f"blkpre{L}": dm.blocks[L].register_forward_pre_hook(lambda m, a, k: None, with_kwargs=True)
def pre(m, a):
    cap["x20"] = a[0].detach().float().cpu().numpy()
dm.blocks[20].register_forward_pre_hook(pre)
guider = Guider_Basic(mp); guider.set_conds([[cond, {"minimax_token_tags": tags}]])
sampler = comfy.samplers.sampler_object("euler"); sigmas = torch.tensor([1.0, 0.0], dtype=torch.float32)
noise = comfy.nested_tensor.NestedTensor((xv, xa))
latent = {"samples": comfy.nested_tensor.NestedTensor((torch.zeros_like(xv), torch.zeros_like(xa)))}
guider.sample(noise, latent["samples"], sampler, sigmas, seed=42)
s = np.load("/tmp/xuan-xpu-p51_tmp/golddump/xp_gold_in_blk20.npy")
print(mode, "== saved:", np.array_equal(cap["x20"], s), "rms %.4f" % np.sqrt((cap["x20"]**2).mean()))
