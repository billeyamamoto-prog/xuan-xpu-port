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
outs = []
for run in range(2):
    cap = {}
    dm.final_layer.register_forward_hook(lambda m, a, o, c=cap: c.__setitem__("o", [t.detach().float().cpu().numpy() for t in o]))
    guider = Guider_Basic(mp); guider.set_conds([[cond, {"minimax_token_tags": tags}]])
    sampler = comfy.samplers.sampler_object("euler"); sigmas = torch.tensor([1.0, 0.0], dtype=torch.float32)
    noise = comfy.nested_tensor.NestedTensor((xv, xa))
    latent = {"samples": comfy.nested_tensor.NestedTensor((torch.zeros_like(xv), torch.zeros_like(xa)))}
    guider.sample(noise, latent["samples"], sampler, sigmas, seed=42)
    outs.append(cap["o"])
    print("run", run, "final v rms %.5f a rms %.5f" % (np.sqrt((cap["o"][0]**2).mean()), np.sqrt((cap["o"][1]**2).mean())), flush=True)
def rel(a,b): return float(np.sqrt(((a-b)**2).sum()/(b**2).sum()))
for i,nm in enumerate(("video","audio")):
    print("gold run0 vs run1 %s rel %.5f cos %.6f maxabs %.4f" % (nm, rel(outs[0][i], outs[1][i]), float((outs[0][i].ravel()*outs[1][i].ravel()).sum()/np.linalg.norm(outs[0][i])/np.linalg.norm(outs[1][i])), np.abs(outs[0][i]-outs[1][i]).max()))
