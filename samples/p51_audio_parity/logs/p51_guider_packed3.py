import sys, io, zipfile, numpy as np, torch
sys.path.insert(0, "/home/imbelliz/h3-intel/vendor/ComfyUI")
torch.set_grad_enabled(False)
import comfy.sd, comfy.samplers, comfy.nested_tensor
from comfy.ldm.minimax.model import patchify_video, pack_audio
from comfy_extras.nodes_custom_sampler import Guider_Basic
CKPT = "/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors"
g = "/tmp/xuan-xpu-p49_out/gold_t2va/"
xv = torch.from_numpy(np.load(g + "init_video.npy")); xa = torch.from_numpy(np.load(g + "init_audio.npy"))
z = zipfile.ZipFile("/tmp/xuan-xpu-p49_out/gold.npz"); hid = np.load(io.BytesIO(z.read("hidden_f32.npy"))).reshape(-1, 5120).astype(np.float32)
cond = torch.from_numpy(hid).unsqueeze(0); tags = torch.ones(7, dtype=torch.int64)
mp = comfy.sd.load_diffusion_model(CKPT, model_options={"dtype": torch.bfloat16}); dm = mp.model.diffusion_model
seen = {}
orig = dm._embed_and_pack
def he(*a, **k):
    h = orig(*a, **k); seen["packed_h"] = h.detach().float().cpu().numpy(); return h
dm._embed_and_pack = he
guider = Guider_Basic(mp); guider.set_conds([[cond, {"minimax_token_tags": tags}]])
sampler = comfy.samplers.sampler_object("euler"); sigmas = torch.tensor([1.0, 0.0], dtype=torch.float32)
noise = comfy.nested_tensor.NestedTensor((xv, xa))
latent = {"samples": comfy.nested_tensor.NestedTensor((torch.zeros_like(xv), torch.zeros_like(xa)))}
guider.sample(noise, latent["samples"], sampler, sigmas, seed=42)
saved = np.load("/tmp/xuan-xpu-p51_tmp/golddump/xp_gold_packed_h.npy")
def rel(a,b):
    a=np.asarray(a,np.float64); b=np.asarray(b,np.float64); return float(np.sqrt(((a-b)**2).sum()/(b**2).sum()))
arr = torch.cat([xv.reshape(-1), xa.reshape(-1)]).to(torch.bfloat16).float().numpy()
vv = torch.from_numpy(arr[:1920].reshape(1,24,5,4,4)); aa = torch.from_numpy(arr[1920:].reshape(1,32,2,5))
ve = dm.video_patch_proj(patchify_video(vv, (1,2,2))).to(torch.bfloat16).float().numpy()
ae = dm.audio_patch_proj(pack_audio(aa)).to(torch.bfloat16).float().numpy()
print("guider packed_h vs saved rel", rel(seen["packed_h"], saved))
print("guider vs reconstruction: video", rel(seen["packed_h"][17:37], ve), "audio", rel(seen["packed_h"][7:17], ae))
print("saved vs reconstruction: video", rel(saved[17:37], ve), "audio", rel(saved[7:17], ae))
# per-row guider vs saved
rr = np.sqrt(((seen["packed_h"]-saved)**2).mean(axis=1))/(np.sqrt((saved**2).mean(axis=1))+1e-30)
print("per-row rel", np.round(rr,5).tolist())
