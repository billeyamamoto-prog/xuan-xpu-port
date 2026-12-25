# p31_gold_video.py — torch/ComfyUI gold (CPU f32) for the video VAE encoder, in the
# same raw format as the P31 XPU smoke driver (header "<C> <T> <H> <W>\n" + f32).
# Reuses the Phase-14 gold module (xpu/phase14/p14_gold.py, vendor ComfyUI read-only).
# Usage: p31_gold_video.py <in.bin> <out.bin>
import sys, os, numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
GOLD_DIR = os.environ.get("P31_P14_DIR", "/tmp/xuan-xpu-p31/scripts")
sys.path.insert(0, GOLD_DIR)
import p14_gold as g
def rd(p):
    with open(p, "rb") as f:
        shape = [int(x) for x in f.readline().split()]
        return np.frombuffer(f.read(), dtype=np.float32).reshape(shape)
def wr(p, a):
    with open(p, "wb") as f:
        f.write((" ".join(str(int(d)) for d in a.shape) + "\n").encode())
        f.write(np.ascontiguousarray(a, dtype=np.float32).tobytes())
x = rd(sys.argv[1])[:, None, :, :, :] if False else rd(sys.argv[1])
# x is [3,T,H,W] -> [1,3,T,H,W]
if x.ndim == 4:
    x = x[None, ...]
vae = g.build_encoder(tiling=False)
r = g.run_encode(vae, x)
# latent [1,24,Tl,Hl,Wl] normalized -> raw [24,Tl,Hl,Wl]
lat = r["latent"][0]
wr(sys.argv[2], lat)
print("gold", lat.shape, "absmax %.4f" % np.abs(lat).max())
