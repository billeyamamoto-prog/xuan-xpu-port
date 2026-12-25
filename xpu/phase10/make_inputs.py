"""Phase-10 input generator (B70, owner venv CPU only): builds deterministic
packed inputs (x bf16 [S,5376] randn, seg triples text|audio|video, tvals,
cos/sin [S,48] f32, video/audio row ranges, meta.json) for a given
frames/width/height/text_len from p6_layout.PackedLayout (original).
Usage: make_inputs.py <out_dir> <frames> <width> <height> <text_len> [seed] [inv_freq.f32]
SPDX-License-Identifier: Apache-2.0
"""
import sys, os, json
import numpy as np, torch
SITE = os.environ.get("P10_SITE", "/tmp/xuan-xpu-p10/site")
sys.path.insert(0, os.path.join(SITE, "phase6"))
import p6_layout as L
out = sys.argv[1]; frames = int(sys.argv[2]); width = int(sys.argv[3]); height = int(sys.argv[4]); text_len = int(sys.argv[5])
seed = int(sys.argv[6]) if len(sys.argv) > 6 else 1234
os.makedirs(out, exist_ok=True)
frame_count, latent_t, audio_t = L.temporal_shape(frames)
lay = L.PackedLayout(text_len, latent_t, height // 16, width // 16, audio_t)
S = lay.seq_len
CK = "/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/diffusion_models/minimax_h3_ref2va_pruned_int8_convrot.safetensors"
if len(sys.argv) > 7 and os.path.exists(sys.argv[7]):
    inv_freq = torch.from_numpy(np.fromfile(sys.argv[7], dtype=np.float32))
else:
    from safetensors import safe_open
    with safe_open(CK, framework="pt", device="cpu") as f:
        inv_freq = f.get_tensor("rope.inv_freq").float()
    if len(sys.argv) > 7:
        inv_freq.numpy().astype(np.float32).tofile(sys.argv[7])
cs = L.rope_cos_sin(lay.position_ids, inv_freq)
cosf = cs[0].contiguous().numpy().astype(np.float32); sinf = cs[1].contiguous().numpy().astype(np.float32)
g = torch.Generator("cpu").manual_seed(seed)
x = torch.randn(S, 5376, generator=g, dtype=torch.float32).to(torch.bfloat16)
seg = []
for a, b, kind in lay.segments:
    # mod_row = t_row*3 + tag with the single t_row 0 (M=1): video->0, text->1, audio->2
    tag = {"text": 1, "audio": 2, "video": 0}[kind]
    seg += [a, b, tag]
seg = np.asarray(seg, dtype=np.int32)
tvals = np.asarray([0.5], dtype=np.float32)
va, vb = [(a, b) for a, b, k in lay.segments if k == "video"][0]
aa, ab = [(a, b) for a, b, k in lay.segments if k == "audio"][0]
np.save(os.path.join(out, "x.bf16.npy"), x.view(torch.uint16).numpy())
seg.tofile(os.path.join(out, "seg.i32")); tvals.tofile(os.path.join(out, "tvals.f32"))
cosf.tofile(os.path.join(out, "cos.f32")); sinf.tofile(os.path.join(out, "sin.f32"))
np.asarray([va, vb], dtype=np.int32).tofile(os.path.join(out, "vrows.i32"))
np.asarray([aa, ab], dtype=np.int32).tofile(os.path.join(out, "arows.i32"))
json.dump({"S": S, "va": va, "vb": vb, "aa": aa, "ab": ab, "M": 1, "nseg": len(seg) // 3,
           "segments": lay.segments, "frame_count": frame_count, "latent_t": latent_t,
           "audio_t": audio_t}, open(os.path.join(out, "meta.json"), "w"))
print("S", S, "segments", lay.segments, "nseg", len(seg) // 3)
