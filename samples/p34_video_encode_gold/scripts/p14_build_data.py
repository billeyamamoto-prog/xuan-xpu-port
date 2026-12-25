# p14_build_data.py — 原創 Apache-2.0 (xuan-xpu-port)。把 owner 的 fp16 VAE 權重唯讀轉成 f32 safetensors
# (encoder.*, quant_conv.*, latents_mean/std, post_quant_conv), 不改 owner 檔案。
import json, struct, sys, numpy as np
src = "/home/imbelliz/h3-intel/models/Comfy-Org-MiniMax-H3/vae/minimax_h3_video_vae_fp16.safetensors"
dst = "/tmp/xuan-xpu-p34/data/vae_encoder_f32.safetensors"
f = open(src, "rb"); n = struct.unpack("<Q", f.read(8))[0]; h = json.loads(f.read(n)); data = np.frombuffer(f.read(), dtype=np.uint8)
keep = {}
for k, v in h.items():
    if k == "__metadata__": continue
    if not (k.startswith("encoder.") or k.startswith("quant_conv.") or k in ("latents_mean", "latents_std", "post_quant_conv.weight", "post_quant_conv.bias")):
        continue
    a, b = v["data_offsets"]
    dt = v["dtype"]
    if dt == "F16":
        arr = np.frombuffer(data[a:b].tobytes(), dtype=np.float16).astype(np.float32)
    elif dt == "F32":
        arr = np.frombuffer(data[a:b].tobytes(), dtype=np.float32).copy()
    else:
        raise SystemExit("unsupported dtype " + dt + " for " + k)
    keep[k] = (arr.reshape(v["shape"]), v["shape"])
off = 0; out = {}
for k, (arr, shp) in keep.items():
    out[k] = {"dtype": "F32", "shape": shp, "data_offsets": [off, off + arr.size * 4]}; off += arr.size * 4
hdr = json.dumps(out).encode(); hdr += b" " * ((8 - len(hdr) % 8) % 8)
with open(dst, "wb") as g:
    g.write(struct.pack("<Q", len(hdr))); g.write(hdr)
    for k, (arr, shp) in keep.items(): g.write(arr.astype("<f4").tobytes())
print("wrote", dst, len(keep), "tensors", off, "bytes")
