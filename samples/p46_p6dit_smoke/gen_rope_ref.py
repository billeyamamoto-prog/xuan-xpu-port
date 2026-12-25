import json, math, sys
import torch
sys.path.insert(0, "/tmp/xuan-xpu-p46")
import p6_layout_ref as L

# test geometry: text_len=3, latent_t=1, h=4, w=4, audio_t=2
text_len, lt, lh, lw, at = 3, 1, 4, 4, 2
lay = L.PackedLayout(text_len, lt, lh, lw, at)
print("seq_len", lay.seq_len, "segments", lay.segments)
inv = torch.tensor([1.0/(10000.0**(i/16.0)) for i in range(16)], dtype=torch.float32)
cs = L.rope_cos_sin(lay.position_ids, inv)
tcs = L.rope_cos_sin_text(text_len, inv)
print("cos shape", tuple(cs[0].shape), "text", tuple(tcs[0].shape))
print("pos0", lay.position_ids[0].tolist(), "pos1", lay.position_ids[1].tolist())
print("pos3", lay.position_ids[3].tolist(), "pos4", lay.position_ids[4].tolist())
print("pos_last", lay.position_ids[-1].tolist())
out = {"cos": cs[0].flatten().tolist(), "sin": cs[1].flatten().tolist(),
       "tcos": tcs[0].flatten().tolist(), "tsin": tcs[1].flatten().tolist(),
       "pos": lay.position_ids.tolist()}
json.dump(out, open("/tmp/xuan-xpu-p46/rope_ref.json","w"))
print("wrote rope_ref.json")
