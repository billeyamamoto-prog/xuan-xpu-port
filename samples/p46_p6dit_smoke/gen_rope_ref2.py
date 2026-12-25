import json, sys
import torch
sys.path.insert(0, "/tmp/xuan-xpu-p46")
import p6_layout_ref as L
inv = torch.tensor([1.0/(10000.0**(i/16.0)) for i in range(16)], dtype=torch.float32)
cases = [(5,2,8,8,4), (7,3,6,10,5)]
out = []
for text_len, lt, lh, lw, at in cases:
    lay = L.PackedLayout(text_len, lt, lh, lw, at)
    cs = L.rope_cos_sin(lay.position_ids, inv)
    tcs = L.rope_cos_sin_text(text_len, inv)
    out.append({"geom":[text_len,lt,lh,lw,at], "rows":lay.seq_len,
                "pos":lay.position_ids.tolist(),
                "cos":cs[0].flatten().tolist(), "sin":cs[1].flatten().tolist(),
                "tcos":tcs[0].flatten().tolist(), "tsin":tcs[1].flatten().tolist()})
    print("case", text_len, lt, lh, lw, at, "S", lay.seq_len, lay.segments)
json.dump(out, open("/tmp/xuan-xpu-p46/rope_ref2.json","w"))
