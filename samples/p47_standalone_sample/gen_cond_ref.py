import json, sys
import torch
sys.path.insert(0, "/tmp/xuan-xpu-p47/tools")
import p6_layout_ref as L
inv = torch.tensor([1.0/(10000.0**(i/16.0)) for i in range(16)], dtype=torch.float32)

# cond rows geometries:
#  - FL2VA keyframe: PackedLayout(..., keyframes=[{"resolved_frame_index": k, "latent": [1,24,Tc,h,w]}])
#  - Ref2VA refs: refs=[{"kind":"image","latent_h":..,"latent_w":..}, {"kind":"audio","ref_audio_t":t},
#                        {"kind":"video","latent_t":vt,"latent_h":..,"latent_w":..,"ref_audio_t":rt}]
cases = []
# case 1: FL2VA keyframe at frame index 0 and 2 (resolved_frame_index): target text_len=3, T=1,h=4,w=4, at=2
for kfi in (0, 2):
    lay = L.PackedLayout(3, 1, 4, 4, 2, keyframes=[{"resolved_frame_index": kfi, "latent": torch.zeros(1,24,1,4,4)}])
    cases.append(("kf%d"%kfi, {"text_len":3,"lt":1,"lh":4,"lw":4,"at":2,"kf_index":kfi}, lay))
# case 2: ref image (1 frame latent 4x4), ref audio t=2, ref video (vt=1, 4x4, rt=1)
refs = [{"kind":"image","latent_h":4,"latent_w":4},
        {"kind":"audio","ref_audio_t":2},
        {"kind":"video","latent_t":1,"latent_h":4,"latent_w":4,"ref_audio_t":1}]
lay = L.PackedLayout(3, 1, 4, 4, 2, refs=refs)
cases.append(("refs", {"text_len":3,"lt":1,"lh":4,"lw":4,"at":2,"refs":refs}, lay))

out = []
for name, geom, lay in cases:
    cs = L.rope_cos_sin(lay.position_ids, inv)
    tcs = L.rope_cos_sin_text(3, inv)
    ut, seg_t, mod_segments, fvr, far = L.build_t_rows(lay, 0.8, 12.0, 3.0)
    out.append({"name": name, "geom": geom, "rows": lay.seq_len,
                "segments": [[a,b,k] for a,b,k in lay.segments],
                "seg_t": seg_t, "unique_t": [float(x) for x in ut],
                "mod_segments": [[a,b,r] for a,b,r in mod_segments],
                "final_video_rows": fvr, "final_audio_rows": far,
                "pos": lay.position_ids.tolist(),
                "cos": cs[0].flatten().tolist(), "sin": cs[1].flatten().tolist(),
                "tcos": tcs[0].flatten().tolist(), "tsin": tcs[1].flatten().tolist()})
    print("case", name, "S", lay.seq_len, lay.segments)
    print("  modsegments", mod_segments)
    print("  unique_t", ut)
    print("  seg_t", seg_t)
json.dump(out, open("/tmp/xuan-xpu-p47/cond_ref.json","w"))
print("wrote", len(out))
