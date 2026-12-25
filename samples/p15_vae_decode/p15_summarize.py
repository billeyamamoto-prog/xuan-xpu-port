# p15_summarize.py — build parity_summary.json / timing_summary.json from the B70 outputs.
# Run on B70 (has numpy): python p15_summarize.py [outdir]
import json, os, sys
import numpy as np

D = "/tmp/xuan-xpu-p15/data"
def rd_raw(p):
    with open(p, "rb") as f:
        shape = [int(x) for x in f.readline().split()]
        a = np.frombuffer(f.read(), dtype=np.float32).copy()
    return a.reshape(shape)

def metrics(x, g):
    x = x.reshape(-1).astype(np.float64); g = g.reshape(-1).astype(np.float64)
    d = x - g
    return dict(relL2=float(np.linalg.norm(d) / (np.linalg.norm(g) + 1e-30)),
                maxabs=float(np.abs(d).max()), meanabs=float(np.abs(d).mean()),
                finite=bool(np.isfinite(x).all()), xmin=float(x.min()), xmax=float(x.max()),
                gmin=float(g.min()), gmax=float(g.max()),
                x_mean=float(x.mean()), x_std=float(x.std()), g_mean=float(g.mean()), g_std=float(g.std()))

def add(lst, **kw): lst.append(kw)

if __name__ == "__main__":
    outdir = sys.argv[1] if len(sys.argv) > 1 else "/tmp/xuan-xpu-p15/summary"
    os.makedirs(outdir, exist_ok=True)
    parity = []
    # ----- audio decode (t=2/39/124 latent frames; gold = ComfyUI MiniMaxH3AudioVAE.decode CPU f32) -----
    for t, wav in [(2, "xpu_audio_t2.bin"), (39, "xpu_audio_t39.bin"), (124, "xpu_audio_t124.bin")]:
        xp, gp = os.path.join(D, wav), os.path.join(D, "gold_audio_t%d.bin" % t)
        if os.path.exists(xp) and os.path.exists(gp):
            m = metrics(rd_raw(xp), rd_raw(gp))
            add(parity, kind="audio_decode", t_lat=t, waveform_len=1600 if t == 2 else (31200 if t == 39 else 99200),
                xpu_shape="[1,2,%d]" % rd_raw(xp).shape[-1], gold="ComfyUI MiniMaxH3AudioVAE.decode (CPU f32)", **m)
    # ----- audio encode (waveform -> normalized latent; xuan layout [1,S(2),32,T]) -----
    for t, enc, gold in [(2, "xpu_enc_t2.bin", "gold_enc_t2.bin"), (124, "xpu_enc_t124.bin", "gold_enc_t124.bin")]:
        xp, gp = os.path.join(D, enc), os.path.join(D, gold)
        if os.path.exists(xp) and os.path.exists(gp):
            xg = rd_raw(gp); xg = np.transpose(xg, (0, 2, 1, 3))  # [B,32,S,T] -> [B,S,32,T] xuan layout
            m = metrics(rd_raw(xp), xg)
            add(parity, kind="audio_encode", t_lat=t, xpu_shape=str(list(rd_raw(xp).shape)),
                gold="ComfyUI MiniMaxH3AudioVAE.encode (CPU f32)", **m)
    # ----- audio round-trip (xpu encode -> xpu decode) -----
    for t, rt in [(124, "xpu_rt_t124.bin")]:
        xp = os.path.join(D, rt); wp = os.path.join(D, "wav_t124.bin")
        if os.path.exists(xp) and os.path.exists(wp):
            m = metrics(rd_raw(xp), rd_raw(wp))
            add(parity, kind="audio_roundtrip", note="xpu encode->decode of synthetic stereo waveform; gold round-trip relL2 0.031544663 (same)", **m)
    # ----- video decoder tile-level / tiling / temporal -----
    vids = [
        ("tile_raw t=1 1x1 latent (16x16 px)", "xpu_vd_t1_1x1.bin", "gold_vd_t1_1x1_raw.bin", "raw"),
        ("tile_final t=1 1x1 latent", "xpu_vd_t1_1x1_fin.bin", "gold_vd_t1_1x1_fin.bin", "final"),
        ("tile_raw t=2 2x2 latent (32x32 px)", "xpu_vd_t2_2x2_raw.bin", "gold_vd_t2_2x2_raw.bin", "raw"),
        ("full decode t=1 (still path) 1x1 latent", "xpu_vd_t1_1x1_full.bin", "gold_vd_t1_1x1_full.bin", "full"),
        ("full decode t=2 2x2 latent (32x32, 1 chunk, 1 tile)", "xpu_vd_t2_2x2.bin", "gold_vd_t2_2x2.bin", "full"),
        ("full decode t=2 2x4 latent (64x64, 1 tile)", "xpu_vd_t2_4x2.bin", "gold_vd_t2_4x2.bin", "full"),
        ("tiled y (2 tiles) t=2 20x4 latent (320x64)", "xpu_vd_t2_20x4.bin", "gold_vd_t2_20x4.bin", "full"),
        ("tiled x (2 tiles) t=2 2x20 latent (32x320)", "xpu_vd_t2_2x20.bin", "gold_vd_t2_2x20.bin", "full"),
        ("tiled 2x2 t=2 20x20 latent (320x320)", "xpu_vd_t2_20x20.bin", "gold_vd_t2_20x20.bin", "full"),
        ("tiled 3x3 t=2 32x48 latent (512x768)", "xpu_vd_t2_32x48.bin", "gold_vd_t2_32x48.bin", "full"),
        ("tiled x 3 tiles t=2 2x48 latent (32x768)", "xpu_vd_t2_2x48.bin", "gold_vd_t2_2x48.bin", "full"),
        ("2 temporal chunks t=12 2x2 latent", "xpu_vd_t12_2x2.bin", "gold_vd_t12_2x2.bin", "full"),
        ("tile 512x768 t=7 (seq 1797)", "xpu_vd_512_tile.bin", "gold_vd_512_tile.bin", "final"),
        ("full decode t=12 32x48 latent -> 39f 512x768", "xpu_vd_512x768_39f.bin", "gold_vd_512x768_39f.bin", "full"),
        ("full decode t=37 84x48 latent -> 124f 1344x768", "xpu_vd_1344x768_124f.bin", "gold_vd_1344x768_124f.bin", "full"),
    ]
    for name, xp, gp, kind in vids:
        xpp, gpp = os.path.join(D, xp), os.path.join(D, gp)
        if os.path.exists(xpp) and os.path.exists(gpp):
            x = rd_raw(xpp); g = rd_raw(gpp)
            if x.shape != g.shape and x.size == g.size: x = x.reshape(g.shape)
            m = metrics(x, g)
            add(parity, kind="video_decode", case=name, xpu_shape=str(list(x.shape)), out_kind=kind, **m)
    with open(os.path.join(outdir, "parity_summary.json"), "w") as f:
        json.dump(parity, f, indent=1)
    print("wrote", os.path.join(outdir, "parity_summary.json"), len(parity), "entries")
    for e in parity:
        print("%-62s relL2 %.3e maxabs %.3e" % (e.get("case", e.get("kind")), e["relL2"], e["maxabs"]))
