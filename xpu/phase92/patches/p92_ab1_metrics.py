#!/usr/bin/env python3
"""Phase-92 (item 420) Stage-A 1-step velocity A/B metrics (CPU only; host tensors).

Inputs (dump tensors written by the gated p92 runs; see p92_run_ab1.sh):
  off  dir: mv_full_s0.f32 [24,37,48,84] f32 (raw video velocity, full res),
            xv_full_s0.f32 [24,37,48,84] f32 (video latent at step 0),
            ma_full_s0.f32 [32,2,207] f32 (audio velocity returned by model_step)
  on   dir: mv_low_s0.f32  [24,37,48,84] f32 (video velocity after bilinear upsample),
            vrows_low_s0.f32 [16576,96] f32 (pre-upsample raw low-res velocity rows),
            xv_low_s0.f32 [24,37,48,84] f32 (same video latent at step 0),
            ma_low_s0.f32 [32,2,207] f32 (audio velocity returned by model_step)

Metrics (NIMNIM SPECTRAL_P91_RC Task 2):
  eps0 = relL2(mv_low, mv_full)                       (tensor-layout relL2)
  band split: full-grid 2D (per h,w) FFT low-pass at the reduced grid's band
     (bilinear-interpolate to (16,28) then back = a tent low-pass) ->
     low_a = LPF(a), hf_a = a - LPF(a); relL2 in the low band vs the hf band.
     Also: energy fractions, per-frame (latent-t) relL2/cos, per-channel relL2.
  audio: relL2/cos/rms for the step-0 audio latents (x_a + (0-1)*ma) and velocities.
  finite flags, anchor rms.
Deterministic; no RNG; no GPU. Emits JSON to stdout (or --out).
"""
import argparse, json, sys
import numpy as np

SHAPE = (24, 37, 48, 84)
SHAPE_A = (32, 2, 207)
LOW = (16, 28)   # the 2/3 reduced latent grid (32x56 tokens -> 16x28 latent)


def rel_l2(a, b):
    a = a.astype(np.float64); b = b.astype(np.float64)
    den = float(np.linalg.norm(b))
    return float(np.linalg.norm(a - b) / den) if den > 0 else float("nan")


def cos(a, b):
    a = a.astype(np.float64).ravel(); b = b.astype(np.float64).ravel()
    na = float(np.linalg.norm(a)); nb = float(np.linalg.norm(b))
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else float("nan")


def bilinear_to(x, size):
    """x: [..., h, w] float64 -> bilinear (align_corners=False) to size (numpy)."""
    h, w = x.shape[-2], x.shape[-1]
    hn, wn = size
    # torch align_corners=False mapping: src = (dst + 0.5) * (in/out) - 0.5
    def axis_map(n_in, n_out):
        pos = (np.arange(n_out) + 0.5) * (n_in / n_out) - 0.5
        pos = np.clip(pos, 0, n_in - 1)
        i0 = np.floor(pos).astype(int); i1 = np.minimum(i0 + 1, n_in - 1)
        w1 = pos - i0
        return i0, i1, w1
    i0, i1, w1 = axis_map(h, hn)
    j0, j1, wj = axis_map(w, wn)
    xp = x.reshape(-1, h, w)
    a = xp[:, i0][:, :, j0]; b = xp[:, i0][:, :, j1]
    c = xp[:, i1][:, :, j0]; d = xp[:, i1][:, :, j1]
    top = a * (1 - wj) + b * wj
    bot = c * (1 - wj) + d * wj
    out = top * (1 - w1)[None, :, None] + bot * w1[None, :, None]
    return out.reshape(x.shape[:-2] + (hn, wn))


def lpf(x):
    """bilinear down to LOW and back up (tent low-pass on the full grid)."""
    return bilinear_to(bilinear_to(x.astype(np.float64), LOW), (x.shape[-2], x.shape[-1]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--off-dir", required=True)
    ap.add_argument("--on-dir", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    mv_full = np.fromfile(a.off_dir + "/mv_full_s0.f32", dtype=np.float32).reshape(SHAPE)
    xv_full = np.fromfile(a.off_dir + "/xv_full_s0.f32", dtype=np.float32).reshape(SHAPE)
    ma_full = np.fromfile(a.off_dir + "/ma_full_s0.f32", dtype=np.float32).reshape(SHAPE_A)
    mv_low = np.fromfile(a.on_dir + "/mv_low_s0.f32", dtype=np.float32).reshape(SHAPE)
    vrows = np.fromfile(a.on_dir + "/vrows_low_s0.f32", dtype=np.float32)
    xv_low = np.fromfile(a.on_dir + "/xv_low_s0.f32", dtype=np.float32).reshape(SHAPE)
    ma_low = np.fromfile(a.on_dir + "/ma_low_s0.f32", dtype=np.float32).reshape(SHAPE_A)

    r = {}
    r["shapes"] = {"mv_full": list(mv_full.shape), "mv_low": list(mv_low.shape),
                   "vrows_low": list(vrows.shape), "xv_full": list(xv_full.shape),
                   "ma_full": list(ma_full.shape)}
    r["finite"] = {k: bool(np.isfinite(v).all()) for k, v in
                   dict(mv_full=mv_full, mv_low=mv_low, vrows_low=vrows, xv_full=xv_full,
                        xv_low=xv_low, ma_full=ma_full, ma_low=ma_low).items()}
    r["rms"] = {k: float(np.sqrt(np.mean(v.astype(np.float64) ** 2))) for k, v in
                dict(mv_full=mv_full, mv_low=mv_low, ma_full=ma_full, ma_low=ma_low,
                     xv_full=xv_full, xv_low=xv_low).items()}

    # ---- eps0: NIMNIM definition relL2(mv_low, mv_full)
    eps0 = rel_l2(mv_low, mv_full)
    r["eps0_relL2"] = eps0
    r["video_cos"] = cos(mv_low, mv_full)
    r["video_maxabs"] = float(np.abs(mv_low.astype(np.float64) - mv_full.astype(np.float64)).max())
    r["video_meanabs"] = float(np.abs(mv_low.astype(np.float64) - mv_full.astype(np.float64)).mean())

    # ---- band split (full-grid tent LPF at the reduced grid's band)
    f = mv_full.astype(np.float64); lo = mv_low.astype(np.float64)
    f_lp = lpf(f); lo_lp = lpf(lo)
    f_hf = f - f_lp; lo_hf = lo - lo_lp
    nf = float(np.sqrt(np.mean(f * f)))
    n_lo = float(np.sqrt(np.mean(lo * lo)))
    nf_lp = float(np.sqrt(np.mean(f_lp * f_lp))); nf_hf = float(np.sqrt(np.mean(f_hf * f_hf)))
    nlo_lp = float(np.sqrt(np.mean(lo_lp * lo_lp))); nlo_hf = float(np.sqrt(np.mean(lo_hf * lo_hf)))
    r["band"] = {
        "eps0_lowband_relL2": rel_l2(lo_lp, f_lp),
        "eps0_hfband_relL2": rel_l2(lo_hf, f_hf),
        "full_energy_lowband_frac": float(nf_lp / nf) ** 2,
        "full_energy_hfband_frac": float(nf_hf / nf) ** 2,
        "on_energy_lowband_frac": float(nlo_lp / n_lo) ** 2,
        "on_energy_hfband_frac": float(nlo_hf / n_lo) ** 2,
        "rms_full_lowband": nf_lp, "rms_full_hfband": nf_hf,
        "rms_on_lowband": nlo_lp, "rms_on_hfband": nlo_hf,
    }
    # sanity: the on field's above-Nyquist band is (numerically) zero -> the hf
    # relL2 is dominated by the low-band tail of the tent LPF; also report the
    # exact null-space residual: energy of lo_hf outside the tent support.
    r["band"]["on_hf_rms_over_full_rms"] = float(nlo_hf / nf)
    r["band"]["full_hf_rms_over_full_rms"] = float(nf_hf / nf)

    # ---- per-frame (latent-t) and per-channel
    pf = []
    for t in range(SHAPE[1]):
        pf.append({"t": t, "relL2": rel_l2(mv_low[:, t], mv_full[:, t]),
                   "cos": cos(mv_low[:, t], mv_full[:, t]),
                   "lowband_relL2": rel_l2(lo_lp[:, t], f_lp[:, t]),
                   "hfband_relL2": rel_l2(lo_hf[:, t], f_hf[:, t])})
    r["per_frame"] = pf
    pc = [rel_l2(mv_low[c], mv_full[c]) for c in range(SHAPE[0])]
    r["per_channel_relL2_min_max_mean"] = [float(np.min(pc)), float(np.max(pc)), float(np.mean(pc))]

    # ---- audio attribution: audio latent after step 0 = x_a + (0 - 1) * ma = x_a - ma
    # (audio_scale is applied at the end of the run: x_a_out = x_a / 4)
    # velocity relL2/cos and post-step latent relL2/cos (needs x_a: noise_a from seed 4242 +
    # the initial x_a is identical in both runs because audio path is untouched; compare
    # ma_low vs ma_full directly).
    r["audio"] = {
        "vel_relL2": rel_l2(ma_low, ma_full), "vel_cos": cos(ma_low, ma_full),
        "vel_maxabs": float(np.abs(ma_low.astype(np.float64) - ma_full.astype(np.float64)).max()),
        "vel_rms_full": float(np.sqrt(np.mean(ma_full.astype(np.float64) ** 2))),
        "vel_rms_on": float(np.sqrt(np.mean(ma_low.astype(np.float64) ** 2))),
        "vel_rms_ratio": float(np.sqrt(np.mean(ma_low.astype(np.float64) ** 2)) /
                               np.sqrt(np.mean(ma_full.astype(np.float64) ** 2))),
        "bit_equal": bool(np.array_equal(ma_low, ma_full)),
    }
    # ---- input latent identity (same seed -> identical step-0 latent)
    r["input_latent"] = {"xv_full_vs_xv_low_relL2": rel_l2(xv_low, xv_full),
                         "xv_bit_equal": bool(np.array_equal(xv_low, xv_full)),
                         "xv_rms": float(np.sqrt(np.mean(xv_full.astype(np.float64) ** 2)))}

    # ---- NIMNIM decision bands
    e = eps0
    band = r["band"]
    if e <= 0.05:
        decision = "eps0<=0.05: locally decent -> compounding/residual branch (step0+COMP/8-step perceptual worth one gated run)"
    elif e <= 0.15:
        decision = "0.05<eps0<=0.15: gray -> decided by band split (low-band<=0.05 with hf dominant -> COMP+step0 may reach perceptual-only; low-band>0.10 -> fundamental)"
    else:
        decision = "eps0>0.15: per-step approximation alone exceeds any reachable budget -> record floor and close M3.1 (speed mechanism stands)"
    r["nimnim_thresholds"] = {
        "eps0": e,
        "lowband_relL2": band["eps0_lowband_relL2"],
        "hfband_relL2": band["eps0_hfband_relL2"],
        "lowband_hf_verdict": ("low-band<=0.05 & hf dominant" if band["eps0_lowband_relL2"] <= 0.05 and
                               band["eps0_hfband_relL2"] > band["eps0_lowband_relL2"] else
                               ("low-band>0.10 fundamental" if band["eps0_lowband_relL2"] > 0.10 else "gray")),
        "decision": decision,
    }
    s = json.dumps(r, indent=1)
    if a.out:
        open(a.out, "w").write(s)
    print(s)
    return 0


if __name__ == "__main__":
    sys.exit(main())
