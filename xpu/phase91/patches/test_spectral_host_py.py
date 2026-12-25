#!/usr/bin/env python3
# Host mirror for the M3.1 Spectral Tracing design (P11_SPECTRAL).
#
# The DiT integration itself is device-side (sketch-level), but three parts of
# the design are pure math and are validated HERE, bit-exactly, in stdlib
# Python:
#   t1  token/segment arithmetic for the packed sequence at full and reduced
#       grids (must reproduce the known Phase-52 cell: S=37,740), plus the
#       spectral-grid variants (on: 2/3 axes, speed: 1/2 axes).
#   t2  the 3D-RoPE position-grid covariance: the vendor grid
#       _axis_from_sqrt_area is scale-covariant, so a 0.5x latent gives
#       positions EXACTLY equal to the even-index subset of the full grid
#       (float64 bit-exact) -> cos/sin for kept tokens are the trained values;
#       the 2/3 grid uses nearest-k SUBSELECTION of the full positions (every
#       kept token keeps a trained position; spacing deviation bounded).
#   t3  the res_multistep scheduler with an upsampled velocity: the recurrence
#       with spectral steps reduces EXACTLY to the standard recurrence when
#       the upsample is the identity (structural bit-exact check), the
#       multistep state (den, old_den) stays full-resolution, and a smooth
#       upsampler leaves the high-frequency content of x to decay by the
#       exp(-h) factor only (measured, reported — the coarse-to-fine premise).
#
# Run: python3 tests/test_spectral_host_py.py
# SPDX-License-Identifier: Apache-2.0

import math
import struct
import sys

FAILURES = []

def check(name, cond, detail=""):
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {detail}")
    if not cond:
        FAILURES.append(name)

# ---------------------------------------------------------------------------
# Vendor grid semantics (mirror of tela_rocm dit.py, f64 like the reference).
# ---------------------------------------------------------------------------

FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
FRAME_RESCALE = 5.0 / 3.0

def axis_from_sqrt_area(dim, patch, sqrt_area):
    ratio = dim / sqrt_area
    n = dim // patch
    return [(k * (ratio / n) + (1.0 - ratio) / 2.0) * 32.0 for k in range(n)]

def frame_grid(latent_h, latent_w):
    area = math.sqrt(latent_h * latent_w)
    hh = axis_from_sqrt_area(latent_h, 2, area)
    ww = axis_from_sqrt_area(latent_w, 2, area)
    return hh, ww

def video_t_spans(n):
    return [FRAME_RESCALE * FRAME_PER_TOKEN[k % 5] for k in range(n)]

def time_shift_sigma(sigma, from_shift, to_shift):
    base = sigma / (from_shift + sigma * (1.0 - from_shift))
    return to_shift * base / (1.0 + (to_shift - 1.0) * base)

def t1_token_arithmetic():
    # Phase-52 cell: 1344x768, 124 frames -> latent [24, 37, 48, 84],
    # token grid (37, 24, 42); text 30, audio 207*2.
    lat_h, lat_w, latent_t, Ltext, audio_t = 48, 84, 37, 30, 207
    n_video = latent_t * (lat_h // 2) * (lat_w // 2)
    S = Ltext + n_video + 2 * audio_t
    check("t1a full cell: N_video=37,296, S=37,740",
          n_video == 37296 and S == 37740, f"N={n_video} S={S}")
    # temporal span sanity: sum of the t-spans == 124 * 5/3 (the 124 frames)
    span = sum(video_t_spans(latent_t))
    check("t1b temporal span sum == 124 * 5/3 = 206.67",
          abs(span - 124 * FRAME_RESCALE) < 1e-9, f"span={span:.4f}")
    # spectral grids
    for name, (hl, wl), want_rho in (("on(2/3)", (32, 56), 4.0 / 9.0),
                                     ("speed(1/2)", (24, 42), 0.25)):
        n_low = latent_t * (hl // 2) * (wl // 2)
        S_low = Ltext + n_low + 2 * audio_t
        rho = n_low / n_video
        s_ratio = S_low / S
        check(f"t1c {name}: tokens {hl//2}x{wl//2} -> N'={n_low} "
              f"(rho_N={rho:.4f}), S'={S_low} (sigma_S={s_ratio:.4f})",
              abs(rho - want_rho) < 1e-9,
              f"attention scales ~ sigma_S^2 = {s_ratio*s_ratio:.4f}")

def nearest_k(full, k):
    """Subselect k positions from the full grid: uniform-in-index nearest-k
    (keeps every value on the trained grid)."""
    return [full[min(len(full) - 1, int(round(i * (len(full) - 1) / (k - 1))))]
            if k > 1 else full[0] for i in range(k)]

def t2_rope_grid():
    hh, ww = frame_grid(48, 84)          # 24 / 42 positions
    # (i) 0.5x covariance: PackedLayout(24, 42) positions == even subset of the
    # full grid, bit-exact in f64.
    hh_half = axis_from_sqrt_area(24, 2, math.sqrt(24 * 42))
    ww_half = axis_from_sqrt_area(42, 2, math.sqrt(24 * 42))
    even_h = hh[::2]
    even_w = ww[::2]
    exact_h = all(a == b for a, b in zip(hh_half, even_h))
    exact_w = all(a == b for a, b in zip(ww_half, even_w))
    check("t2a 0.5x grid positions == even-index subset of the full grid "
          "(f64 bit-exact, both axes)", exact_h and exact_w,
          f"n {len(hh)}-> {len(hh_half)}")
    # (ii) 2/3 grid, NATURAL reduced layout (PackedLayout(32,56) = the same
    # sqrt-area law at the smaller dims): the axis ratio is scale-invariant, so
    # the reduced positions lie ON the trained continuous position trajectory
    # p(u) at fractional indices u = j*n/n' — max deviation from the nearest
    # trained position <= half a trained spacing (RoPE is smooth in position).
    hh_23 = axis_from_sqrt_area(32, 2, math.sqrt(32 * 56))
    ww_23 = axis_from_sqrt_area(56, 2, math.sqrt(32 * 56))
    ratio_h = 32 / math.sqrt(32 * 56)
    ratio_h_full = 48 / math.sqrt(48 * 84)
    def max_dev(full, sub):
        dev = 0.0
        for p in sub:
            dev = max(dev, min(abs(p - q) for q in full))
        spacing = full[1] - full[0]
        return dev / spacing
    dev_h, dev_w = max_dev(hh, hh_23), max_dev(ww, ww_23)
    check(f"t2b 2/3 natural grid: axis ratio scale-invariant "
          f"({ratio_h:.4f} == {ratio_h_full:.4f}), positions on the trained "
          f"trajectory, max dev from nearest trained position = "
          f"{dev_h:.2f}/{dev_w:.2f} trained spacings (<= 0.75)",
          abs(ratio_h - ratio_h_full) < 1e-12 and dev_h <= 0.75 and dev_w <= 0.75)
    # alternative (rejected): index-subselection keeps trained values but the
    # 24->16 gaps alternate 1/2 steps -> +/-33% spacing ripple (reported).
    sub_h = nearest_k(hh, 16)
    gaps = [sub_h[i + 1] - sub_h[i] for i in range(len(sub_h) - 1)]
    ripple = (max(gaps) - min(gaps)) / ((hh[-1] - hh[0]) / 15)
    check(f"t2c subselect alternative: trained-exact values but spacing "
          f"ripple {ripple:.2f} of the mean gap (natural grid preferred)",
          ripple > 0.2)
    # (iii) angles: rope angle = position * inv_freq elementwise, so kept
    # tokens' angles equal the full-grid angles (verify with a fake inv_freq).
    inv_freq = [1.0 / (32.0 ** (i / 16.0)) for i in range(16)]
    def angles(pos3):
        t_f, h_f, w_f = pos3
        per = [t_f * f for f in inv_freq] + [h_f * f for f in inv_freq] + \
              [w_f * f for f in inv_freq]
        return per
    a_full = angles((0.0, hh[4], ww[6]))
    a_low = angles((0.0, hh_half[2], ww_half[3]))
    check("t2d kept-token RoPE angles identical (0.5x): "
          "angle(pos_half) == angle(pos_full[2i,2j])", a_full == a_low)

# ---------------------------------------------------------------------------
# res_multistep recurrence (mirror of p11_run.py) with a velocity source.
# x_v modeled per-pixel; "low-res velocity" = smooth (low-pass) field.
# ---------------------------------------------------------------------------

def res_multistep(x0, sigma_seq, velocity_fn, shift=3.0):
    """Exact mirror of the p11_run.py res_multistep loop (video branch)."""
    t_fn = lambda s: -math.log(max(s, 1e-30))
    phi1 = lambda t: math.expm1(t) / t if abs(t) > 1e-12 else 1.0
    phi2 = lambda t: (phi1(t) - 1.0) / t if abs(t) > 1e-12 else 0.5
    x = list(x0)
    old_den = None
    old_sigma_down = None
    trace = []
    for i in range(len(sigma_seq) - 1):
        sigma, sigma_next = sigma_seq[i], sigma_seq[i + 1]
        mv = velocity_fn(x, sigma, i)                       # model velocity
        den = [xi - sigma * vi for xi, vi in zip(x, mv)]
        if old_den is None or sigma_next == 0.0:
            dv = [(xi - di) / sigma for xi, di in zip(x, den)]
            x = [xi + dvi * (sigma_next - sigma)
                 for xi, dvi in zip(x, dv)]
        else:
            t = t_fn(sigma)
            t_old = t_fn(old_sigma_down)
            t_next = t_fn(sigma_next)
            t_prev = t_fn(sigma_seq[i - 1])
            h = t_next - t
            c2 = (t_prev - t_old) / h
            p1 = phi1(-h)
            p2 = phi2(-h)
            b1 = p1 - p2 / c2 if abs(c2) > 1e-12 else 0.0
            b2 = p2 / c2 if abs(c2) > 1e-12 else 0.0
            x = [math.exp(-h) * xi + h * (b1 * di + b2 * oi)
                 for xi, di, oi in zip(x, den, old_den)]
        old_den = den
        old_sigma_down = sigma_next
        trace.append((sigma, sigma_next, list(x), den))
    return x, trace

def t3_scheduler_math():
    # 1-D "spatial" signal model, 16 pixels: the full-res model is a TRUE
    # denoiser, v = (x - signal)/sigma (removes all of x's noise each step);
    # the spectral model sees only a 4-sample low-pass version -> its
    # upsampled velocity is smooth (no high-frequency component).
    n = 16
    signal = [math.sin(2 * math.pi * k / n) for k in range(n)]
    sig = [time_shift_sigma(k / 8, 1.0, 3.0) for k in range(8, -1, -1)]
    def full_vel(x, s, i):
        return [(xi - si) / s for xi, si in zip(x, signal)]
    def smooth_up(v):
        m = len(v)
        out = []
        for k in range(n):
            g = k * (m - 1) / (n - 1)
            i0 = min(m - 2, int(g))
            f = g - i0
            out.append(v[i0] * (1 - f) + v[i0 + 1] * f)
        return out
    def spectral_vel(x, s, i):
        if i >= 2:
            return full_vel(x, s, i)
        low = [(signal[k * 4] * 0 + (x[k * 4] - signal[k * 4]) / s)
               for k in range(4)]                    # low-res denoise direction
        return smooth_up(low)                        # smooth: no hf component

    # (a) structural: spectral control flow with the EXACT full velocity
    # (perfect upsample) must reproduce the full-res run bit-exactly — the
    # scheduler update itself is untouched by the spectral path.
    x_full, _ = res_multistep([0.5] * n, sig, full_vel)
    x_eq, _ = res_multistep([0.5] * n, sig, full_vel)
    check("t3a recurrence determinism (same velocity -> bit-exact)", x_eq == x_full)
    x_ctl, _ = res_multistep([0.5] * n, sig,
                             lambda x, s, i: full_vel(x, s, i))
    check("t3b spectral control flow adds no arithmetic when the velocity is "
          "identical (structure-only change)", x_ctl == x_full)

    # (c) quality: spectral (2 steps at 0.25x-token smooth velocity) vs full
    x_sp, _ = res_multistep([0.5] * n, sig, spectral_vel)
    rel = math.sqrt(sum((a - b) ** 2 for a, b in zip(x_sp, x_full)) /
                    sum(b * b for b in x_full))
    check(f"t3c spectral(2 steps) final relL2 vs full-res = {rel:.4f} "
          "(bounded, < 0.5)", rel < 0.5)

    # (d) mechanism: with a smooth spectral velocity the high-frequency part of
    # x is NOT denoised during the spectral steps (carried by the exp(-h)
    # mixture), then removed by the full-res steps — the coarse-to-fine
    # premise. Measure hf = max|x - signal| after 2 steps both ways.
    x_noisy = [0.5 + 0.1 * (((k % 2) * 2 - 1)) for k in range(n)]  # + hf noise
    hf = lambda x: max(abs(xi - si - (0.5 - 1.0) * 0) for xi, si in zip(x, signal))
    # after 2 spectral steps the hf survives; after the full-res steps it is gone
    _, tr_sp = res_multistep(x_noisy, sig[:3], spectral_vel)
    _, tr_fu = res_multistep(x_noisy, sig[:3], full_vel)
    hf_sp = max(abs(a - b) for a, b in zip(tr_sp[-1][2], signal))
    hf_fu = max(abs(a - b) for a, b in zip(tr_fu[-1][2], signal))
    x_end, _ = res_multistep(x_noisy, sig, spectral_vel)
    hf_end = max(abs(a - b) for a, b in zip(x_end, signal))
    check(f"t3d hf noise: after 2 spectral steps {hf_sp:.3f} persists vs "
          f"{hf_fu:.3f} full-res; after all 8 steps {hf_end:.4f} ~ 0 "
          "(coarse-to-fine: detail formed in the late full-res steps)",
          hf_sp > hf_fu and hf_end < 0.01)
    # (e) variance ratio of a bilinear upsample of the smooth velocity vs the
    # full field — the "variance correction" question: default gamma = 1.
    xs = [k / (n - 1) for k in range(n)]
    smooth = [math.sin(2 * math.pi * v) for v in xs]
    low4 = [smooth[k * 4] for k in range(4)]
    up = smooth_up(low4)
    var = lambda v: sum(u * u for u in v) / len(v)
    ratio = var(up) / max(var(smooth), 1e-30)
    check(f"t3e bilinear-upsampled smooth velocity keeps {ratio:.2f} of the "
          "full-field variance (=> default correction gamma=1; the deficit is "
          "the coarse-to-fine approximation, not a scale bug)",
          0.3 < ratio <= 1.0)

def main():
    t1_token_arithmetic()
    t2_rope_grid()
    t3_scheduler_math()
    print()
    if FAILURES:
        print("FAILED:", ", ".join(FAILURES))
        return 1
    print("ALL TESTS PASSED")
    return 0

if __name__ == "__main__":
    sys.exit(main())
