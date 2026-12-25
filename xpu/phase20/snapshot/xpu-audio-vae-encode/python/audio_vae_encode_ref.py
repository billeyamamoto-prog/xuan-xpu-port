#!/usr/bin/env python3
# audio_vae_encode_ref.py — xuan MiniMaxAudioVAE DAC encoder host reference (stdlib only).
#
# Scalar FP32 reference encode for shape/relL2 validation vs ComfyUI gold latent.
# Mirrors the SYCL pipeline in src/sycl_kernels.cpp:
#   waveform [B, S=2, T] -> pad -> conv_in -> [downsample + AMPBlock] x N ->
#   conv_out -> RVQ quantizer -> AttnProjection -> norm -> latent [B, C, S, Ta]
#
# No GPU, no DPC++, no numpy (pure Python lists) so it runs anywhere.
# Original code, Apache-2.0, derivative of xuan src/codecs/audio_vae/ encoder.
# Public information only; no ComfyUI code copied.

from typing import List, Tuple


def ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def pad1d(x: List[List[List[float]]], pad_left: int, pad_right: int) -> List[List[List[float]]]:
    # x: [B, C, L] -> [B, C, L+pad_left+pad_right]
    out = []
    for b in range(len(x)):
        cb = []
        for c in range(len(x[b])):
            row = [0.0] * pad_left + list(x[b][c]) + [0.0] * pad_right
            cb.append(row)
        out.append(cb)
    return out


def conv1d(x: List[List[List[float]]], w: List[List[List[float]]],
           b: List[float], stride: int, padding: int, dilation: int) -> List[List[List[float]]]:
    # x: [B, Ci, Li], w: [Co, Ci, k], b: [Co] -> [B, Co, Lo]
    B, Ci, Li = len(x), len(x[0]), len(x[0][0])
    Co, _, k = len(w), len(w[0]), len(w[0][0])
    Lo = (Li + 2 * padding - dilation * (k - 1) - 1) // stride + 1
    out = [[[0.0] * Lo for _ in range(Co)] for _ in range(B)]
    for bb in range(B):
        for oc in range(Co):
            acc0 = b[oc] if b else 0.0
            for lo in range(Lo):
                acc = acc0
                ls = lo * stride - padding
                for kk in range(k):
                    li = ls + kk * dilation
                    if li < 0 or li >= Li:
                        continue
                    for ic in range(Ci):
                        acc += x[bb][ic][li] * w[oc][ic][kk]
                out[bb][oc][lo] = acc
    return out


def downsample_kaiser(x: List[List[List[float]]], filt: List[float],
                      ratio: int, k: int) -> List[List[List[float]]]:
    # x: [B, C, Li] -> [B, C, Li//ratio], convolve filt then decimate
    B, C, Li = len(x), len(x[0]), len(x[0][0])
    Lo = Li // ratio
    half = k // 2
    out = [[[0.0] * Lo for _ in range(C)] for _ in range(B)]
    for bb in range(B):
        for cc in range(C):
            for lo in range(Lo):
                center = lo * ratio
                acc = 0.0
                for kk in range(k):
                    li = center + (kk - half)
                    if 0 <= li < Li:
                        acc += x[bb][cc][li] * filt[kk]
                out[bb][cc][lo] = acc
    return out


def upsample_kaiser(x: List[List[List[float]]], filt: List[float],
                    ratio: int, k: int) -> List[List[List[float]]]:
    # x: [B, C, Li] -> [B, C, Li*ratio], zero-insert then convolve filt
    B, C, Li = len(x), len(x[0]), len(x[0][0])
    Lo = Li * ratio
    half = k // 2
    out = [[[0.0] * Lo for _ in range(C)] for _ in range(B)]
    for bb in range(B):
        for cc in range(C):
            for lo in range(Lo):
                li = lo // ratio
                off = lo % ratio
                acc = 0.0
                for kk in range(k):
                    lik = li + (kk - half)
                    if 0 <= lik < Li:
                        acc += x[bb][cc][lik] * filt[kk * ratio + off]
                out[bb][cc][lo] = acc
    return out


def snake_beta(x: List[List[List[float]]], exp_alpha: List[float],
               inv_exp_beta: List[float]) -> List[List[List[float]]]:
    import math
    # x: [B, C, L] -> y = x / sinh(exp_alpha[c]*x) * exp(inv_exp_beta[c])
    B, C, L = len(x), len(x[0]), len(x[0][0])
    out = [[[0.0] * L for _ in range(C)] for _ in range(B)]
    for b in range(B):
        for c in range(C):
            a = exp_alpha[c]
            ieb = inv_exp_beta[c]
            for t in range(L):
                v = x[b][c][t]
                sinh_ax = (math.exp(a * v) - math.exp(-a * v)) * 0.5
                out[b][c][t] = v if sinh_ax == 0.0 else (v / sinh_ax) * ieb
    return out


def ampblock(x: List[List[List[float]]], down_filt: List[float], up_filt: List[float],
             exp_alpha: List[float], inv_exp_beta: List[float],
             w1: List[List[List[float]]], b1: List[float],
             w2: List[List[List[float]]], b2: List[float],
             k: int, up_k: int, down_k: int, num_kernels: int) -> List[List[List[float]]]:
    # AMPBlock residual: y = x + (1/num_kernels) * sum_j resblock_j(x)
    # resblock_j: act1d(downsample(x)) -> conv1d -> act1d -> conv1d
    # act1d: upsample(2x) -> snake_beta -> downsample(2x)
    B, C, L = len(x), len(x[0]), len(x[0][0])
    # downsample 2x
    xd = downsample_kaiser(x, down_filt, 2, down_k)
    xd = snake_beta(xd, exp_alpha, inv_exp_beta)
    xa = upsample_kaiser(xd, up_filt, 2, up_k)  # act1d(x) [B,C,L]
    # conv1
    y1 = conv1d(xa, w1, b1, 1, k // 2, 1)
    # act1d(conv1)
    y1d = downsample_kaiser(y1, down_filt, 2, down_k)
    y1d = snake_beta(y1d, exp_alpha, inv_exp_beta)
    y1a = upsample_kaiser(y1d, up_filt, 2, up_k)
    # conv2
    y2 = conv1d(y1a, w2, b2, 1, k // 2, 1)
    # y = x + y2 / num_kernels
    out = [[[x[b][c][t] + y2[b][c][t] / num_kernels for t in range(L)]
            for c in range(C)] for b in range(B)]
    return out


def quantizer_rvq(quant_in: List[List[List[float]]],
                  codebook: List[List[List[float]]],
                  num_quantizers: int, codebook_size: int, codebook_dim: int):
    # quant_in: [B, latent_dim, Ta] split into num_quantizers chunks of codebook_dim
    # codebook: [num_quantizers, codebook_size, codebook_dim]
    # -> codes [B, num_quantizers, Ta] int, quant_out [B, latent_dim, Ta]
    import math
    B = len(quant_in)
    latent_dim = len(quant_in[0])
    Ta = len(quant_in[0][0])
    dim_per_q = latent_dim // num_quantizers
    assert dim_per_q == codebook_dim, "dim_per_q != codebook_dim"
    codes = [[[0] * Ta for _ in range(num_quantizers)] for _ in range(B)]
    quant_out = [[[0.0] * Ta for _ in range(latent_dim)] for _ in range(B)]
    for b in range(B):
        for qq in range(num_quantizers):
            cb = codebook[qq]
            for t in range(Ta):
                qin = [quant_in[b][qq * codebook_dim + d][t] for d in range(codebook_dim)]
                best_k, best_dist = 0, None
                for kk in range(codebook_size):
                    dist = sum((qin[d] - cb[kk][d]) ** 2 for d in range(codebook_dim))
                    if best_dist is None or dist < best_dist:
                        best_dist = dist
                        best_k = kk
                codes[b][qq][t] = best_k
                cbk = cb[best_k]
                for d in range(codebook_dim):
                    quant_out[b][qq * codebook_dim + d][t] = cbk[d]
    return codes, quant_out


def attn_projection(x: List[List[List[float]]], w: List[List[float]],
                    b: List[float]) -> List[List[List[float]]]:
    # x: [B, latent_dim, Ta], w: [latent_channels, latent_dim] -> [B, C, Ta]
    B, latent_dim, Ta = len(x), len(x[0]), len(x[0][0])
    C = len(w)
    out = [[[0.0] * Ta for _ in range(C)] for _ in range(B)]
    for bb in range(B):
        for oc in range(C):
            acc = b[oc] if b else 0.0
            for t in range(Ta):
                v = acc
                for ic in range(latent_dim):
                    v += x[bb][ic][t] * w[oc][ic]
                out[bb][oc][t] = v
    return out


def norm_latent(x: List[List[List[float]]], mean: List[float],
                std_: List[float]) -> List[List[List[float]]]:
    # y[b, c, t] = (x[b, c, t] - mean[c]) / std[c]
    B, C, Ta = len(x), len(x[0]), len(x[0][0])
    out = [[[0.0] * Ta for _ in range(C)] for _ in range(B)]
    for b in range(B):
        for c in range(C):
            s = std_[c] if std_[c] != 0.0 else 1.0
            for t in range(Ta):
                out[b][c][t] = (x[b][c][t] - mean[c]) / s
    return out


def encode_ref(waveform: List[List[List[float]]], cfg: dict,
               weights: dict) -> Tuple[List[List[List[List[float]]]], dict]:
    # waveform: [B, S=2, T] -> latent [B, C, S, Ta]
    # cfg: encoder config dict; weights: dict of numpy-style nested lists
    B = len(waveform)
    S = len(waveform[0])
    T = len(waveform[0][0])
    hop = cfg["hop_length"]
    Ta = ceil_div(T, hop)
    bs = B * S  # flatten stereo into batch

    # Flatten stereo: [B, S, T] -> [bs, 1, T]
    x = [[[waveform[b][s][t] for t in range(T)] for s in range(S)] for b in range(B)]
    x_flat = [[x[b][s]] for b in range(B) for s in range(S)]  # [bs, 1, T]

    # pad
    x_flat = pad1d(x_flat, 3, 3)  # [bs, 1, T+6]
    T_pad = T + 6

    # enc_conv_in [1 -> enc_dim]
    w_in = weights["enc_conv_in.weight"]; b_in = weights.get("enc_conv_in.bias", [0.0]*len(w_in))
    x_flat = conv1d(x_flat, w_in, b_in, 1, 3, 1)  # [bs, enc_dim, T_pad]

    # downsample stages + AMPBlock
    rates = cfg["downsample_rates"]
    down_ws = weights["downs.weight"]  # list per stage
    for i, rate in enumerate(rates):
        w = down_ws[i]
        Ci = len(w[0]); Co = len(w); k = len(w[0][0])
        b = weights.get("downs.bias", [])[i] if "downs.bias" in weights else [0.0]*Co
        x_flat = conv1d(x_flat, w, b, rate, k // 2, 1)  # downsample
        # AMPBlock
        x_flat = ampblock(x_flat, weights["down_filt"], weights["up_filt"],
                          weights["exp_alpha"], weights["inv_exp_beta"],
                          weights["amp.w1"][i], weights["amp.b1"][i],
                          weights["amp.w2"][i], weights["amp.b2"][i],
                          k, 12, 12, cfg["num_kernels"])

    # enc_conv_out [ch_final -> D]
    w_out = weights["enc_conv_out.weight"]; b_out = weights.get("enc_conv_out.bias", [0.0]*len(w_out))
    x_flat = conv1d(x_flat, w_out, b_out, 1, 1, 1)  # [bs, D, Ta]

    # RVQ quantizer
    cb = weights["quantizer.codebook"]
    codes, quant_out = quantizer_rvq(x_flat, cb, cfg["num_quantizers"],
                                     cfg["codebook_size"], cfg["codebook_dim"])

    # AttNProjection [D -> C]
    w_ap = weights["attn_proj.weight"]; b_ap = weights.get("attn_proj.bias", [0.0]*len(w_ap))
    attn_out = attn_projection(quant_out, w_ap, b_ap)  # [bs, C, Ta]

    # norm
    normed = norm_latent(attn_out, weights["latents_mean"], weights["latents_std"])

    # reshape [bs, C, Ta] -> [B, C, S, Ta]
    out = [[[[0.0] * Ta for _ in range(S)] for _ in range(C)] for _ in range(B)]
    for b in range(B):
        for c in range(C):
            for s in range(S):
                for t in range(Ta):
                    out[b][c][s][t] = normed[b * S + s][c][t]

    info = {"codes": codes, "Ta": Ta, "bs": bs}
    return out, info


def rel_l2(a: List, b: List) -> float:
    sa = sb = 0.0
    def flatten(x):
        if isinstance(x, list):
            for v in x:
                yield from flatten(v)
        else:
            yield x
    fa = list(flatten(a)); fb = list(flatten(b))
    for va, vb in zip(fa, fb):
        sa += va * va
        sb += (va - vb) ** 2
    return (sb / sa) ** 0.5 if sa > 0 else 0.0


if __name__ == "__main__":
    import math
    # Smoke test: random tiny config
    cfg = {
        "hop_length": 8,
        "downsample_rates": [2, 2, 2],
        "num_kernels": 1,
        "num_quantizers": 2,
        "codebook_size": 4,
        "codebook_dim": 4,
        "latent_channels": 2,
        "latent_dim": 8,
    }
    B, S, T = 1, 2, 32  # Ta = 4
    weights = {
        "enc_conv_in.weight": [[[0.1]*7]],
        "enc_conv_in.bias": [0.0],
        "downs.weight": [
            [[[0.1]*3]],  # stage 0 [1,1,3]
            [[[0.1]*3]],
            [[[0.1]*3]],
        ],
        "down_filt": [0.1]*12,
        "up_filt": [0.1]*12,
        "exp_alpha": [1.0],
        "inv_exp_beta": [1.0],
        "amp.w1": [[[[0.1]*3]]],
        "amp.b1": [0.0],
        "amp.w2": [[[[0.1]*3]]],
        "amp.b2": [0.0],
        "enc_conv_out.weight": [[[0.1]*3]*8],  # [8,1,3]
        "enc_conv_out.bias": [0.0]*8,
        "quantizer.codebook": [[[0.1]*4]*4, [[0.1]*4]*4],  # [2,4,4]
        "attn_proj.weight": [[0.1]*8]*2,  # [2,8]
        "attn_proj.bias": [0.0, 0.0],
        "latents_mean": [0.0, 0.0],
        "latents_std": [1.0, 1.0],
    }
    waveform = [[[0.1 * (t % 7) for t in range(T)] for s in range(S)] for b in range(B)]
    latent, info = encode_ref(waveform, cfg, weights)
    print("latent shape: [%d, %d, %d, %d]" % (B, cfg["latent_channels"], S, info["Ta"]))
    print("Ta =", info["Ta"], "expected", ceil_div(T, cfg["hop_length"]))
    assert info["Ta"] == ceil_div(T, cfg["hop_length"])
    print("OK reference encode smoke test")
