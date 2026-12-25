#!/usr/bin/env python3
"""Phase-10 Spark/Sol (xuan semantics) reference prototype — torch (CPU), original.

Implements the *xuan-style* Spark/Sol block-sparse attention contract from
src/kernels/attn_spark_wmma.hip + attn_common.hpp (read-only semantics; no code
copied):
  block size 64 (kAttnBc); NQ = ceil(S/64), NK = ceil(S/64).
  s_blk[h,qb,kb] = (q_blk_mean[h,qb] . k_blk_mean[h,kb] centred) * scale*log2e
  exact blocks: diagonal |kb - qb| <= 1, sink blocks [sink0, sink1), and the
    top-k by ordered-fp16 threshold: k_select = min(rint(topk_ratio*(NK-n_sink)), n_non_sink)
  tail (non-selected blocks): pooled block weights w = exp2(u - m_tail) with
    l_tail = sum len_i*w_i, o_tail = sum w_i * v_blk_sum_i (V block sum)
  main: exact attention over the selected blocks' KV tokens only, online-softmax
    merged with (m_tail, l_tail, o_tail) tail.
This module is a *quality* reference (dense attention vs xuan-Spark attention
on the same q,k,v tensors); it is not the XMX kernel.  Input q,k,v are
[heads, S, 128] fp32 tensors.
SPDX-License-Identifier: Apache-2.0
"""
import math
import torch

B = 64


def _block_mean(x):
    # x [H, S, D] -> [H, NQ, D] mean over 64-row blocks (last partial block: mean of its real rows)
    H, S, D = x.shape
    nq = (S + B - 1) // B
    pad = torch.zeros(H, nq * B, D, dtype=torch.float32)
    pad[:, :S] = x
    m = pad.reshape(H, nq, B, D).mean(dim=2)
    return m, nq


def spark_attention(q, k, v, topk_ratio=0.2, sink0=0, sink1=0, include_tail=True, scale=None):
    """q,k,v [H, S, D] fp32; returns out [H, S, D] fp32 (xuan-Spark approximation of dense SDPA)."""
    H, S, D = q.shape
    if scale is None:
        scale = 1.0 / math.sqrt(D)
    nq = (S + B - 1) // B
    nk = nq
    qm, _ = _block_mean(q)                                   # [H, nq, D]
    km, _ = _block_mean(k)                                   # [H, nk, D]
    k_mean = k.mean(dim=1, keepdim=True)                     # [H, 1, D]
    kmc = km - k_mean                                        # centred k block means
    # block v sum: sum over block rows of v (used by the pooled tail)
    vsum = torch.zeros(H, nk, D)
    vpad = torch.zeros(H, nk * B, D)
    vpad[:, :S] = v
    vsum = vpad.reshape(H, nk, B, D).sum(dim=2)
    # proxy scores (fp32; xuan stores them as ordered-fp16 uint16 — order-preserving)
    s_blk = (qm @ kmc.transpose(1, 2)) * (scale * 1.4426950408889634)   # [H, nq, nk]
    n_sink = sink1 - sink0
    n_non_sink = nk - n_sink
    topk = int(round(max(0.0, min(1.0, topk_ratio)) * n_non_sink))
    k_select = min(topk, n_non_sink)
    # per-q-block selection masks [H, nq, nk]: diag ±1 | sink | top-k over non-sink
    kb = torch.arange(nk)
    qb = torch.arange(nq)[:, None]
    is_diag = (kb[None, :] - qb).abs() <= 1
    is_sink = (kb >= sink0) & (kb < sink1) if n_sink > 0 else torch.zeros(nk, dtype=torch.bool)
    s_ns = s_blk.clone()
    ns_mask = ~(is_diag[None] | is_sink[None].expand(nq, nk)[None])   # [1?, nq, nk]
    ns_mask3 = is_diag[None].expand(H, nq, nk) | is_sink[None, None].expand(H, nq, nk)
    s_ns = s_ns.masked_fill(ns_mask3, float('-inf'))
    if k_select > 0:
        # threshold = k_select-th largest non-sink score per (h,qb)
        vals = s_ns.reshape(H, nq, nk)
        kth = vals.sort(dim=-1, descending=True).values[:, :, k_select - 1].unsqueeze(-1)
        topk_mask = vals >= kth
    else:
        topk_mask = torch.zeros(H, nq, nk, dtype=torch.bool)
    exact = is_diag[None].expand(H, nq, nk) | is_sink[None, None].expand(H, nq, nk) | topk_mask
    tail_mask = ~exact
    out = torch.zeros(H, S, D)
    # tail pooled quantities per (h,qb): m_tail (max of selected-tail scores), l_tail, o_tail
    # online softmax with exact block attention + tail merge
    for h in range(H):
        for qbi in range(nq):
            lo, hi = qbi * B, min(S, (qbi + 1) * B)
            qb_rows = q[h, lo:hi]                             # [b, D]
            # exact blocks: gather rows of those blocks
            ex = exact[h, qbi].nonzero(as_tuple=True)[0]
            if ex.numel() > 0:
                kv_rows = torch.cat([torch.arange(int(b) * B, min(S, (int(b) + 1) * B)) for b in ex])
                kr = k_h = None
                kk = k[h].index_select(0, kv_rows)
                vv = v[h].index_select(0, kv_rows)
                logits = (qb_rows @ kk.T) * scale
                m = logits.max(dim=-1, keepdim=True).values
                p = torch.exp(logits - m)
                l = p.sum(dim=-1, keepdim=True)
                o = (p @ vv)
            else:
                m = torch.full((qb_rows.shape[0], 1), float('-inf'))
                l = torch.zeros(qb_rows.shape[0], 1)
                o = torch.zeros(qb_rows.shape[0], D)
            if include_tail:
                tm = tail_mask[h, qbi]
                if tm.any():
                    u = s_blk[h, qbi, tm]                      # [nt] fp32 log2-scaled block scores
                    vsum_t = vsum[h, tm]                       # [nt, D]
                    lens = torch.clamp(torch.tensor([S - int(b) * B for b in tm.nonzero(as_tuple=True)[0]]) if False else
                                       torch.clamp(torch.arange(1, 1) + 0, max=1), min=1)  # placeholder replaced below
                    # real block lengths: min(B, S - kb*B)
                    idx = tm.nonzero(as_tuple=True)[0]
                    blen = torch.clamp(S - idx * B, max=B).float()
                    m_t = u.max()
                    w = torch.exp2(u - m_t)                    # [nt]
                    l_t = (w * blen).sum()
                    o_t = (w[:, None] * vsum_t).sum(dim=0)     # [D]
                    # merge: (m, l, o) with tail (m_t log2 / l_t / o_t)
                    # note the tail o_t is sum w*v_sum (not normalized) so the merged
                    # output = (exp2(m-m2)*o + exp2(m_t-m2)*o_t) / (exp2(m-m2)*l + exp2(m_t-m2)*l_t)
                    m_s = torch.maximum(m, m_t.reshape(1, 1))
                    a = torch.exp2(m - m_s)
                    b = torch.exp2(m_t - m_s)
                    o = o * a + b * o_t.unsqueeze(0)
                    l = l * a + b * l_t
                    m = m_s
                    out[h, lo:hi] = (o / l).to(out.dtype)
                    continue
            out[h, lo:hi] = (o / l).to(out.dtype)
    return out


def dense_attention(q, k, v, scale=None):
    H, S, D = q.shape
    if scale is None:
        scale = 1.0 / math.sqrt(D)
    logits = torch.einsum('hsd,htd->hst', q, k) * scale
    return torch.softmax(logits, dim=-1) @ v


if __name__ == "__main__":
    torch.manual_seed(0)
    H, S, D = 56, 1024, 128
    q = torch.randn(H, S, D); k = torch.randn(H, S, D); v = torch.randn(H, S, D)
    ref = dense_attention(q, k, v)
    for r in (1.0, 0.5, 0.2, 0.1):
        got = spark_attention(q, k, v, topk_ratio=r, include_tail=True)
        rel = (got - ref).norm() / ref.norm()
        print(f"topk_ratio={r}: relL2 {float(rel):.4e}  (exact-only fraction ~{1.0 - (1-r):.2f})")
