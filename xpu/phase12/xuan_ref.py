#!/usr/bin/env python3
# xuan-exact Spark/Sol selection reference (torch CPU) for like-for-like compare
# with the SYCL impl (xpu/phase12/attn_spark_xpu.cpp):
#   ordered-fp16 proxy scores; topk = rint(clamp(r)*ns) then xuan's
#   max(1, min(topk, NK-1)) (cap_topk=False: no cap => topk=NK => all exact);
#   threshold = k_select-th largest ordered score over ALL non-sink blocks
#   (xuan does NOT mask diag in the histogram) then exact = diag|sink|u>=thr;
#   tail pooled (m_tail, l_tail, o_tail from v_blk_sum) merged in exp2.
# NOTE: differs from xpu/phase10/spark_ref.py which masks diag before top-k.
import math, sys, os
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spark_ref import dense_attention
B = 64


def ord16(x):
    return x.to(torch.float16).float()


def spark_attention_xuan(q, k, v, topk_ratio=0.2, sink0=0, sink1=0, include_tail=True,
                         scale=None, cap_topk=True):
    H, S, D = q.shape
    if scale is None:
        scale = 1.0 / math.sqrt(D)
    nq = (S + B - 1) // B
    nk = nq

    def bmean(x):
        # mean over the REAL rows of each block (xuan: inv_len = 1/valid_len)
        pad = torch.zeros(H, nq * B, D); pad[:, :S] = x
        t = pad.reshape(H, nq, B, D).sum(dim=2)
        lens = torch.clamp(torch.tensor(S) - torch.arange(nq) * B, max=B).float()
        return t / lens.view(1, nq, 1)
    qm = bmean(q); km = bmean(k)
    kmean = k.mean(dim=1, keepdim=True); kmc = km - kmean
    vpad = torch.zeros(H, nk * B, D); vpad[:, :S] = v
    vsum = vpad.reshape(H, nk, B, D).sum(dim=2)
    s_blk = ord16((qm @ kmc.transpose(1, 2)) * (scale * 1.4426950408889634))
    sink0c = max(0, sink0); sink1c = min(nk, sink1)
    n_sink = max(0, sink1c - sink0c); ns = nk - n_sink
    topk = int(round(max(0.0, min(1.0, topk_ratio)) * ns))
    if nk > 1:
        topk = max(1, min(topk, nk - 1)) if cap_topk else max(0, min(topk, nk))
    else:
        topk = 0
    ks = min(topk, ns)
    kb = torch.arange(nk); qb = torch.arange(nq)[:, None]
    is_diag = (kb[None, :] - qb).abs() <= 1
    is_sink = ((kb >= sink0c) & (kb < sink1c)) if n_sink > 0 else torch.zeros(nk, dtype=torch.bool)
    diag3 = is_diag[None].expand(H, nq, nk)
    sink3 = is_sink[None, None].expand(H, nq, nk)
    if ks >= ns:
        topk_mask = torch.ones(H, nq, nk, dtype=torch.bool)
    elif ks > 0:
        s_ns = s_blk.masked_fill(sink3, float('-inf'))
        kth = s_ns.sort(dim=-1, descending=True).values[:, :, ks - 1].unsqueeze(-1)
        topk_mask = s_ns >= kth
    else:
        topk_mask = torch.zeros(H, nq, nk, dtype=torch.bool)
    exact = diag3 | sink3 | topk_mask
    tail = ~exact
    out = torch.zeros(H, S, D)
    for h in range(H):
        for qbi in range(nq):
            lo, hi = qbi * B, min(S, (qbi + 1) * B)
            qr = q[h, lo:hi]
            ex = exact[h, qbi].nonzero(as_tuple=True)[0]
            if ex.numel():
                kk = torch.cat([k[h, int(b) * B:min(S, (int(b) + 1) * B)] for b in ex])
                vv = torch.cat([v[h, int(b) * B:min(S, (int(b) + 1) * B)] for b in ex])
                # log2 units throughout (xuan kernel: exp2 with scale*log2e),
                # consistent with the log2-scaled proxy scores / tail (the
                # phase-10 spark_ref.py merges natural-log exact m with
                # log2-scaled tail u - see XPU_PORT_PHASE12.md note).
                lg = (qr @ kk.T) * (scale * math.log2(math.e))
                m = lg.max(-1, keepdim=True).values
                p = torch.exp2(lg - m); l = p.sum(-1, keepdim=True); o = p @ vv
            else:
                m = torch.full((qr.shape[0], 1), float('-inf'))
                l = torch.zeros(qr.shape[0], 1); o = torch.zeros(qr.shape[0], D)
            if include_tail:
                tm = tail[h, qbi]
                if tm.any():
                    u = s_blk[h, qbi, tm]; idx = tm.nonzero(as_tuple=True)[0]
                    blen = torch.clamp(S - idx * B, max=B).float()
                    mt = u.max(); w = torch.exp2(u - mt); lt = (w * blen).sum()
                    ot = (w[:, None] * vsum[h, tm]).sum(0)
                    ms = torch.maximum(m, mt.reshape(1, 1))
                    a = torch.exp2(m - ms); b = torch.exp2(mt - ms)
                    o = o * a + b * ot.unsqueeze(0); l = l * a + b * lt; m = ms
            out[h, lo:hi] = o / l
    return out


if __name__ == "__main__":
    g = torch.Generator("cpu").manual_seed(0)
    S = int(sys.argv[1]) if len(sys.argv) > 1 else 256
    H = int(sys.argv[2]) if len(sys.argv) > 2 else 8
    q = torch.randn(H, S, 128, generator=g); k = torch.randn(H, S, 128, generator=g); v = torch.randn(H, S, 128, generator=g)
    ref = dense_attention(q, k, v)
    for r in (1.0, 0.5, 0.2, 0.1):
        for cap in (True, False):
            got = spark_attention_xuan(q, k, v, topk_ratio=r, cap_topk=cap)
            d = float((got - ref).norm() / ref.norm())
            print(f"S={S} H={H} r={r} cap={cap}: relL2 vs dense {d:.4e}")
