#!/usr/bin/env python3
"""Phase-10 Spark/Sol quality check on the REAL layer-0 q/k/v of the H3 model
(dumped from the p6 stage dump xp_qkv_rope.bf16, S=884, 56 heads).

Compares dense attention (fp32 torch SDPA) with the xuan-Spark/Sol approximation
(spark_ref.spark_attention) for topk_ratio 1.0 / 0.5 / 0.2 / 0.1.
SPDX-License-Identifier: Apache-2.0
"""
import sys, os, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from spark_ref import spark_attention, dense_attention

path = sys.argv[1]
H, D = 56, 128
raw = np.fromfile(path, dtype=np.uint16).astype(np.uint32) << 16
raw = raw.view(np.float32)
inner = H * D
S = raw.size // (3 * inner)
qkv = raw.reshape(S, 3, H, D)
q = torch.from_numpy(qkv[:, 0].astype(np.float32)).permute(1, 0, 2).contiguous()  # [H,S,D]
k = torch.from_numpy(qkv[:, 1].astype(np.float32)).permute(1, 0, 2).contiguous()
v = torch.from_numpy(qkv[:, 2].astype(np.float32)).permute(1, 0, 2).contiguous()
print("S", S, "q absmax", float(q.abs().max()), "k absmax", float(k.abs().max()), "v absmax", float(v.abs().max()))
ref = dense_attention(q, k, v)
for r in (1.0, 0.5, 0.2, 0.1):
    got = spark_attention(q, k, v, topk_ratio=r, include_tail=True)
    rel = float((got - ref).norm() / ref.norm())
    cos = float((got.flatten() @ ref.flatten()) / (got.norm() * ref.norm()))
    print(f"topk_ratio={r}: relL2 {rel:.4e} cos {cos:.6f}")
