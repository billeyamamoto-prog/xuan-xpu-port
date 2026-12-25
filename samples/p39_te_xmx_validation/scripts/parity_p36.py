#!/usr/bin/env python3
"""Phase 36: parity metric (relL2 / maxabs / corr / finite) between an f32
output file [S, 5120] and a Phase 26 gold npz (hidden_f32). Read-only numpy
from the owner venv. Usage:

  python parity_p36.py <ours.f32> <gold.npz> [out.json]
"""
import io
import json
import sys
import zipfile

import numpy as np


def load_npz(path):
    z = zipfile.ZipFile(path)
    out = {}
    for n in z.namelist():
        if n.endswith(".npy"):
            out[n[:-4]] = np.load(io.BytesIO(z.read(n)), allow_pickle=True)
    return out


def main():
    ours_path, gold_path = sys.argv[1], sys.argv[2]
    g = load_npz(gold_path)
    gold = np.asarray(g["hidden_f32"]).astype(np.float64).reshape(-1)
    ours = np.fromfile(ours_path, dtype=np.float32).astype(np.float64)
    n = min(ours.size, gold.size)
    ours, gold = ours[:n], gold[:n]
    assert n == gold.size, f"size mismatch ours={ours.size} gold={gold.size}"
    diff = ours - gold
    rel_l2 = float(np.sqrt(np.sum(diff * diff) / np.sum(gold * gold)))
    maxabs = float(np.max(np.abs(diff)))
    corr = float(np.corrcoef(ours, gold)[0, 1])
    res = {
        "n": int(n),
        "relL2": rel_l2,
        "maxabs": maxabs,
        "corr": corr,
        "ours_finite": bool(np.all(np.isfinite(ours))),
        "gold_finite": bool(np.all(np.isfinite(gold))),
        "ours_rms": float(np.sqrt(np.mean(ours * ours))),
        "gold_rms": float(np.sqrt(np.mean(gold * gold))),
    }
    print(json.dumps(res, indent=1))
    if len(sys.argv) > 3:
        with open(sys.argv[3], "w") as f:
            json.dump(res, f, indent=1)


if __name__ == "__main__":
    main()
