# p37_make_inputs.py — deterministic inputs for the Phase 37 gold parity runs.
# Bit-exact same generators as the Phase 15 harness (torch.randn seeds) and the
# Phase 28/29 tile driver (sin pattern) so the numbers are comparable.
# Usage: python p37_make_inputs.py <outdir>
import os, sys
import numpy as np
import torch
sys.path.insert(0, os.path.dirname(__file__))
from p15_common import write_bin

def video_sin(t, h, w, z=24):
    n = z * t * h * w
    return np.sin(0.007 * np.arange(n, dtype=np.float32)).astype(np.float32) * 0.5

def main():
    d = sys.argv[1]
    os.makedirs(d, exist_ok=True)
    # audio latents (comfy layout [1,32,2,T]) — Phase 15 generator: torch.randn(shape, generator seed=1)
    for t in (2, 39, 124):
        g = torch.Generator().manual_seed(1)
        z = torch.randn((1, 32, 2, t), generator=g, dtype=torch.float32).numpy() * 1.0
        write_bin(os.path.join(d, "audio_z_comfy_t%d.bin" % t), z)
    # audio latents xuan layout [1,2,32,T] (same values permuted)
    for t in (2, 39, 124):
        z = np.load(os.path.join(d, "audio_z_comfy_t%d.bin.npy")) if False else None
        p = os.path.join(d, "audio_z_comfy_t%d.bin" % t)
        with open(p, "rb") as f:
            shp = [int(x) for x in f.readline().split()]
            a = np.frombuffer(f.read(), dtype=np.float32).reshape(shp)
        write_bin(os.path.join(d, "audio_z_xuan_t%d.bin" % t), np.transpose(a, (0, 2, 1, 3)).copy())
    # video: tile (t=7,h=16,w=16) raw/final; and still (t=1,h=1,w=1), t=2 2x2, 32x48 (t=2)
    cases = [("v_sin_t7_h16_w16", 7, 16, 16), ("v_sin_t1_h1_w1", 1, 1, 1),
             ("v_sin_t2_h2_w2", 2, 2, 2), ("v_sin_t2_h32_w48", 2, 32, 48)]
    for name, t, h, w in cases:
        write_bin(os.path.join(d, name + ".bin"), video_sin(t, h, w).reshape(1, 24, t, h, w))
    # video gold inputs: torch.randn((1,24,t,h,w)) seed 1 (Phase 15 generator)
    gcases = [("v_rn_t7_h16_w16", 7, 16, 16), ("v_rn_t1_h1_w1", 1, 1, 1),
              ("v_rn_t2_h2_w2", 2, 2, 2), ("v_rn_t2_h32_w48", 2, 32, 48)]
    for name, t, h, w in gcases:
        g = torch.Generator().manual_seed(1)
        z = torch.randn((1, 24, t, h, w), generator=g, dtype=torch.float32).numpy()
        write_bin(os.path.join(d, name + ".bin"), z)
    print("wrote inputs to", d)

if __name__ == "__main__":
    main()
