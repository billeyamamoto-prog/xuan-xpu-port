# p31_make_wave.py — generate the deterministic synth waveform used by the smoke
# drivers (same LCG as smoke_audio_encode_p31.cpp) and save as binary with a
# shape header (numpy "shape\n" + f32), for gold encode and compare.
import sys, numpy as np
def synth(n, seed=1, amp=1.0):
    x = (seed * 2654435761 + 12345) & 0xFFFFFFFF
    out = np.empty(n, dtype=np.float32)
    for i in range(n):
        x = (x * 1664525 + 1013904223) & 0xFFFFFFFF
        u = ((x >> 8) & 0xFFFFFF) / 16777216.0
        out[i] = amp * (2.0 * u - 1.0)
    return out
if __name__ == "__main__":
    samples = int(sys.argv[1]); out = sys.argv[2]
    a = synth(2 * samples, 1, 1.0).reshape(1, 2, samples)  # [B=1, S=2, T]
    with open(out, "wb") as f:
        f.write((" ".join(str(int(d)) for d in a.shape) + "\n").encode())
        f.write(np.ascontiguousarray(a, dtype=np.float32).tobytes())
    print("wrote", out, a.shape)
