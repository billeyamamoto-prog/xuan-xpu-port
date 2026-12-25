# p15_common.py — raw tensor I/O helpers for the phase-15 AV/VD harness (Apache-2.0).
import numpy as np

def write_bin(path, arr):
    arr = np.ascontiguousarray(arr, dtype=np.float32)
    with open(path, "wb") as f:
        f.write((" ".join(str(int(d)) for d in arr.shape) + "\n").encode())
        f.write(arr.tobytes())

def read_bin(path):
    with open(path, "rb") as f:
        line = f.readline().decode().strip()
        shape = [int(x) for x in line.split()]
        data = np.frombuffer(f.read(), dtype=np.float32)
    return data.reshape(shape)
