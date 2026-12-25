# weight_converter.py — safetensors → tiled/preswizzled device layout (pure Python).
# Mirrors include/weight_converter.hpp / src/weight_converter.cpp. No GPU required.
import json
import struct
import sys


def dtype_size(dt):
    return {"F32": 4, "F16": 2, "BF16": 2, "F64": 8, "I8": 1, "U8": 1,
            "I64": 8, "I32": 4}.get(dt, 0)


def read_safetensors(path):
    with open(path, "rb") as f:
        buf = f.read()
    if len(buf) < 10:
        raise ValueError("file too small: " + path)
    hlen = struct.unpack("<Q", buf[:8])[0]
    if hlen == 0 or 8 + hlen > len(buf):
        raise ValueError("bad header length")
    header = json.loads(buf[8:8 + hlen].decode("utf-8"))
    data_base = 8 + hlen
    tensors = {}
    metadata = {}
    for name, spec in header.items():
        if name == "__metadata__":
            metadata = {k: str(v) for k, v in spec.items() if isinstance(v, str)}
            continue
        dt = spec["dtype"]
        shape = spec["shape"]
        off0, off1 = spec["data_offsets"]
        elems = 1
        for d in shape:
            elems *= d
        nbytes = elems * dtype_size(dt)
        if off1 - off0 != nbytes:
            raise ValueError("data_offsets mismatch for " + name)
        tensors[name] = {
            "dtype": dt, "shape": list(shape),
            "data": buf[data_base + off0:data_base + off1],
        }
    return tensors, metadata


def write_safetensors(path, tensors, metadata):
    # tensors: list of (name, {"dtype","shape","data":bytes})
    parts = ['{"__metadata__":{']
    first = True
    for k, v in metadata.items():
        if not first:
            parts.append(",")
        first = False
        parts.append(json.dumps(k) + ":" + json.dumps(v))
    parts.append("}")
    for name, t in tensors:
        if not first:
            parts.append(",")
        first = False
        parts.append(json.dumps(name) + ":{")
        parts.append('"dtype":' + json.dumps(t["dtype"]) + ",")
        parts.append('"shape":[' + ",".join(str(d) for d in t["shape"]) + "],")
        parts.append('"data_offsets\":[' + str(0) + "," + str(len(t["data"])) + "]")
        parts.append("}")
    parts.append("}")
    header = "".join(parts)
    while (8 + len(header)) % 8 != 0:
        header += " "
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(header)))
        f.write(header.encode("utf-8"))
        for _, t in tensors:
            f.write(t["data"])


def tile_int8_convrot(w, w_scale, tile_m=128, tile_k=64, preswizzle=True):
    N, K = w.shape
    n_tiles = (N + tile_m - 1) // tile_m
    k_tiles = (K + tile_k - 1) // tile_k
    Np = n_tiles * tile_m
    Kp = k_tiles * tile_k
    tiled = np.zeros((n_tiles, k_tiles, tile_m, tile_k), dtype=np.int8)
    for nt in range(n_tiles):
        for kt in range(k_tiles):
            for r in range(tile_m):
                g = nt * tile_m + r
                for c in range(tile_k):
                    k = kt * tile_k + c
                    v = w[g, k] if (g < N and k < K) else 0
                    tiled[nt, kt, r, c] = v
    if preswizzle:
        swizzled = np.zeros_like(tiled)
        for nt in range(n_tiles):
            for kt in range(k_tiles):
                for r in range(tile_m):
                    for c in range(tile_k):
                        phys_c = c ^ ((r >> 2) & 3)
                        swizzle_lo = (r >> 1) & 1
                        src_c = phys_c if not swizzle_lo else phys_c
                        swizzled[nt, kt, r, c] = tiled[nt, kt, r, src_c]
        tiled = swizzled
    scale = np.array(w_scale, dtype=np.float32)
    return tiled, scale


def inverse_tile(tiled, N, K, tile_m=128, tile_k=64, preswizzle=True):
    n_tiles, k_tiles, tm, tk = tiled.shape
    out = np.zeros((N, K), dtype=np.int8)
    for nt in range(n_tiles):
        for kt in range(k_tiles):
            for r in range(tm):
                g = nt * tile_m + r
                if g >= N:
                    continue
                for c in range(tk):
                    k = kt * tile_k + c
                    if k >= K:
                        continue
                    phys_c = c ^ ((r >> 2) & 3)
                    src_c = phys_c if preswizzle else c
                    out[g, k] = tiled[nt, kt, r, src_c]
    return out


if __name__ == "__main__":
    import numpy as np
    if len(sys.argv) < 3:
        print("usage: weight_converter.py <in.safetensors> <out.safetensors> [meta.json] [tile_m] [tile_k] [preswizzle]")
        sys.exit(2)
    tensors, metadata = read_safetensors(sys.argv[1])
    out_tensors = []
    for name, t in tensors.items():
        if t["dtype"] == "I8" and len(t["shape"]) == 2:
            arr = np.frombuffer(t["data"], dtype=np.int8).reshape(t["shape"])
            tiled, scale = tile_int8_convrot(arr, [],
                                             int(sys.argv[4]) if len(sys.argv) > 4 else 128,
                                             int(sys.argv[5]) if len(sys.argv) > 5 else 64,
                                             (len(sys.argv) > 6 and sys.argv[6] == "1"))
            out_tensors.append((name + ".weight",
                                {"dtype": "I8", "shape": list(tiled.shape),
                                 "data": tiled.tobytes()}))
            out_tensors.append((name + ".weight_scale",
                                {"dtype": "F32", "shape": [len(scale)],
                                 "data": scale.tobytes()}))
        else:
            out_tensors.append((name, t))
    out_path = sys.argv[2]
    meta_path = sys.argv[3] if len(sys.argv) > 3 else None
    write_safetensors(out_path, out_tensors, metadata)
    if meta_path:
        meta = {"tile_weights": True, "preswizzle": (len(sys.argv) > 6 and sys.argv[6] == "1"),
                "tile_m": int(sys.argv[4]) if len(sys.argv) > 4 else 128,
                "tile_k": int(sys.argv[5]) if len(sys.argv) > 5 else 64,
                "tensors_converted": len(tensors)}
        with open(meta_path, "w") as f:
            json.dump(meta, f)
    print("converted", len(tensors), "tensors ->", out_path)
