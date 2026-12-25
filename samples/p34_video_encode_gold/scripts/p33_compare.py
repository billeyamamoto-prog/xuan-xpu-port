# Phase 33 helper: compare a GPU raw-moments bin (written by smoke_video_encode_p33 --out)
# against a torch oracle json (p32_oracle.py output) and print relL2/maxabs.
import struct, json, math, sys

def load_bin(p):
    raw = open(p, "rb").read()
    nl = raw.index(b"\n")
    data = raw[nl + 1:]
    n = len(data) // 4
    hdr = [int(x) for x in raw[:nl].split()]
    return hdr, struct.unpack("<%df" % n, data[: n * 4])

def rel(a, b):
    num = den = mx = 0.0
    for x, y in zip(a, b):
        d = x - y
        num += d * d
        den += y * y
        mx = max(mx, abs(d))
    return math.sqrt(num / den), mx

if __name__ == "__main__":
    hdr, g = load_bin(sys.argv[1])
    tor = json.load(open(sys.argv[2]))
    r, m = rel(g, tor["values"])
    print("gpu shape", hdr, "torch shape", tor["out"], "n", len(g), len(tor["values"]))
    print("relL2=%.4e maxabs=%.4e" % (r, m))
