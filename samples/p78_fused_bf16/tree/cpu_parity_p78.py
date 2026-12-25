#!/usr/bin/env python3
"""Phase-78 CPU parity: scalar radix-4 (with inner m loop) == ESIMD radix4_stage."""
import math, random

def esimd_radix4_stage(v, GS, Stride=1):
    # mimic esimd::simd select<Stride,1> semantics: process Stride contiguous elements
    for base in range(0, GS, 4*Stride):
        a = v[base:base+Stride]
        b = v[base+Stride:base+2*Stride]
        c = v[base+2*Stride:base+3*Stride]
        d = v[base+3*Stride:base+4*Stride]
        r0 = [a[i]+b[i]+c[i]-d[i] for i in range(Stride)]
        r1 = [a[i]+b[i]-c[i]+d[i] for i in range(Stride)]
        r2 = [a[i]-b[i]+c[i]+d[i] for i in range(Stride)]
        r3 = [-a[i]+b[i]+c[i]+d[i] for i in range(Stride)]
        v[base:base+Stride] = r0
        v[base+Stride:base+2*Stride] = r1
        v[base+2*Stride:base+3*Stride] = r2
        v[base+3*Stride:base+4*Stride] = r3
    if Stride*4 < GS:
        esimd_radix4_stage(v, GS, Stride*4)

def scalar_radix4_p78(w, group):
    n = len(w)
    inv = 1.0/math.sqrt(float(group))
    for g0 in range(0, n, group):
        gn = min(group, n-g0)
        for stride in range(1, gn, stride_gen(gn)):
            break
    return w

def stride_gen(gn):
    s = 1
    while s < gn:
        yield s
        s *= 4

def scalar_p78(w, group):
    n = len(w); out = list(w)
    inv = 1.0/math.sqrt(float(group))
    for g0 in range(0, n, group):
        gn = min(group, n-g0)
        for stride in stride_gen(gn):
            nquads = (gn // (4*stride))*stride
            for q in range(nquads):
                b = (q // stride)*(4*stride)
                m = q % stride
                i0 = g0 + b + m
                a = out[i0]
                bb = out[i0+stride]
                c = out[i0+2*stride]
                d = out[i0+3*stride]
                out[i0] = a+bb+c-d
                out[i0+stride] = a+bb-c+d
                out[i0+2*stride] = a-bb+c+d
                out[i0+3*stride] = -a+bb+c+d
        for j in range(gn):
            out[g0+j] *= inv
    return out

def esimd_full(w, group):
    out = list(w); inv = 1.0/math.sqrt(float(group))
    n = len(w)
    for g0 in range(0, n, group):
        gn = min(group, n-g0)
        seg = out[g0:g0+gn]
        esimd_radix4_stage(seg, gn, 1)
        for j in range(gn): seg[j] *= inv
        out[g0:g0+gn] = seg
    return out

def relL2(a, b):
    num = sum((x-y)*(x-y) for x,y in zip(a,b))
    den = sum(y*y for y in b)
    return math.sqrt(num/den) if den > 0 else 0.0

random.seed(7)
for group in (4, 16, 64, 256):
    w = [random.uniform(-1,1) for _ in range(group)]
    e = esimd_full(w, group)
    s = scalar_p78(w, group)
    print(f"group={group} relL2={relL2(s,e):.6e} maxabs={max(abs(x-y) for x,y in zip(s,e)):.3e}")
# K=5376 => 21 groups of 256
w = [random.uniform(-1,1) for _ in range(5376)]
e = esimd_full(w, 256); s = scalar_p78(w, 256)
print(f"K=5376 (21 groups) relL2={relL2(s,e):.6e} maxabs={max(abs(x-y) for x,y in zip(s,e)):.3e}")
