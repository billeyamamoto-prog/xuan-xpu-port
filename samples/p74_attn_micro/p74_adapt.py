#!/usr/bin/env python3
"""Phase-74: adapt NIMNIM p11_attn_micro_p10.patch (based on Phase-54 tree c2847ae8
with flash backend) to the worktree base 8d38ce55 (no flash backend).
   micro_full : patch applied cleanly to 8d38ce55 (includes flash context hunks)
   adapted    : micro_full minus the 4 flash-only pieces (flash include, attn_dispatch(),
                p11_attn_backend_name()/p11_attn_error(), bench bench_scale/attn_dispatch)
                + restore the original old sidecar fn(...) calls (Q-pass, bench).
Run: python3 p74_adapt.py <micro_full.cpp> <out.cpp>
"""
import sys
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
s = s.replace('''// Phase-11/53 attention backend toggle (P11_ATTN_BACKEND=new|old|off):
// flash-style tiled SDPA + capability probe + host-reference self-test.
#include "p11_attn_flash.hpp"
// Phase-55 micro-optimizations''', '''// Phase-55 micro-optimizations''')
a = s.find("// ---------------------------------------------------------------------------\n// Attention backend dispatch (Phase-11/53)")
b = s.find("// ---------------------------------------------------------------------------\n// Chunked block:")
assert a > 0 and b > a, (a, b)
s = s[:a] + s[b:]
s = s.replace("attn_dispatch(q, w, rows, fn, attn_scale);",
              "fn(w.qf, w.kf, w.vf, w.alpha, w.of, (int)rows, (int)S, HEADS, HEADS, (void*)&q);")
a = s.find("// Phase-11/53 additive observability for the attention backend toggle")
b = s.find("// Opens the phase-6 library (single handle per process", a)
assert a > 0 and b > a, (a, b)
s = s[:a] + s[b:]
s = s.replace("    const float bench_scale = 1.0f / std::sqrt((float)HDIM);\n", "")
s = s.replace("            attn_dispatch(q, w, rows, fn, bench_scale);  // dispatches by backend",
              "            fn(w.qf, w.kf, w.vf, w.alpha, w.of, (int)rows, (int)w.S, HEADS, HEADS, (void*)&q);")
open(dst, "w").write(s)
print("adapted ->", dst)
