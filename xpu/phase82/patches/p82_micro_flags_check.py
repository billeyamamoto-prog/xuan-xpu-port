#!/usr/bin/env python3
"""Phase-82: lib-level check of p11micro::micro_flags()/micro_alias()/
micro_chunk_override() default + override semantics (ctypes, no GPU handle).
usage: python3 p82_micro_flags_check.py <libp10dit.so>"""
import ctypes, os, sys
lib = ctypes.CDLL(sys.argv[1])
f = lib._ZN8p11micro11micro_flagsEv; f.restype = ctypes.c_int
a = lib._ZN8p11micro11micro_aliasEv; a.restype = ctypes.c_int
c = lib._ZN8p11micro20micro_chunk_overrideEv; c.restype = ctypes.c_longlong
def rep(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    return cond
ok = True
cases = [(None, 1), ("0", 0), ("1", 1), ("2", 2), ("3", 3), ("4", 0), ("5", 1), ("-1", 0), ("abc", 0), ("", 0)]
for env, want in cases:
    if env is None: os.environ.pop("P11_ATTN_MICRO", None)
    else: os.environ["P11_ATTN_MICRO"] = env
    got = f()
    ok &= rep(got == want, "P11_ATTN_MICRO=%r -> micro_flags=%d (want %d)" % (env, got, want))
os.environ.pop("P11_ATTN_MICRO", None)
os.environ.pop("P11_ATTN_MICRO_ALIAS", None); al_def = a()
os.environ["P11_ATTN_MICRO_ALIAS"] = "0"; al0 = a()
os.environ["P11_ATTN_MICRO_ALIAS"] = "1"; al1 = a()
os.environ.pop("P11_ATTN_MICRO_ALIAS", None)
ok &= rep((al_def, al0, al1) == (1, 0, 1), "micro_alias unset/0/1 -> %d/%d/%d (want 1/0/1)" % (al_def, al0, al1))
os.environ.pop("P11_ATTN_MICRO_CHUNK", None); c_def = c()
os.environ["P11_ATTN_MICRO_CHUNK"] = "8192"; c8 = c()
os.environ["P11_ATTN_MICRO_CHUNK"] = "0"; c0 = c()
os.environ["P11_ATTN_MICRO_CHUNK"] = "abc"; cab = c()
os.environ.pop("P11_ATTN_MICRO_CHUNK", None)
ok &= rep((c_def, c8, c0, cab) == (0, 8192, 0, 0), "micro_chunk_override unset/8192/0/abc -> %d/%d/%d/%d (want 0/8192/0/0)" % (c_def, c8, c0, cab))
os.environ.pop("P11_ATTN_MICRO", None)
print("default composite (P11_ATTN_MICRO unset): flags=%d alias=%d chunk_override=%d -> chunk_default=%s" % (f(), a(), c(), "8192" if (f() and not (f() & 2) and not c()) else "?"))
print("ALL TESTS PASSED" if ok else "FAILED")
sys.exit(0 if ok else 1)
