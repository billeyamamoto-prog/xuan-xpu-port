#!/usr/bin/env python3
"""Baseline: the NO-OP profiler for p11_run.py (env P84_VAE_PROFILE, default OFF).

Phase-84 (item 340, Roadmap M1.4) only: this module is used when
P84_VAE_PROFILE is unset/0 -> every hook is a no-op.  The active profiler is
P84_PROF_IMPL=<path>/p84_prof_impl.py; P85+ optimisation toggles (P84_OPT=...)
wrap functions with a lightweight O(1) timer (perf_counter_ns + list append).

No tensor/math changes: timing and (for the two optional sync points) a
stream sync is all that happens here; no output / no parity change.
"""
import os
import time

ENV = "P84_VAE_PROFILE"


def enabled():
    return os.environ.get(ENV, "") not in ("", "0", "false", "False", "no")


_state = {"run": 0}


class _NullTimer:
    __slots__ = ()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def lap(self):
        pass


_NULL = _NullTimer()


class Seq:
    """Ordered list of (name, seconds) spans - the only profiler state."""

    def __init__(self):
        self.items = []

    def add(self, name, sec):
        self.items.append((name, float(sec)))


def run_section(label, t0, timing_marks, extra=None):
    """Print '[p84-prof] <label> total=Xs' + items; JSON (stdout) for the log.

    t0 is the impl's Prof.t0 in perf_counter_ns units (int ns)."""
    import json
    tot = time.perf_counter() - t0 / 1e9
    marks = list(timing_marks) if timing_marks else []
    rec = {"label": label, "total_s": round(tot, 6), "t0": t0}
    if extra:
        rec.update(extra)
    print("[p84-prof] %s total=%.3fs" % (label, tot), flush=True)
    for m in marks:
        print("[p84-prof]   %s" % (json.dumps(m, sort_keys=True)), flush=True)
    print("P84_PROF " + json.dumps(rec, sort_keys=True), flush=True)
    return rec
