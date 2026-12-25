#!/usr/bin/env python3
"""Phase-86 (item 360) env-gated DECODE-INTERNAL profiler for p11_run.py --stage vae.

Env: P86_VAE_DECODE_PROF=1  (default: unset -> enabled() is False; all hooks
                              in the patched p11_run.py are O(1) `if False` /
                              attribute reads only -> validated path unchanged).
     P86_PROF_IMPL=<path>   optional override of the active implementation file.
     P86_PROF_SYNC=1        optional: torch.xpu.synchronize() after every hooked
                            vendor span -> per-span DEVICE wall (changes the
                            async pipeline; default OFF -> CPU enqueue wall).
     P86_PROF_DUMP=<path>   optional: where the JSON summary is written
                            (default <out_dir>/p86_decode_profile.json).

This module is the NO-OP half. When enabled, p11_run.py loads
p86_prof_impl.py (the active profiler) via importlib. With the env unset
nothing else is imported and no timer is armed.

Design (same rules as Phase 84 p84_prof.py / p84_prof_impl.py):
  * never changes a tensor, a dtype, a math op or the output -> parity intact;
  * only perf_counter_ns wraps + counters + optional stream sync;
  * every span is (name, ns, n) accumulated under a lock; span names are
    module-level constants (no string built in the hot loop).
"""
import os

ENV = "P86_VAE_DECODE_PROF"


def enabled():
    """True only when P86_VAE_DECODE_PROF is set to 1/true/yes (default OFF)."""
    v = os.environ.get(ENV, "")
    return str(v).strip().lower() in ("1", "true", "yes", "on")


implementation = None  # set by p11_run.py when enabled()


class _NullTimer:
    """No-op timer used when the profiler is OFF (keeps call sites simple)."""

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def run_section(label, t0, marks, extra=None):
    """Kept for API parity with p84_prof.run_section (not used by p86 path)."""
    return None
