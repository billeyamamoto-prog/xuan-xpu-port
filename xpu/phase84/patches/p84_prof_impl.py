#!/usr/bin/env python3
"""Phase-84 (item 340) ACTIVE profiler implementation for p11_run.py --stage vae.

Selected only when P84_VAE_PROFILE=1 (env P84_PROF_IMPL=<this file>).
Never imported by the validated path (default disabled = p84_prof.py no-op).

Design constraints:
  * no math / tensor / output changes - only perf_counter_ns wraps, a few
    XPU stream syncs (P84_PROF_SYNC=1, optional), and counters.
  * every span is a (name, seconds) pair accumulated under a lock; phase
    names are constants allocated once (no string built in the hot loop).
P84_OPT toggles (Phase 85; default empty -> validated path unchanged):
  these are NOT active in Phase 84's single profiling run (P84_OPT unset).
  They exist so Phase 85 can run the same tree with one toggle at a time;
  each is a free overlap / cheaper order of independent steps, same bytes:
    previews_lazy   - previews AFTER mux (same PNG bytes, no pre-mux stall)
    save_thread     - np.save(frames_uint8.npy) in a background thread right
                      after fr is built (mux then runs on the main thread)
    audio_thread    - audio VAE load+decode in a background thread (starts
                      after frames_u8 is built, i.e. on top of mux)
    mux_thread      - mux (PyAV, unchanged codec settings) in a background
                      thread; joined before timings_vae.json is written
    save_contig     - skip the per-frame ascontiguousarray copy in mux when
                      fr is already C-contiguous (no math change)
"""
import json
import os
import sys
import threading
import time


def _pc():
    return time.perf_counter_ns()


def _ms(t0, t1):
    return (t1 - t0) / 1e6


def _opt_on(name):
    opts = os.environ.get("P84_OPT", "")
    if not opts:
        return False
    return name in [x.strip() for x in opts.split(",") if x.strip()]


def _sync(dev):
    try:
        if isinstance(dev, str) and dev.startswith("xpu"):
            import torch
            torch.xpu.synchronize(dev)
        elif not isinstance(dev, str) and hasattr(dev, "type") and dev.type == "xpu":
            import torch
            torch.xpu.synchronize(dev)
        elif isinstance(dev, str) and dev.startswith("cuda"):
            import torch
            torch.cuda.synchronize(dev)
    except Exception as e:  # never fail the run because of profiling
        print("[p84-prof] sync error:", e, flush=True)


class Prof:
    """Per-span accumulators (ns int) + ordered event log + counters."""

    def __init__(self):
        self.t0 = _pc()
        self.ns = {}
        self.n = {}
        self.events = []
        self.cnt = {}
        self.lock = threading.Lock()
        self.sync_on = os.environ.get("P84_PROF_SYNC", "") not in ("", "0", "false", "False")

    def add(self, name, t0, t1):
        d = t1 - t0
        with self.lock:
            self.ns[name] = self.ns.get(name, 0) + d
            self.n[name] = self.n.get(name, 0) + 1

    def ev(self, name, **extra):
        with self.lock:
            e = {"t_ms": round(_ms(self.t0, _pc()), 3), "n": name}
            e.update(extra)
            self.events.append(e)

    def count(self, name, k=1):
        with self.lock:
            self.cnt[name] = self.cnt.get(name, 0) + k

    def reset(self):
        """Reset accumulators (keep t0) - used after a warm-up/parity call."""
        with self.lock:
            self.ns.clear()
            self.n.clear()
            self.cnt.clear()
        self.events = []

    def marks(self, top=0):
        """Sorted list of {'name', 'total_ms', 'n'} - top>0 limits to top N."""
        with self.lock:
            items = [{"name": k, "total_ms": round(v / 1e6, 4), "n": self.n[k]}
                     for k, v in self.ns.items()]
        items.sort(key=lambda x: -x["total_ms"])
        return items[:top] if top else items


# ---------------------------------------------------------------------------
# global state shared between p11_run.py hooks and the vendor wrapper
# ---------------------------------------------------------------------------
S = {"prof": None, "sync": False}


def prof():
    return S["prof"]


def set_sync(flag):
    S["sync"] = bool(flag)


def prof_env():
    """The env knobs that affect this run (for the log)."""
    return {k: os.environ.get(k) for k in
            ("P84_VAE_PROFILE", "P84_PROF_IMPL", "P84_PROF_SYNC", "P84_PROF_TORCH",
             "P84_PROF_TORCH_TOPK", "P84_PROF_TORCH_ACTIVE", "P84_OPT")}


# ---------------------------------------------------------------------------
# vendor-side wrappers (installed by p11_run.py after comfy is imported)
# ---------------------------------------------------------------------------
def install_vendor_hooks():
    """Monkey-patch the vendor MiniMaxH3VideoVAE / decoder methods with O(1)
    timers.  Behaviour is identical to the original functions."""
    P = S["prof"]
    if P is None:
        return
    import torch

    vae_mod = sys.modules.get("comfy.ldm.minimax.vae")
    if vae_mod is None:
        return

    def wrap_attr(owner, attr, label, name_arg=None):
        orig = getattr(owner, attr, None)
        if orig is None:
            return None

        def _w(*a, **k):
            t = _pc()
            try:
                return orig(*a, **k)
            finally:
                if S["sync"] and name_arg is not None and len(a) > name_arg:
                    x = a[name_arg]
                    if isinstance(x, torch.Tensor):
                        _sync(x.device)
                P.add(label, t, _pc())

        _w.__name__ = attr
        setattr(owner, attr, _w)
        return _w

    V = vae_mod.MiniMaxH3VideoVAE
    for attr, label, narg in (
        ("decode", "v.decode", 1),
        ("decode_temporal", "v.decode_temporal", 1),
        ("tiled_decode", "v.tiled_decode", 1),
        ("_adaptive_decode", "v._adaptive_decode", 1),
        ("_decode_pixels", "v._decode_pixels", 1),
        ("_decode_tile_row", "v._decode_tile_row", 1),
        ("_finalize_pixels", "v._finalize_pixels", 1),
        ("post_quant_conv", "v.post_quant_conv", 1),
    ):
        if hasattr(V, attr):
            wrap_attr(V, attr, label, narg)

    for attr, label in (("unpatchify", "vu.unpatchify"), ("create_token_ids", "vu.create_token_ids")):
        if hasattr(vae_mod, attr):
            wrap_attr(vae_mod, attr, label)

    D = vae_mod.ViT3DDecoder
    if hasattr(D, "forward"):
        wrap_attr(D, "forward", "vu.forward", 1)

    TB = vae_mod.TransformerBlock
    for attr, label in (("forward", "vu.block_forward"), ("post_attention", "vu.post_attention")):
        if hasattr(TB, attr):
            wrap_attr(TB, attr, label)
    A = vae_mod.Attention
    for attr, label in (("attend", "vu.attend"), ("attention", "vu.attention"), ("rms_rope", "vu.rms_rope")):
        if hasattr(A, attr):
            wrap_attr(A, attr, label)
    FF = vae_mod.FeedForward
    if hasattr(FF, "forward"):
        wrap_attr(FF, "forward", "vu.ff_forward", 1)

    sd_mod = sys.modules.get("comfy.sd")
    if sd_mod is not None and hasattr(sd_mod, "VAE"):
        wrap_attr(sd_mod.VAE, "decode", "sd.decode", 1)

    P.ev("vendor_hooks_installed")


# ---------------------------------------------------------------------------
# torch.profiler wrapper (optional: P84_PROF_TORCH=1) - CPU-side on xpu
# ---------------------------------------------------------------------------
class TorchProf:
    def __init__(self, activities=None, wait=0, warmup=0, active=1, repeat=1):
        import torch
        self.ok = False
        try:
            acts = activities if activities is not None else [torch.profiler.ProfilerActivity.CPU]
            self.p = torch.profiler.profile(activities=acts, wait=wait, warmup=warmup,
                                            active=active, repeat=repeat,
                                            record_shapes=False, profile_memory=False,
                                            with_stack=False)
            self.ok = True
        except Exception as e:
            print("[p84-prof] torch.profiler unavailable:", e, flush=True)

    def __enter__(self):
        if self.ok:
            self.p.__enter__()
        return self

    def __exit__(self, *a):
        if self.ok:
            self.p.__exit__(*a)

    def table(self, sort_by="self_cpu_time_total", row_limit=40):
        if not self.ok:
            return ""
        try:
            return self.p.key_averages().table(sort_by=sort_by, row_limit=row_limit)
        except Exception as e:
            return "table error: %s" % e


def torch_prof_cm():
    """Optional CPU-side torch.profiler context (P84_PROF_TORCH=1).  Returns
    (cm, finisher) where finisher() prints the top table + returns stats dict."""
    if os.environ.get("P84_PROF_TORCH", "") in ("", "0", "false", "False"):
        return None
    tp = TorchProf()
    if not tp.ok:
        return None
    return tp


# ---------------------------------------------------------------------------
# optional: time torch.nn.GroupNorm / LayerNorm / RMSNorm forwards inside the
# decoded module (covers TemporalIsolatedGroupNorm which calls super()).
# ---------------------------------------------------------------------------
def install_module_hooks(inst):
    """inst = MiniMaxH3VideoVAE instance (already constructed).  Wraps
    the module-level GroupNorm/LayerNorm/RMSNorm forwards for this instance's
    submodules with O(1) timers; behaviour identical."""
    P = S["prof"]
    if P is None:
        return
    try:
        import torch.nn as nn
    except Exception:
        return

    def _wrap(mod, label):
        orig_forward = mod.forward
        def _w(*a, **k):
            t = _pc()
            try:
                return orig_forward(*a, **k)
            finally:
                P.add(label, t, _pc())
        mod.forward = _w

    n = 0
    for name, m in inst.named_modules():
        if isinstance(m, (nn.GroupNorm, nn.LayerNorm, nn.RMSNorm)):
            _wrap(m, "vu." + type(m).__name__)
            n += 1
    n2 = 0
    for name, m in inst.named_modules():
        if isinstance(m, nn.Conv3d):
            _wrap(m, "vu.conv3d_forward")
            n2 += 1
    print("[p84-prof] instrumented %d norm modules, %d conv3d modules" % (n, n2), flush=True)
