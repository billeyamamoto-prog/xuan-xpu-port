#!/usr/bin/env python3
"""Phase-86 (item 360) ACTIVE decode-internal profiler for p11_run.py --stage vae.

Loaded ONLY when P86_VAE_DECODE_PROF=1 (default OFF -> p86_prof.py no-op only).
Never imported by the validated path.

What it measures (all additive; no tensor/math/output change):
  A. per-call vendor structure (CPU enqueue wall, same units as p84):
     sd.decode / v.decode / v.decode_temporal / v._adaptive_decode /
     v.tiled_decode / v._decode_tile_row / v._decode_pixels /
     vu.forward (ViT3DDecoder) / vu.block_forward / vu.post_attention /
     vu.attend / vu.attention / vu.rms_rope / vu.ff_forward /
     vu.unpatchify / vu.create_token_ids / v._finalize_pixels.
  B. op-level timers inside the vendor transformer (all named `op.*`):
     - comfy.ops.linear_input_act            (the vendor fused linear+act+residual)
     - comfy.ops.cast_bias_weight            (weight staging; the vendor path)
     - comfy_kitchen.int8_linear             (int8 linear; dispatch wrapper)
     - comfy_kitchen.backends.eager.quantization:
         .int8_linear                        (the eager impl: HP weight copy)
         ._apply_input_act                   (rms_norm/swiglu before GEMM)
         .quantize_int8_rowwise              (dynamic per-row activation quant)
         ._rotate_activation                 (convrot Hadamard rotation)
         ._int8_matmul_accumulate            (int8 GEMM)
         ._apply_residual                    (residual addcmul)
         ._build_hadamard                    (cached Hadamard table, first call only)
     - comfy_ldm attention: comfy.ldm.modules.attention.attention_pytorch
         (the SDPA call path; = F.scaled_dot_product_attention)
     - comfy_kitchen.tensor.int8.TensorWiseINT8Layout.linear_input_act
         (the dispatch to ck.int8_linear)
     - comfy_kitchen.tensor.int8_utils._rotate_activation
     - comfy.audit-style helper comfy.model_management.load_models_gpu
       (the weight staging inside sd.VAE.decode)
  C. decoder module-level timers (instance-level, video VAE only):
     x_embedder, norm_out (LayerNorm), proj_out, per-block norm1/norm2,
     post_quant_conv; plus the fused `comfy.rmsnorm.rms_norm` call.
  D. plan recorder (pure Python, no tensor math): chunk/tile plan from the
     vendor's own split_tiles / _decode_temporal_chunks functions.
  E. counters: call counts + the largest shape seen per span (e.g. seq length).

Rules:
  * only perf_counter_ns wraps + counters + optional stream sync;
  * span names are module-level constants (no string built in the hot loop);
  * single-threaded decode (main thread; the audio thread's spans are separate
    `audio.*` names and never overlap the video path in time, so the lock-free
    accumulators are safe: we use one lock only for events, never per call);
  * a failure in a span never changes the result (finally re-raises original).

The JSON summary is written by p11_run.py after the decode (and again at the
end of run_vae_stage) to <out_dir>/p86_decode_profile.json.
"""
import atexit
import json
import os
import sys
import threading
import time

import torch

_PC = time.perf_counter_ns

# ---- module-level span name constants (no string build per call) ----------
S_DECODE = "v.decode"
S_DECODE_TEMPORAL = "v.decode_temporal"
S_ADAPTIVE = "v._adaptive_decode"
S_TILED = "v.tiled_decode"
S_TILE_ROW = "v._decode_tile_row"
S_DECODE_PIXELS = "v._decode_pixels"
S_VU_FORWARD = "vu.forward"
S_BLOCK_FORWARD = "vu.block_forward"
S_POST_ATTN = "vu.post_attention"
S_ATTEND = "vu.attend"
S_ATTENTION = "vu.attention"
S_RMS_ROPE = "vu.rms_rope"
S_FF_FORWARD = "vu.ff_forward"
S_UNPATCHIFY = "vu.unpatchify"
S_TOKEN_IDS = "vu.create_token_ids"
S_FINALIZE = "v._finalize_pixels"
S_POST_QUANT = "v.post_quant_conv"
S_SD_DECODE = "sd.decode"
S_DECODE_CALL_WALL = "p86.decode_call_wall"

# op-level (B)
S_OP_LINEAR_INPUT_ACT = "op.linear_input_act"
S_OP_CAST_BIAS = "op.cast_bias_weight"
S_OP_CK_INT8_LINEAR = "op.ck.int8_linear"
S_OP_EAGER_INT8 = "op.eager.int8_linear"
S_OP_EAGER_INPUT_ACT = "op.eager.apply_input_act"
S_OP_EAGER_QUANTIZE = "op.eager.quantize_int8_rowwise"
S_OP_EAGER_ROTATE = "op.eager.rotate_activation"
S_OP_EAGER_MM_ACC = "op.eager.int8_matmul_accumulate"
S_OP_EAGER_RESIDUAL = "op.eager.apply_residual"
S_OP_EAGER_HADAMARD = "op.eager.build_hadamard"
S_OP_SDPA_PYTORCH = "op.ldm.attention_pytorch"
S_OP_TW8_LINACT = "op.tw8.linear_input_act"
S_OP_UTILS_ROTATE = "op.int8_utils.rotate_activation"
S_OP_LOAD_MODELS = "op.mm.load_models_gpu"
S_OP_COMFY_RMSNORM = "op.comfy_rmsnorm.rms_norm"
S_OP_CK_RMS_ROPE = "op.ck.rms_rope_split_half_"

# module-level (C)
S_MOD_XEMBED = "mod.x_embedder"
S_MOD_NORM_OUT = "mod.norm_out"
S_MOD_PROJ_OUT = "mod.proj_out"
S_MOD_NORM1 = "mod.block.norm1"
S_MOD_NORM2 = "mod.block.norm2"

# counters
S_CNT_VIDEO = "cnt.video_decode"
S_CNT_BLOCK = "cnt.block_forward"
S_CNT_SDPA = "cnt.attention_pytorch"
S_CNT_INT8 = "cnt.int8_linear"
S_CNT_EAGER_INT8 = "cnt.eager.int8_linear"
S_CNT_QUANT = "cnt.quantize_int8_rowwise"
S_CNT_ROTATE = "cnt.rotate_activation"
S_CNT_MM_ACC = "cnt.int8_matmul_accumulate"
S_CNT_LINACT = "cnt.linear_input_act"
S_CNT_CAST = "cnt.cast_bias_weight"
S_CNT_DECODE_PIXELS = "cnt._decode_pixels"
S_CNT_TILE_ROW = "cnt._decode_tile_row"
S_CNT_TILED = "cnt.tiled_decode"
S_CNT_ADAPTIVE = "cnt._adaptive_decode"
S_CNT_RMS_ROPE = "cnt.rms_rope"
S_CNT_RMSNORM = "cnt.comfy_rmsnorm"
S_CNT_INPUT_ACT = "cnt.apply_input_act"


class Prof:
    """Per-span ns accumulators + counters + a small event log (O(1)/span)."""

    def __init__(self):
        self.t0 = _PC()
        self.ns = {}
        self.n = {}
        self.cnt = {}
        self.events = []
        self.lock = threading.Lock()
        self.sync_on = os.environ.get("P86_PROF_SYNC", "") not in ("", "0", "false", "False")

    def add(self, name, t0, t1, max_extra=None):
        d = t1 - t0
        self.ns[name] = self.ns.get(name, 0) + d
        self.n[name] = self.n.get(name, 0) + 1
        if max_extra is not None:
            self.cnt.setdefault(name + ".max_extra", max_extra)

    def count(self, name, k=1, key=None):
        key = key or name
        self.cnt[key] = self.cnt.get(key, 0) + k

    def ev(self, name, **extra):
        with self.lock:
            e = {"t_ms": round((_PC() - self.t0) / 1e6, 3), "n": name}
            e.update(extra)
            self.events.append(e)

    def marks(self, top=0):
        items = [{"name": k, "total_ms": round(v / 1e6, 4), "n": self.n.get(k, 0)}
                 for k, v in self.ns.items()]
        items.sort(key=lambda x: -x["total_ms"])
        return items[:top] if top else items

    def summary(self):
        return {"label": "p86_decode_profile",
                "total_ms": round((_PC() - self.t0) / 1e6, 3),
                "marks": self.marks(0), "counters": dict(self.cnt),
                "events": list(self.events)}


# ---------------------------------------------------------------------------
# global state
# ---------------------------------------------------------------------------
S = {"prof": None, "sync": False, "sync_err": 0, "installed": {}}


def prof():
    return S["prof"]


def set_sync(flag):
    S["sync"] = bool(flag)
    p = S["prof"]
    if p is not None:
        p.sync_on = bool(flag)


def prof_env():
    return {k: os.environ.get(k) for k in
            ("P86_VAE_DECODE_PROF", "P86_PROF_IMPL", "P86_PROF_SYNC",
             "P86_PROF_DUMP", "P86_PROF_TORCH", "P86_PROF_OPLIMIT",
             "P11_VAE_TIMERS", "P11_VAE_ASYNC_IO", "P11_VAE_AUDIO_THREAD")}


def _sync_dev(dev):
    try:
        if isinstance(dev, str) and dev.startswith("xpu"):
            torch.xpu.synchronize(dev)
        elif not isinstance(dev, str):
            t = getattr(dev, "type", None)
            if t == "xpu":
                torch.xpu.synchronize(dev)
            elif t == "cuda":
                torch.cuda.synchronize(dev)
    except Exception:
        S["sync_err"] += 1


# ---------------------------------------------------------------------------
# generic span context (for module-level code: `with _span(NAME): ...`)
# ---------------------------------------------------------------------------
class _span:
    __slots__ = ("name", "t")

    def __init__(self, name):
        self.name = name
        self.t = None

    def __enter__(self):
        self.t = _PC()
        return self

    def __exit__(self, *a):
        p = S["prof"]
        if p is not None:
            p.add(self.name, self.t, _PC())
        return False


def _wrap_callable(mod, attr, label, counter=None, shape_arg=None):
    """Wrap `mod.attr` (a function) with a timer.  Returns True on success."""
    P = S["prof"]
    try:
        orig = getattr(mod, attr, None)
    except Exception:
        orig = None
    if orig is None or not callable(orig):
        return False
    try:
        if getattr(orig, "__p86_wrapped__", False) or not callable(orig):
            return False
    except Exception:
        return False

    def _w(*a, **k):
        t = _PC()
        try:
            r = orig(*a, **k)
        except BaseException:
            P.add(label, t, _PC())
            raise
        if counter:
            P.count(counter)
        if shape_arg is not None and len(a) > shape_arg:
            x = a[shape_arg]
            sh = getattr(x, "shape", None)
            if sh is not None:
                try:
                    s = tuple(sh)
                    ex = P.cnt.get(label + ".max_shape")
                    if ex is None or (s and (s[-1] if s else 0) > ex.get("dim", 0)):
                        P.cnt[label + ".max_shape"] = {"dim": s[-1] if s else 0,
                                                       "ndim": len(s), "sizes": [int(v) for v in s[-3:]]}
                except Exception:
                    pass
        P.add(label, t, _PC())
        return r

    _w.__name__ = getattr(orig, "__name__", attr)
    _w.__p86_wrapped__ = True
    try:
        _w.__wrapped__ = orig
    except Exception:
        pass
    setattr(mod, attr, _w)
    return True


def _wrap_attr(owner, attr, label, name_arg=None, counter=None, shape_arg=None):
    P = S["prof"]
    orig = getattr(owner, attr, None)
    if orig is None:
        return False
    if getattr(orig, "__p86_wrapped__", False):
        return False

    def _w(*a, **k):
        t = _PC()
        try:
            r = orig(*a, **k)
        except BaseException:
            P.add(label, t, _PC())
            raise
        if counter:
            P.count(counter)
        if shape_arg is not None and len(a) > shape_arg and a[shape_arg] is not None:
            sh = getattr(a[shape_arg], "shape", None)
            if sh is not None:
                try:
                    s = tuple(sh)
                    ex = P.cnt.get(label + ".max_shape")
                    if ex is None or (s and (s[-1] if s else 0) > ex.get("dim", 0)):
                        P.cnt[label + ".max_shape"] = {"dim": s[-1] if s else 0,
                                                       "ndim": len(s), "sizes": [int(v) for v in s[-3:]]}
                except Exception:
                    pass
        if S["sync"] and name_arg is not None and len(a) > name_arg and isinstance(a[name_arg], torch.Tensor):
            _sync_dev(a[name_arg].device)
        P.add(label, t, _PC())
        return r

    _w.__name__ = attr
    _w.__p86_wrapped__ = True
    setattr(owner, attr, _w)
    return True


# ---------------------------------------------------------------------------
# vendor wrappers (installed by p11_run.py after comfy is imported)
# ---------------------------------------------------------------------------
def install_vendor_hooks():
    P = S["prof"]
    if P is None:
        return
    vae_mod = sys.modules.get("comfy.ldm.minimax.vae")
    if vae_mod is None:
        P.ev("vendor_hooks_installed=0 (vae module missing)")
        return

    V = vae_mod.MiniMaxH3VideoVAE
    for attr, label, narg, cnt in (
        ("decode", S_DECODE, 1, S_CNT_VIDEO),
        ("decode_temporal", S_DECODE_TEMPORAL, 1, None),
        ("tiled_decode", S_TILED, 1, S_CNT_TILED),
        ("_adaptive_decode", S_ADAPTIVE, 1, S_CNT_ADAPTIVE),
        ("_decode_pixels", S_DECODE_PIXELS, 1, S_CNT_DECODE_PIXELS),
        ("_decode_tile_row", S_TILE_ROW, 1, S_CNT_TILE_ROW),
        ("_finalize_pixels", S_FINALIZE, 1, None),
    ):
        if hasattr(V, attr):
            _wrap_attr(V, attr, label, name_arg=narg, counter=cnt, shape_arg=narg)

    for attr, label in (("unpatchify", S_UNPATCHIFY), ("create_token_ids", S_TOKEN_IDS)):
        if hasattr(vae_mod, attr):
            _wrap_callable(vae_mod, attr, label)

    D = vae_mod.ViT3DDecoder
    if hasattr(D, "forward"):
        _wrap_attr(D, "forward", S_VU_FORWARD, 1, S_CNT_BLOCK)

    TB = vae_mod.TransformerBlock
    for attr, label in (("forward", S_BLOCK_FORWARD), ("post_attention", S_POST_ATTN)):
        if hasattr(TB, attr):
            _wrap_attr(TB, attr, label, counter=S_CNT_BLOCK)

    A = vae_mod.Attention
    for attr, label, cnt in (("attend", S_ATTEND, None), ("attention", S_ATTENTION, None),
                             ("rms_rope", S_RMS_ROPE, S_CNT_RMS_ROPE)):
        if hasattr(A, attr):
            _wrap_attr(A, attr, label, counter=cnt)

    FF = vae_mod.FeedForward
    if hasattr(FF, "forward"):
        _wrap_attr(FF, "forward", S_FF_FORWARD, 1)

    sd_mod = sys.modules.get("comfy.sd")
    if sd_mod is not None and hasattr(sd_mod, "VAE"):
        _wrap_attr(sd_mod.VAE, "decode", S_SD_DECODE, 1)

    P.ev("vendor_hooks_installed")


# ---------------------------------------------------------------------------
# op-level hooks (B/C): comfy.ops, comfy_kitchen, comfy_ldm attention
# ---------------------------------------------------------------------------
def install_op_hooks():
    """Wrap the op-level entry points (comfy.ops.linear_input_act / cast_bias_weight,
    comfy_kitchen.int8_linear + eager helpers, the LDM attention, comfy.rmsnorm.rms_norm,
    comfy.model_management.load_models_gpu).  Behaviour identical: timer only."""
    P = S["prof"]
    if P is None:
        return
    got = []

    comfy_ops = sys.modules.get("comfy.ops")
    if comfy_ops is not None:
        if _wrap_callable(comfy_ops, "linear_input_act", S_OP_LINEAR_INPUT_ACT, S_CNT_LINACT):
            got.append("comfy.ops.linear_input_act")
        if _wrap_callable(comfy_ops, "cast_bias_weight", S_OP_CAST_BIAS, S_CNT_CAST):
            got.append("comfy.ops.cast_bias_weight")

    ck = sys.modules.get("comfy_kitchen")
    if ck is not None and _wrap_callable(ck, "int8_linear", S_OP_CK_INT8_LINEAR, S_CNT_INT8):
        got.append("comfy_kitchen.int8_linear")

    try:
        eq = sys.modules.get("comfy_kitchen.backends.eager.quantization")
    except Exception:
        eq = None
    if eq is None:
        try:
            import comfy_kitchen.backends.eager.quantization as eq  # noqa: F401
        except Exception:
            eq = None
    if eq is not None:
        for attr, label, cnt in (
            ("int8_linear", S_OP_EAGER_INT8, S_CNT_EAGER_INT8),
            ("quantize_int8_rowwise", S_OP_EAGER_QUANTIZE, S_CNT_QUANT),
            ("_int8_matmul_accumulate", S_OP_EAGER_MM_ACC, S_CNT_MM_ACC),
            ("_apply_residual", S_OP_EAGER_RESIDUAL, None),
            ("_apply_input_act", S_OP_EAGER_INPUT_ACT, S_CNT_INPUT_ACT),
            ("_rotate_activation", S_OP_EAGER_ROTATE, S_CNT_ROTATE),
            ("_build_hadamard", S_OP_EAGER_HADAMARD, None),
        ):
            if _wrap_callable(eq, attr, label, cnt):
                got.append("eager." + attr)
    try:
        iu = sys.modules.get("comfy_kitchen.tensor.int8_utils")
    except Exception:
        iu = None
    if iu is not None and _wrap_callable(iu, "_rotate_activation", S_OP_UTILS_ROTATE):
        got.append("int8_utils._rotate_activation")

    tw = sys.modules.get("comfy_kitchen.tensor.int8")
    if tw is not None:
        cls = getattr(tw, "TensorWiseINT8Layout", None)
        if cls is not None and _wrap_attr(cls, "linear_input_act", S_OP_TW8_LINACT):
            got.append("TensorWiseINT8Layout.linear_input_act")

    att = sys.modules.get("comfy.ldm.modules.attention")
    if att is not None and _wrap_callable(att, "attention_pytorch", S_OP_SDPA_PYTORCH, S_CNT_SDPA):
        got.append("attention_pytorch")

    rms = sys.modules.get("comfy.rmsnorm")
    if rms is not None and _wrap_callable(rms, "rms_norm", S_OP_COMFY_RMSNORM, S_CNT_RMSNORM):
        got.append("comfy.rmsnorm.rms_norm")

    mm = sys.modules.get("comfy.model_management")
    if mm is not None and _wrap_callable(mm, "load_models_gpu", S_OP_LOAD_MODELS):
        got.append("model_management.load_models_gpu")

    # comfy_kitchen.ck.rms_rope_split_half_ is an attribute on the comfy_quant_ops.ck alias:
    qops = sys.modules.get("comfy.quant_ops")
    if qops is not None:
        ckattr = getattr(qops, "ck", None)
        if ckattr is not None:
            for attr in ("rms_rope_split_half_", "rms_rope_split_half"):
                if _wrap_attr(ckattr, attr, S_OP_CK_RMS_ROPE):
                    got.append("ck." + attr)

    S["installed"]["op"] = got
    P.ev("op_hooks_installed", n=len(got))


# ---------------------------------------------------------------------------
# decoder module-level hooks (C): instance-level (video VAE only)
# ---------------------------------------------------------------------------
def install_decoder_op_hooks(inst):
    """Wrap the decoder's nn.Module forwards with O(1) timers (no tensor change):
    x_embedder, norm_out (LayerNorm), proj_out, per-block norm1/norm2."""
    P = S["prof"]
    if P is None or inst is None:
        return
    n = 0

    def _wrap(mod, label):
        nonlocal n
        if mod is None:
            return
        orig = mod.forward
        if getattr(orig, "__p86_wrapped__", False):
            return

        def _w(*a, **k):
            t = _PC()
            try:
                r = orig(*a, **k)
            except BaseException:
                P.add(label, t, _PC())
                raise
            P.add(label, t, _PC())
            return r

        _w.__p86_wrapped__ = True
        mod.forward = _w
        n += 1

    dec = getattr(inst, "decoder", None)
    if dec is None:
        P.ev("decoder_hooks=0 (no decoder)")
        return
    _wrap(getattr(dec, "x_embedder", None), S_MOD_XEMBED)
    _wrap(getattr(dec, "norm_out", None), S_MOD_NORM_OUT)
    _wrap(getattr(dec, "proj_out", None), S_MOD_PROJ_OUT)
    for blk in getattr(dec, "transformer_blocks", []):
        _wrap(getattr(blk, "norm1", None), S_MOD_NORM1)
        _wrap(getattr(blk, "norm2", None), S_MOD_NORM2)
    P.ev("decoder_hooks_installed=%d" % n)


# ---------------------------------------------------------------------------
# optional torch.profiler wrapper (P86_PROF_TORCH=1; default OFF)
# ---------------------------------------------------------------------------
def torch_prof_cm(activities=None, wait=0, warmup=0, active=1, repeat=1):
    if os.environ.get("P86_PROF_TORCH", "") in ("", "0", "false", "False"):
        return None
    try:
        import torch.profiler as TP
        acts = activities if activities is not None else [TP.ProfilerActivity.CPU, TP.ProfilerActivity.XPU]
        return TP.profile(activities=acts, wait=wait, warmup=warmup, active=active,
                          repeat=repeat, record_shapes=False, profile_memory=False,
                          with_stack=False)
    except Exception as e:
        print("[p86-prof] torch.profiler unavailable:", e, flush=True)
        return None


def table_top(prof, sort_by="self_cpu_time_total", limit=30):
    try:
        return prof.key_averages().table(sort_by=sort_by, row_limit=limit)
    except Exception as e:
        return "table error: %s" % e


# ---------------------------------------------------------------------------
# per-tile / per-chunk plan recorder (pure Python; read-only vendor calls)
# ---------------------------------------------------------------------------
def plan_for_decode(vvae, zshape):
    try:
        z_len = int(zshape[2])
        fsm = getattr(vvae, "first_stage_model", None)
        if fsm is None:
            return None
        pad_tokens, num_chunks = fsm._decode_temporal_chunks(z_len)
        H = int(zshape[3]) * fsm.vae_ratio
        W = int(zshape[4]) * fsm.vae_ratio
        y_idx, y_len, y_ov = fsm.split_tiles(H)
        x_idx, x_len, x_ov = fsm.split_tiles(W)
        return {"z_shape": [int(v) for v in zshape], "pad_tokens": int(pad_tokens),
                "num_chunks": int(num_chunks), "tokens_chunk_size": int(fsm.tokens_chunk_size),
                "token_overlap": int(fsm.token_overlap), "vae_ratio": int(fsm.vae_ratio),
                "vae_ratio_t": int(fsm.vae_ratio_t), "tile_size": int(fsm.tile_size),
                "tile_overlap_min": int(fsm.tile_overlap_min),
                "y_idx": [int(v) for v in y_idx], "x_idx": [int(v) for v in x_idx],
                "x_len": [int(v) for v in x_len], "y_len": [int(v) for v in y_len],
                "y_overlap": [int(v) for v in y_ov], "x_overlap": [int(v) for v in x_ov],
                "tiles_per_chunk": int(len(y_idx) * len(x_idx)),
                "tiles_total": int(num_chunks * len(y_idx) * len(x_idx)),
                "tile_px_hw": [H, W]}
    except Exception as e:
        return {"plan_error": repr(e)}


# ---------------------------------------------------------------------------
# summary writer (called from p11_run.py at decode end and stage end)
# ---------------------------------------------------------------------------
_JSON_OUT = {}


def write_summary(path, timings=None, plan=None, extra=None):
    P = S["prof"]
    if P is None:
        return None
    try:
        d = P.summary()
        d["plan"] = plan
        d["timings"] = {k: (round(v, 4) if isinstance(v, (int, float)) else v)
                        for k, v in (timings or {}).items()}
        d["prof_env"] = prof_env()
        d["sync"] = bool(S["sync"])
        d["sync_err"] = int(S["sync_err"])
        d["installed"] = dict(S["installed"])
        if extra:
            d.update(extra)
        json.dump(d, open(path, "w"), indent=1)
        _JSON_OUT["path"] = path
        return d
    except Exception as e:
        print("[p86-prof] write_summary error:", e, flush=True)
        return None


def atexit_dump():
    P = S["prof"]
    if P is None:
        return
    path = os.environ.get("P86_PROF_DUMP", "")
    if path and not _JSON_OUT.get("written"):
        try:
            d = P.summary()
            d["prof_env"] = prof_env()
            json.dump(d, open(path, "w"), indent=1)
            _JSON_OUT["written"] = True
        except Exception as e:
            print("[p86-prof] atexit dump error:", e, flush=True)
