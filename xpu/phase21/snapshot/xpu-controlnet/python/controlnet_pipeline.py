#!/usr/bin/env python3
# controlnet_pipeline.py — Python stub for xuan-XPU ControlNet / control hint
# support (host, no GPU). Mirrors xuan src/models/h3/h3_controlnet_prep.* /
# h3_full_modes.* and ComfyUI ControlNet / control hint semantics.
#
# Original code, Apache-2.0, derivative of xuan's ControlNet design.
import math
from dataclasses import dataclass, field
from typing import List, Optional, Tuple


class ControlNetMode:
    DEPTH = "depth"
    CANNY = "canny"
    POSE = "pose"
    TILE = "tile"
    INPAINT = "inpaint"


@dataclass
class ControlHintSpec:
    mode: str = ControlNetMode.DEPTH
    strength: float = 1.0
    start_percent: float = 0.0
    end_percent: float = 1.0
    pass2_enabled: bool = False
    has_mask: bool = False
    hint_image_path: str = ""
    hint_video_path: str = ""
    inpaint_mask_path: str = ""
    hint_latent: Optional[List[float]] = None
    hint_latent_numel: int = 0
    hint_mask_latent: Optional[List[float]] = None
    hint_mask_numel: int = 0


@dataclass
class ControlHintResolved:
    mode: str = ControlNetMode.DEPTH
    cond_segment_index: int = -1
    latent_t: int = 0
    latent_h: int = 0
    latent_w: int = 0
    ref_audio_t: int = 0
    strength: float = 1.0
    start_sigma: float = 0.0
    end_sigma: float = 1.0

    def active_at_step(self, step_idx: int, sigmas_v: List[float]) -> bool:
        if self.strength <= 0.0:
            return False
        if step_idx < 0 or step_idx >= len(sigmas_v) - 1:
            return False
        s = sigmas_v[step_idx]
        return (s <= self.start_sigma + 1e-6) and (s >= self.end_sigma - 1e-6)


@dataclass
class PreprocessConfig:
    canvas_multiple: int = 32
    spatial_patch: int = 2
    coord_scale: float = 32.0
    frame_rescale: float = 5.0 / 3.0
    video_fps: float = 24.0
    audio_latent_fps: float = 40.0
    frame_per_token: List[int] = field(default_factory=lambda: [1, 4, 4, 4, 4])
    audio_tracks_per_step: int = 2
    min_frames: int = 5
    frame_stride: int = 17
    latent_tokens_per_stride: int = 5
    base_latent_tokens: int = 2


@dataclass
class PackedLayout:
    position_ids: List[float] = field(default_factory=list)
    segments: List[int] = field(default_factory=list)
    img_pos: List[int] = field(default_factory=list)
    img_update: List[int] = field(default_factory=list)
    audio_pos: List[int] = field(default_factory=list)
    audio_update: List[int] = field(default_factory=list)
    target_origin_t: float = 0.0
    text_len: int = 0
    latent_t: int = 0
    lat_h_pad: int = 0
    lat_w_pad: int = 0
    audio_t: int = 0


def percent_to_h3_sigma(pct: float, shift: float) -> float:
    if pct <= 0.0:
        return 1.0
    if pct >= 1.0:
        return 0.0
    t = 1.0 - pct
    s = shift
    if s == 1.0:
        return t
    return (s * t) / (1.0 + (s - 1.0) * t)


def compute_controlnet_active_steps(sigmas_v: List[float], shift_v: float,
                                     start_pct: float, end_pct: float,
                                     strength: float) -> List[int]:
    steps = len(sigmas_v) - 1 if len(sigmas_v) > 1 else 0
    mask = [0] * steps
    if steps == 0 or not (strength > 0.0) or start_pct >= end_pct:
        return mask
    start_sigma = percent_to_h3_sigma(start_pct, shift_v)
    end_sigma = percent_to_h3_sigma(end_pct, shift_v)
    for i in range(steps):
        s = sigmas_v[i]
        if s <= start_sigma + 1e-6 and s >= end_sigma - 1e-6:
            mask[i] = 1
    return mask


def compute_hint_video_size(vid_w: int, vid_h: int,
                            canvas_multiple: int = 32) -> Tuple[int, int]:
    if vid_w <= 0 or vid_h <= 0 or canvas_multiple <= 0:
        return 0, 0
    k_base_short_edge = 768
    k_max_adapt_pixels = 768 * 1344
    s = min(1.0,
            k_base_short_edge / max(1, min(vid_w, vid_h)),
            math.sqrt(k_max_adapt_pixels / max(1.0, 1.0 * vid_w * vid_h)))
    sw = min(int(round(vid_w * s)), vid_w)
    sh = min(int(round(vid_h * s)), vid_h)

    def align_canvas_dim(d: int, m: int) -> int:
        k = max(1, m)
        dd = max(1, d)
        return max(k, ((dd + k // 2) // k) * k)
    return align_canvas_dim(sw, canvas_multiple), align_canvas_dim(sh, canvas_multiple)


class ControlNetModule:
    def __init__(self):
        self.parsed = False
        self.spec: Optional[ControlHintSpec] = None
        self.pcfg: Optional[PreprocessConfig] = None

    def parse_request(self, spec: ControlHintSpec) -> Tuple[bool, str]:
        self.spec = spec
        self.parsed = False
        if spec.strength < 0.0 or spec.strength > 1.0:
            return False, "strength must be in [0, 1]"
        if spec.start_percent < 0.0 or spec.start_percent > 1.0:
            return False, "start_percent must be in [0, 1]"
        if spec.end_percent < 0.0 or spec.end_percent > 1.0:
            return False, "end_percent must be in [0, 1]"
        if spec.start_percent > spec.end_percent:
            return False, "start_percent must be <= end_percent"
        has_hint = bool(spec.hint_image_path) or bool(spec.hint_video_path) or spec.hint_latent is not None
        if not has_hint:
            return False, "no hint image/video/latent provided"
        if spec.mode == ControlNetMode.INPAINT and not spec.has_mask and not spec.inpaint_mask_path and spec.hint_mask_latent is None:
            return False, "inpaint mode requires a mask"
        self.parsed = True
        return True, ""

    def resolve_hint(self, spec: ControlHintSpec, pcfg: PreprocessConfig,
                     resolved: ControlHintResolved) -> Tuple[bool, str]:
        if not self.parsed:
            return False, "not parsed; call parse_request first"
        resolved = ControlHintResolved()
        resolved.mode = spec.mode
        resolved.strength = spec.strength
        resolved.start_sigma = percent_to_h3_sigma(spec.start_percent, 12.0)
        resolved.end_sigma = percent_to_h3_sigma(spec.end_percent, 12.0)
        if spec.hint_latent is not None and spec.hint_latent_numel > 0:
            resolved.latent_t = 1
            resolved.latent_h = 1
            resolved.latent_w = 1
            resolved.ref_audio_t = 0
        else:
            resolved.latent_t = 0
            resolved.latent_h = 0
            resolved.latent_w = 0
            resolved.ref_audio_t = 0
        if spec.hint_video_path:
            resolved.latent_t = 1
            resolved.ref_audio_t = 1 if spec.has_mask else 0
        resolved.cond_segment_index = -1
        self.pcfg = pcfg
        return True, ""

    def build_active_schedule(self, sigmas_v: List[float], shift_v: float,
                              resolved: ControlHintResolved) -> List[int]:
        return compute_controlnet_active_steps(sigmas_v, shift_v,
                                                spec.start_percent,
                                                spec.end_percent,
                                                spec.strength)

    def strength_at_step(self, step_idx: int,
                         active_steps: List[int]) -> float:
        if step_idx < 0 or step_idx >= len(active_steps):
            return 0.0
        return spec.strength if active_steps[step_idx] else 0.0

    def inject_into_packed_layout(self, layout: PackedLayout,
                                   resolved: ControlHintResolved) -> Tuple[bool, str]:
        if resolved.cond_segment_index >= 0:
            return False, "cond segment already injected"
        if resolved.strength <= 0.0:
            return True, ""  # control disabled
        p = max(1, self.pcfg.spatial_patch)
        h_pad = ((resolved.latent_h + p - 1) // p) * p
        w_pad = ((resolved.latent_w + p - 1) // p) * p
        h_tok = h_pad // p
        w_tok = w_pad // p
        n_tok = resolved.latent_t * h_tok * w_tok
        if n_tok <= 0:
            return False, "hint latent produces zero tokens"
        cur_t = layout.target_origin_t if layout.target_origin_t > 0.0 else float(layout.text_len)
        sq = math.sqrt(h_pad * w_pad)
        def make_axis(dim_pad, dim_tokens):
            r = dim_pad / sq
            step = r / dim_tokens
            off = (1.0 - r) * 0.5
            return [(i * step + off) * self.pcfg.coord_scale for i in range(dim_tokens)]
        ha = make_axis(h_pad, h_tok)
        wa = make_axis(w_pad, w_tok)
        s0 = len(layout.position_ids) // 3
        for t in range(resolved.latent_t):
            tc = cur_t + t * self.pcfg.frame_rescale
            for yc in ha:
                for xc in wa:
                    layout.position_ids.extend([tc, yc, xc])
                    layout.img_pos.append(len(layout.position_ids) // 3 - 1)
                    layout.img_update.append(0)
        layout.segments.extend([s0, s0 + n_tok, 1, 0])
        resolved.cond_segment_index = len(layout.segments) // 4 - 1
        return True, ""

    def release(self):
        self.parsed = False
        self.spec = None
        self.pcfg = None


if __name__ == "__main__":
    # Quick smoke test
    mod = ControlNetModule()
    spec = ControlHintSpec(mode=ControlNetMode.POSE, strength=1.0,
                           start_percent=0.0, end_percent=1.0,
                           hint_image_path="/tmp/hint.png")
    ok, err = mod.parse_request(spec)
    assert ok, err

    # percent_to_h3_sigma sanity checks
    assert abs(percent_to_h3_sigma(0.0, 12.0) - 1.0) < 1e-6
    assert abs(percent_to_h3_sigma(1.0, 12.0) - 0.0) < 1e-6

    # compute_controlnet_active_steps sanity checks
    sigmas_v = [1.0 - i / 20.0 for i in range(21)]
    mask = compute_controlnet_active_steps(sigmas_v, 12.0, 0.0, 1.0, 1.0)
    assert len(mask) == 20 and all(m == 1 for m in mask)
    mask = compute_controlnet_active_steps(sigmas_v, 12.0, 0.0, 1.0, 0.0)
    assert len(mask) == 20 and all(m == 0 for m in mask)

    # compute_hint_video_size sanity checks
    sw, sh = compute_hint_video_size(4096, 2160, 32)
    assert sw > 0 and sh > 0 and sw % 32 == 0 and sh % 32 == 0
    sw2, sh2 = compute_hint_video_size(100, 100, 32)
    assert sw2 == 96 and sh2 == 96 and sw2 % 32 == 0

    print("controlnet_pipeline.py smoke test passed")
