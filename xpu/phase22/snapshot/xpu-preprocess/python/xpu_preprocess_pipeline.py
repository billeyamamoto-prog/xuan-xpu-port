#!/usr/bin/env python3
# xpu_preprocess_pipeline.py — Python mirror of xpu-preprocess (host, no GPU).
#
# Mirrors xuan src/models/h3/h3_full_modes.* / h3_cond_builder.* / h3_controlnet_prep.* and
# ComfyUI MiniMaxH3 preprocessing / packed-layout semantics. Pure Python 3, stdlib only.
#
# Original code, Apache-2.0, derivative of xuan's preprocessing / packing design.
#
# This is the Python-side layout/packing that a ComfyUI node or standalone pipeline calls
# before handing ref latents + position_ids + segments to the XPU conditioning module
# (item 40) and the AddGuide/multiref layout (item 25).

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class PreprocessConfig:
    canvas_multiple: int = 32
    spatial_patch: int = 2
    coord_scale: float = 32.0
    frame_rescale: float = 5.0 / 3.0   # FRAME_RESCALE
    video_fps: float = 24.0
    audio_latent_fps: float = 40.0
    frame_per_token: List[int] = field(default_factory=lambda: [1, 4, 4, 4, 4])
    audio_tracks_per_step: int = 2
    min_frames: int = 5
    frame_stride: int = 17
    latent_tokens_per_stride: int = 5
    base_latent_tokens: int = 2


class RefImageSizeMode:
    MATCH = "match"
    MAX = "max"


# ---------------------------------------------------------------------------
# 2.1 Ref image resize
# ---------------------------------------------------------------------------

def _align_canvas_dim(d: int, m: int) -> int:
    k = max(1, m)
    dd = max(1, d)
    return max(k, ((dd + k // 2) // k) * k)


def compute_ref_image_size(img_w: int, img_h: int, target_w: int, target_h: int,
                           mode: str, canvas_multiple: int = 32) -> Tuple[int, int]:
    if img_w <= 0 or img_h <= 0 or target_w <= 0 or target_h <= 0 or canvas_multiple <= 0:
        raise ValueError("dims and canvas_multiple must be > 0")
    if mode == RefImageSizeMode.MAX:
        scale = min(1.0, 2048.0 / max(1, min(img_w, img_h)))
    else:  # MATCH
        scale = min(1.0, math.sqrt((target_w * target_h) / max(1.0, 1.0 * img_w * img_h)))
    sw = min(int(round(img_w * scale)), img_w)
    sh = min(int(round(img_h * scale)), img_h)
    return _align_canvas_dim(sw, canvas_multiple), _align_canvas_dim(sh, canvas_multiple)


def compute_ref_video_size(vid_w: int, vid_h: int,
                           canvas_multiple: int = 32) -> Tuple[int, int]:
    k_base_short_edge = 768
    k_max_adapt_pixels = 768 * 1344
    s = min(1.0,
            k_base_short_edge / max(1, min(vid_w, vid_h)),
            math.sqrt(k_max_adapt_pixels / max(1.0, 1.0 * vid_w * vid_h)))
    sw = min(int(round(vid_w * s)), vid_w)
    sh = min(int(round(vid_h * s)), vid_h)
    return _align_canvas_dim(sw, canvas_multiple), _align_canvas_dim(sh, canvas_multiple)


# ---------------------------------------------------------------------------
# 2.2 Ref video frame sampling (17k+5 family)
# ---------------------------------------------------------------------------

@dataclass
class RefVideoSample:
    sampled_frames: int
    latent_t: int
    qwen_timestamps_sec: List[float] = field(default_factory=list)


def sample_ref_video(raw_frame_count: int, target_frame_count: int,
                     fps: float = 24.0) -> RefVideoSample:
    if raw_frame_count <= 0 or target_frame_count <= 0 or fps <= 0.0:
        raise ValueError("frame counts and fps must be > 0")
    cf = min(raw_frame_count, max(1, target_frame_count))
    if cf < 5:
        cf = 1
        latent_t = 1
    else:
        k = (cf - 5) // 17
        cf = 17 * k + 5
        latent_t = 2 + 5 * k
    # Qwen 2-fps vision timestamps: t = 0, 0.5, 1.0, ... while t < cf / 24
    ts = []
    t = 0.0
    max_t = cf / 24.0
    while t < max_t - 1e-9 or not ts:
        ts.append(round(t, 6))
        t += 0.5
    return RefVideoSample(cf, latent_t, ts)


def ref_video_soundtrack_audio_t(sampled_frames: int, fps: float = 24.0) -> int:
    if sampled_frames <= 0 or fps <= 0.0:
        raise ValueError("sampled_frames and fps must be > 0")
    return int(math.ceil(sampled_frames * (5.0 / 3.0) - 1e-9))


# ---------------------------------------------------------------------------
# 2.3 Audio preprocess (pad / trim)
# ---------------------------------------------------------------------------

@dataclass
class AudioPrep:
    out_t: int
    latent: List[float]  # [1, 32, 2, out_t] flattened row-major


def prep_audio_latent(in_latent: Optional[Sequence[float]], in_t: int,
                      target_t: int) -> AudioPrep:
    if target_t <= 0:
        raise ValueError("target_t must be > 0")
    ch_tracks = 64  # 32 channels * 2 tracks
    out = [0.0] * (ch_tracks * target_t)
    if in_latent is not None and in_t > 0:
        copy_t = min(in_t, target_t)
        for c in range(ch_tracks):
            base_in = c * in_t
            base_out = c * target_t
            for t in range(copy_t):
                out[base_out + t] = in_latent[base_in + t]
    return AudioPrep(target_t, out)


# ---------------------------------------------------------------------------
# 2.5 Prompt tag parsing
# ---------------------------------------------------------------------------

@dataclass
class TagRefs:
    pictures: List[int] = field(default_factory=list)
    videos: List[int] = field(default_factory=list)
    audios: List[int] = field(default_factory=list)


def _consume_digits(s: str, p: int) -> Optional[Tuple[int, int]]:
    if p >= len(s) or not s[p].isdigit():
        return None
    val = 0
    while p < len(s) and s[p].isdigit():
        val = min(val * 10 + int(s[p]), 1000000)
        p += 1
    return val, p


def parse_prompt_tags(prompt: str, num_pictures: int, num_videos: int,
                      num_audios: int) -> TagRefs:
    if num_pictures < 0 or num_videos < 0 or num_audios < 0:
        raise ValueError("ref counts must be >= 0")
    if not prompt or not prompt.strip():
        raise ValueError("prompt text is empty")

    pics, vids, auds = [], [], []
    i = 0
    n = len(prompt)
    while i < n:
        c = prompt[i]
        if prompt.startswith("<Picture", i) and i + 8 < n and prompt[i + 8].isspace():
            p = i + 8
            while p < n and prompt[p].isspace():
                p += 1
            neg = False
            if p < n and prompt[p] == '-':
                neg = True
                p += 1
            r = _consume_digits(prompt, p)
            if r is None:
                i = p
                continue
            val, p = r
            if p < n and prompt[p] == '>':
                pics.append(abs(-val if neg else val))
                i = p
        elif prompt.startswith("<Video ", i):
            p = i + 7
            while p < n and prompt[p].isspace():
                p += 1
            neg = False
            if p < n and prompt[p] == '-':
                neg = True
                p += 1
            r = _consume_digits(prompt, p)
            if r is None:
                i = p
                continue
            val, p = r
            if p < n and prompt[p] == '>':
                vids.append(abs(-val if neg else val))
                i = p
        elif prompt.startswith("<Audio ", i):
            p = i + 7
            while p < n and prompt[p].isspace():
                p += 1
            neg = False
            if p < n and prompt[p] == '-':
                neg = True
                p += 1
            r = _consume_digits(prompt, p)
            if r is None:
                i = p
                continue
            val, p = r
            if p < n and prompt[p] == '>':
                auds.append(abs(-val if neg else val))
                i = p
        elif prompt.startswith("@image_", i):
            r = _consume_digits(prompt, i + 7)
            if r is None:
                i += 1
                continue
            val, p = r
            pics.append(val)
            i = p - 1
        elif prompt.startswith("@video_", i):
            r = _consume_digits(prompt, i + 7)
            if r is None:
                i += 1
                continue
            val, p = r
            vids.append(val)
            i = p - 1
        elif prompt.startswith("@audio_", i):
            r = _consume_digits(prompt, i + 7)
            if r is None:
                i += 1
                continue
            val, p = r
            auds.append(val)
            i = p - 1
        else:
            i += 1

    def dedup_sort(v: List[int]) -> List[int]:
        return sorted(set(v))

    pics = dedup_sort(pics)
    vids = dedup_sort(vids)
    auds = dedup_sort(auds)

    for v in pics:
        if v < 1 or v > num_pictures:
            raise ValueError(f"<Picture> index {v} out of range [1, {num_pictures}]")
    for v in vids:
        if v < 1 or v > num_videos:
            raise ValueError(f"<Video> index {v} out of range [1, {num_videos}]")
    for v in auds:
        if v < 1 or v > num_audios:
            raise ValueError(f"<Audio> index {v} out of range [1, {num_audios}]")

    return TagRefs(pics, vids, auds)


def validate_prompt_tags(prompt: str, num_pictures: int, num_videos: int,
                         num_audios: int) -> None:
    parse_prompt_tags(prompt, num_pictures, num_videos, num_audios)


# ---------------------------------------------------------------------------
# 2.4 / 2.7 Ref specs & blocks + presentation items
# ---------------------------------------------------------------------------

@dataclass
class RefImageSpec:
    width: int
    height: int
    latent_data: Optional[Sequence[float]] = None
    latent_numel: int = 0


@dataclass
class RefVideoSpec:
    width: int
    height: int
    frame_count: int
    has_soundtrack: bool = False
    soundtrack_audio_latent_t: int = 0
    video_latent_data: Optional[Sequence[float]] = None
    video_latent_numel: int = 0
    audio_latent_data: Optional[Sequence[float]] = None
    audio_latent_numel: int = 0


@dataclass
class RefAudioSpec:
    audio_latent_t: int = 0
    audio_latent_data: Optional[Sequence[float]] = None
    audio_latent_numel: int = 0


# RefBlockKind: 0=Image, 1=Audio, 2=Video, 3=VideoAudio
@dataclass
class RefPresentationItem:
    kind: int = 0
    ordinal: int = 1
    tag: str = ""
    scaled_width: int = 0
    scaled_height: int = 0
    cropped_frames: int = 0
    qwen_timestamps_sec: List[float] = field(default_factory=list)


@dataclass
class ResolvedRefBlock:
    kind: int = 0
    latent_t: int = 0
    latent_h: int = 0
    latent_w: int = 0
    ref_audio_t: int = 0
    video_latent: Optional[Sequence[float]] = None
    video_numel: int = 0
    audio_latent: Optional[Sequence[float]] = None
    audio_numel: int = 0


def resolve_multimodal_refs(target_w: int, target_h: int, target_frame_count: int,
                            ref_image_size: str,
                            ref_images: Sequence[RefImageSpec],
                            ref_videos: Sequence[RefVideoSpec],
                            ref_audios: Sequence[RefAudioSpec],
                            cfg: Optional[PreprocessConfig] = None):
    if cfg is None:
        cfg = PreprocessConfig()
    pres: List[RefPresentationItem] = []
    blks: List[ResolvedRefBlock] = []
    pi = vi = ai = 1

    for im in ref_images:
        if im.width <= 0 or im.height <= 0:
            raise ValueError("bad ref image dims")
        sw, sh = compute_ref_image_size(im.width, im.height, target_w, target_h,
                                        ref_image_size, cfg.canvas_multiple)
        pres.append(RefPresentationItem(0, pi, f"<Picture {pi}>", sw, sh, 1, []))
        pi += 1
        blks.append(ResolvedRefBlock(0, 1, sh // 16, sw // 16, 0,
                                     im.latent_data, im.latent_numel, None, 0))

    for vd in ref_videos:
        if vd.width <= 0 or vd.height <= 0 or vd.frame_count <= 0:
            raise ValueError("bad ref video")
        sw, sh = compute_ref_video_size(vd.width, vd.height, cfg.canvas_multiple)
        rf = min(vd.frame_count, max(1, target_frame_count))
        cf = 1 if rf < 5 else (17 * ((rf - 5) // 17) + 5)
        vt = 1 if rf < 5 else (2 + 5 * ((rf - 5) // 17))
        ts = []
        sc = 0.0
        while sc < cf / 24.0 - 1e-9 or not ts:
            ts.append(round(sc, 6))
            sc += 0.5
        at = 0
        if vd.has_soundtrack:
            at = vd.soundtrack_audio_latent_t or ref_video_soundtrack_audio_t(cf, cfg.video_fps)
            pres.append(RefPresentationItem(2, ai, f"<Audio {ai}>", 0, 0, 0, []))
            ai += 1
        pres.append(RefPresentationItem(1, vi, f"<Video {vi}>", sw, sh, cf, ts))
        vi += 1
        kind = 3 if vd.has_soundtrack else 2
        blks.append(ResolvedRefBlock(kind, vt, sh // 16, sw // 16, at,
                                     vd.video_latent_data, vd.video_latent_numel,
                                     vd.audio_latent_data, vd.audio_latent_numel))

    for au in ref_audios:
        if au.audio_latent_t <= 0:
            raise ValueError("bad ref audio")
        pres.append(RefPresentationItem(2, ai, f"<Audio {ai}>", 0, 0, 0, []))
        ai += 1
        blks.append(ResolvedRefBlock(1, 0, 0, 0, au.audio_latent_t,
                                     None, 0, au.audio_latent_data, au.audio_latent_numel))

    return pres, blks


# ---------------------------------------------------------------------------
# 2.6 Packed layout builder (H3MultimodalPackedLayout parity)
# ---------------------------------------------------------------------------

@dataclass
class PackedLayout:
    position_ids: List[float] = field(default_factory=list)  # [seq_len, 3] flat
    segments: List[int] = field(default_factory=list)        # flat [start,stop,kind,sub] x n
    img_pos: List[int] = field(default_factory=list)
    img_update: List[int] = field(default_factory=list)      # 0 cond/ref, 1 target
    audio_pos: List[int] = field(default_factory=list)
    audio_update: List[int] = field(default_factory=list)    # 0 cond/ref, 1 target
    target_origin_t: float = 0.0
    text_len: int = 0
    latent_t: int = 0
    lat_h_pad: int = 0
    lat_w_pad: int = 0
    audio_t: int = 0


def _pad_to_multiple(dim: int, mult: int) -> int:
    if mult <= 0:
        return dim
    r = dim % mult
    return dim if r == 0 else dim + (mult - r)


def _make_axis(dim_pad: int, patch: int, sqrt_area: float, scale: float) -> List[float]:
    n = dim_pad // patch
    r = dim_pad / sqrt_area
    step = r / n
    off = (1.0 - r) * 0.5
    return [(i * step + off) * scale for i in range(n)]


def _frame_count_from_video_latent_t(vt: int, cfg: PreprocessConfig) -> int:
    s = 0
    m = len(cfg.frame_per_token)
    for t in range(vt):
        if m > 0:
            s += cfg.frame_per_token[t % m]
    return s


def _latent_pixel_frame_starts(vt: int, cfg: PreprocessConfig) -> List[int]:
    st = [0] * max(0, vt)
    acc = 0
    m = len(cfg.frame_per_token)
    for t in range(vt):
        st[t] = acc
        if m > 0:
            acc += cfg.frame_per_token[t % m]
    return st


def _ref_t_span(latent_t: int, ref_audio_t: int, cfg: PreprocessConfig) -> float:
    if latent_t <= 0:
        vs = 0.0
    else:
        vs = cfg.frame_rescale * _frame_count_from_video_latent_t(latent_t, cfg)
    return max(vs, float(max(0, ref_audio_t)))


def _append_vseg(out: PackedLayout, sub: int, vt: int, vh: int, vw: int,
                 base_t: float, update: int, kind_code: int,
                 cfg: PreprocessConfig) -> None:
    p = max(1, cfg.spatial_patch)
    hp = _pad_to_multiple(vh, p)
    wp = _pad_to_multiple(vw, p)
    sq = math.sqrt(hp * wp)
    ha = _make_axis(hp, p, sq, cfg.coord_scale)
    wa = _make_axis(wp, p, sq, cfg.coord_scale)
    st = _latent_pixel_frame_starts(vt, cfg)
    s0 = len(out.position_ids) // 3
    for t in range(vt):
        tc = base_t if vt == 1 else base_t + cfg.frame_rescale * st[t]
        for yc in ha:
            for xc in wa:
                out.position_ids.extend([tc, yc, xc])
                out.img_pos.append(len(out.position_ids) // 3 - 1)
                out.img_update.append(update)
    n = vt * (hp // p) * (wp // p)
    out.segments.extend([s0, s0 + n, kind_code, sub])


def _append_aseg(out: PackedLayout, sub: int, at: int, base_t: float,
                 update: int, wl: float, wh: float, kind_code: int,
                 cfg: PreprocessConfig) -> None:
    trs = max(1, cfg.audio_tracks_per_step)
    s0 = len(out.position_ids) // 3
    for tr in range(trs):
        if trs == 1:
            wv = wl
        elif trs == 2:
            wv = wl if tr == 0 else wh
        else:
            wv = wl + (wh - wl) * (tr / (trs - 1))
        for t in range(at):
            out.position_ids.extend([base_t + t, 0.0, wv])
            out.audio_pos.append(len(out.position_ids) // 3 - 1)
            out.audio_update.append(update)
    out.segments.extend([s0, s0 + at * trs, kind_code, sub])


def build_packed_layout(text_len: int, refs: Sequence[ResolvedRefBlock],
                        target_audio_t: int, target_video_t: int,
                        target_latent_h: int, target_latent_w: int,
                        cfg: Optional[PreprocessConfig] = None) -> PackedLayout:
    if cfg is None:
        cfg = PreprocessConfig()
    if text_len <= 0 or target_video_t <= 0 or target_latent_h <= 0 or \
       target_latent_w <= 0 or target_audio_t < 0:
        raise ValueError("bad layout dims")

    out = PackedLayout()
    for i in range(text_len):
        out.position_ids.extend([float(i), 0.0, 0.0])
    out.text_len = text_len
    out.segments.extend([0, text_len, 0, 0])

    p = max(1, cfg.spatial_patch)
    hp = _pad_to_multiple(target_latent_h, p)
    wp = _pad_to_multiple(target_latent_w, p)
    wa = _make_axis(wp, p, math.sqrt(hp * wp), cfg.coord_scale)
    wl, wh = wa[0], wa[-1]
    cur = float(text_len)

    cv = ca = 0
    for r in refs:
        if r.kind == 0:  # Image
            if r.latent_t > 0:
                _append_vseg(out, cv, r.latent_t, r.latent_h, r.latent_w,
                             cur, 0, 1, cfg)
                cv += 1
        elif r.kind == 1:  # Audio
            if r.ref_audio_t > 0:
                _append_aseg(out, ca, r.ref_audio_t, cur, 0, wl, wh, 2, cfg)
                ca += 1
        else:  # Video / VideoAudio
            rwl, rwh = wl, wh
            if r.latent_h > 0 and r.latent_w > 0:
                rhp = _pad_to_multiple(r.latent_h, p)
                rwp = _pad_to_multiple(r.latent_w, p)
                rwa = _make_axis(rwp, p, math.sqrt(rhp * rwp), cfg.coord_scale)
                rwl, rwh = rwa[0], rwa[-1]
            if r.ref_audio_t > 0:
                _append_aseg(out, ca, r.ref_audio_t, cur, 0, rwl, rwh, 2, cfg)
                ca += 1
            if r.latent_t > 0:
                _append_vseg(out, cv, r.latent_t, r.latent_h, r.latent_w,
                             cur, 0, 1, cfg)
                cv += 1
        cur += _ref_t_span(r.latent_t, r.ref_audio_t, cfg)

    out.target_origin_t = cur
    if target_audio_t > 0:
        _append_aseg(out, 0, target_audio_t, cur, 1, wl, wh, 3, cfg)
    _append_vseg(out, 0, target_video_t, target_latent_h, target_latent_w,
                 cur, 1, 4, cfg)

    out.latent_t = target_video_t
    out.lat_h_pad = hp
    out.lat_w_pad = wp
    out.audio_t = target_audio_t
    return out
