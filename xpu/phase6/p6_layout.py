#!/usr/bin/env python3
"""Phase-6 PackedLayout for the H3 AV DiT (original re-implementation of the layout
semantics documented in XPU_PORT_PHASE5.md §7.1 / read from ComfyUI's
comfy/ldm/minimax/model.py; no ComfyUI code copied).

The packed sequence is
    [text | cond rows | ref blocks ... | audio | video]
for t2va/fl2va (no refs; cond rows are the fl2va keyframes) or
    [text | ref blocks ... | audio | video]
for ref2va.  Segments: ("text",n) ("cond",n) ("cond_audio",n) ("ref_img",n)
("ref_audio",n) ("audio",n) ("video",n).

The layout provides
  * 3-axis position grid (t, h, w) per row,
  * per-row modality tag (text 1, video 0, audio 2) and per-row mod row
    (t_row*3 + tag) into the unique-t table,
  * the unique timestep grid for a given video sigma and the shift pair
    (12.0 / 3.0) — audio sigma is derived from video sigma in closed form,
  * text token tags (vision padding = video modality),
  * the video/audio target row lists for the final layer.

Mathematical contract (identical to ComfyUI):
  time_shift_sigma(sigma, from, to) = base = sigma/(from+sigma*(1-from));
                                      to*base/(1+(to-1)*base)
  t_v = 1 - sigma_v;  t_a = 1 - time_shift_sigma(sigma_v, shift_v, shift_a)
  cond rows are pinned at max(t_v, VISUAL_COND_TIMESTEP=0.999) /
  max(t_a, AUDIO_COND_TIMESTEP=1.0)
  video_t_spans(n) = FRAME_RESCALE * FRAME_PER_TOKEN[k % 5]
  FRAME_PER_TOKEN = (1,4,4,4,4); FRAME_RESCALE = 5/3
  _frame_grid: area-normalised (h,w) coordinates of the 2x2 patch rows
  audio grid: channel-major stereo rows (t advances, w pinned to channel
  extremes, h=0)
  video grid: (t from exclusive cumsum of spans, h/w from frame grid)

SPDX-License-Identifier: Apache-2.0
"""
import math

import torch

FRAME_PER_TOKEN = (1, 4, 4, 4, 4)
FRAME_RESCALE = 5.0 / 3.0
VISUAL_COND_TIMESTEP = 0.999
AUDIO_COND_TIMESTEP = 1.0
FPS = 24
AUDIO_LATENT_FPS = 40

# timestep segment tags
TAG_VIDEO, TAG_TEXT, TAG_AUDIO = 0, 1, 2


def time_shift_sigma(sigma, from_shift, to_shift):
    """invert sigma = s*b/(1+(s-1)*b) to the base grid and re-apply to_shift"""
    base = sigma / (from_shift + sigma * (1.0 - from_shift))
    return to_shift * base / (1.0 + (to_shift - 1.0) * base)


def time_snr_shift(alpha, t):
    """flow-matching shifted sigma grid: alpha*t/(1+(alpha-1)*t)"""
    if alpha == 1.0:
        return t
    return alpha * t / (1.0 + (alpha - 1.0) * t)


def align_frame_count(n):
    while n % 17 != 5:
        n += 1
    return n


def video_latent_t(frame_count):
    return 2 if frame_count <= 5 else ((frame_count - 5) // 17) * 5 + 2


def temporal_shape(length):
    """frame_count (17k+5), video latent_t, audio latent_t (40 Hz)"""
    frame_count = align_frame_count(max(5, length))
    duration = frame_count / FPS
    return frame_count, video_latent_t(frame_count), round(duration * AUDIO_LATENT_FPS)


def _axis_from_sqrt_area(dim, patch, sqrt_area):
    ratio = dim / sqrt_area
    n = dim // patch
    return (torch.arange(n, dtype=torch.float64) * (ratio / n) + (1.0 - ratio) / 2.0) * 32.0


def _frame_grid(h, w):
    """2x2-patch grid coordinates of one latent frame, area-normalised"""
    area = math.sqrt(h * w)
    hh, ww = torch.meshgrid(_axis_from_sqrt_area(h, 2, area), _axis_from_sqrt_area(w, 2, area), indexing="ij")
    return torch.stack([hh.reshape(-1), ww.reshape(-1)], dim=-1), _axis_from_sqrt_area(w, 2, area)


def _video_t_spans(n):
    return [FRAME_RESCALE * FRAME_PER_TOKEN[k % 5] for k in range(n)]


def _video_t_grid(n, origin):
    spans = torch.tensor(_video_t_spans(n), dtype=torch.float64)
    return float(origin) + torch.cat([torch.zeros(1, dtype=torch.float64), spans[:-1].cumsum(0)])


def _audio_grid(cursor, t, w_low, w_high):
    g = torch.zeros(t * 2, 3, dtype=torch.float64)
    g[:, 0] = (cursor + torch.arange(t, dtype=torch.float64)).repeat(2)
    g[:t, 2] = w_low
    g[t:, 2] = w_high
    return g


def _video_grid(vt, frame, cursor):
    g = torch.empty(vt, frame.shape[0], 3, dtype=torch.float64)
    g[:, :, 0] = _video_t_grid(vt, cursor)[:, None]
    g[:, :, 1:] = frame[None]
    return g.reshape(-1, 3)


class PackedLayout:
    """Static packed-sequence structure for one shape/conditioning signature.

    Supported: text_len, latent_t/h/w, audio_t, keyframes (fl2va cond rows),
    refs (ref2va reference blocks: image/audio/video/video_audio).
    The kind naming of the segment table is the conventional one:
    text / cond / cond_audio / ref_img / ref_audio / audio / video.
    """

    def __init__(self, text_len, latent_t, latent_h, latent_w, audio_t, keyframes=None, refs=None):
        frame, w_grid = _frame_grid(latent_h, latent_w)
        frame_rows = int(frame.shape[0])
        segments = [("text", int(text_len))]
        g = torch.zeros(text_len, 3, dtype=torch.float64)
        g[:, 0] = torch.arange(text_len, dtype=torch.float64)
        pos = [g]
        img_pos, img_update = [], []
        audio_pos, audio_update = [], []
        row = int(text_len)
        target_audio_w = (float(w_grid[0]), float(w_grid[-1]))

        cursor = float(text_len)
        for blk in refs or ():
            cursor += _ref_t_span(blk)

        if keyframes:
            for kf in keyframes:
                cond_t = cursor + FRAME_RESCALE * kf["resolved_frame_index"]
                video_latent = kf.get("latent")
                if video_latent is not None:
                    vt = video_latent.shape[2]
                    n = vt * frame_rows
                    segments.append(("cond", n))
                    pos.append(_video_grid(vt, frame, cond_t))
                    img_pos.append(torch.arange(row, row + n))
                    img_update.append(torch.zeros(n, dtype=torch.bool))
                    row += n
                audio_latent = kf.get("audio_latent")
                if audio_latent is not None:
                    rt = audio_latent.shape[-1]
                    segments.append(("cond_audio", rt * 2))
                    pos.append(_audio_grid(cond_t, rt, *target_audio_w))
                    audio_pos.append(torch.arange(row, row + rt * 2))
                    audio_update.append(torch.zeros(rt * 2, dtype=torch.bool))
                    row += rt * 2

        if refs:
            cursor = float(text_len)
            for blk in refs:
                kind = blk["kind"]
                if kind == "image":
                    r_frame, _ = _frame_grid(blk["latent_h"], blk["latent_w"])
                    n = r_frame.shape[0]
                    gg = torch.empty(n, 3, dtype=torch.float64)
                    gg[:, 0] = cursor
                    gg[:, 1:] = r_frame
                    segments.append(("ref_img", n))
                    pos.append(gg)
                    img_pos.append(torch.arange(row, row + n))
                    img_update.append(torch.zeros(n, dtype=torch.bool))
                    row += n
                    cursor += 1.0
                elif kind == "audio":
                    rt = blk["ref_audio_t"]
                    if rt > 0:
                        segments.append(("ref_audio", rt * 2))
                        pos.append(_audio_grid(cursor, rt, *target_audio_w))
                        audio_pos.append(torch.arange(row, row + rt * 2))
                        audio_update.append(torch.zeros(rt * 2, dtype=torch.bool))
                        row += rt * 2
                    cursor += float(rt)
                elif kind in ("video", "video_audio"):
                    rt = blk["ref_audio_t"]
                    vt = blk["latent_t"]
                    r_frame, r_w_grid = _frame_grid(blk["latent_h"], blk["latent_w"])
                    if rt > 0:
                        segments.append(("ref_audio", rt * 2))
                        pos.append(_audio_grid(cursor, rt, float(r_w_grid[0]), float(r_w_grid[-1])))
                        audio_pos.append(torch.arange(row, row + rt * 2))
                        audio_update.append(torch.zeros(rt * 2, dtype=torch.bool))
                        row += rt * 2
                    n = vt * r_frame.shape[0]
                    segments.append(("ref_img", n))
                    pos.append(_video_grid(vt, r_frame, cursor))
                    img_pos.append(torch.arange(row, row + n))
                    img_update.append(torch.zeros(n, dtype=torch.bool))
                    row += n
                    cursor += max(float(rt), sum(_video_t_spans(vt)))

        # target audio, then target video — the last two segments
        segments.append(("audio", int(audio_t) * 2))
        pos.append(_audio_grid(cursor, int(audio_t), *target_audio_w))
        audio_pos.append(torch.arange(row, row + int(audio_t) * 2))
        audio_update.append(torch.ones(int(audio_t) * 2, dtype=torch.bool))
        row += int(audio_t) * 2

        n_video = latent_t * frame_rows
        segments.append(("video", n_video))
        pos.append(_video_grid(latent_t, frame, cursor))
        img_pos.append(torch.arange(row, row + n_video))
        img_update.append(torch.ones(n_video, dtype=torch.bool))
        row += n_video

        self.seq_len = row
        self.position_ids = torch.cat(pos)           # [S,3] float64
        self.img_pos = torch.cat(img_pos)
        self.img_update = torch.cat(img_update)
        self.audio_pos = torch.cat(audio_pos)
        self.audio_update = torch.cat(audio_update)
        self.signature = (text_len, latent_t, latent_h, latent_w, audio_t)
        self.segments = []
        off = 0
        for kind, n in segments:
            self.segments.append((off, off + n, kind))
            off += n


def _ref_t_span(blk):
    kind = blk["kind"]
    if kind == "image":
        return 1.0
    if kind == "audio":
        return float(blk["ref_audio_t"])
    if kind in ("video", "video_audio"):
        return max(float(blk["ref_audio_t"]), sum(_video_t_spans(blk["latent_t"])))
    return 0.0


# ---------------------------------------------------------------------------
# unique t grid / per-row modulation rows for a forward call
# ---------------------------------------------------------------------------
SEG_TAG = {"text": TAG_TEXT, "video": TAG_VIDEO, "audio": TAG_AUDIO, "cond": TAG_VIDEO,
           "ref_img": TAG_VIDEO, "cond_audio": TAG_AUDIO, "ref_audio": TAG_AUDIO}


def build_t_rows(layout, sigma_v, shift_v=12.0, shift_a=3.0, text_tags=None,
                 vis_cond_aug=VISUAL_COND_TIMESTEP, aud_cond_aug=AUDIO_COND_TIMESTEP):
    """For one video sigma (the sampler's sigma_v, in (0,1)):
    returns (unique_t sorted list, seg_t dict, mod_segments list of
    (a,b,mod_row), final_video_rows, final_audio_rows, final_t_rows).
    mod_row = t_row*3 + tag (tag 0 video, 1 text, 2 audio).
    Text segment rows may be split into tag runs by text_tags.
    """
    sigma_v = max(float(sigma_v), 1e-6)
    t_v = 1.0 - sigma_v
    t_a = 1.0 - time_shift_sigma(sigma_v, shift_v, shift_a)
    seg_t = {"text": t_v, "video": t_v, "audio": t_a,
             "cond": max(t_v, vis_cond_aug), "ref_img": max(t_v, vis_cond_aug),
             "cond_audio": max(t_a, aud_cond_aug), "ref_audio": max(t_a, aud_cond_aug)}
    unique_t = sorted(set(round(v, 6) for v in seg_t.values()))
    t_row = {v: i for i, v in enumerate(unique_t)}

    def row_of(kind):
        return t_row[round(seg_t[kind], 6)] * 3

    mod_segments = []
    final_video_rows = None
    final_audio_rows = None
    for a, b, kind in layout.segments:
        base = row_of(kind)
        if kind == "text" and text_tags is not None:
            tags = text_tags.view(-1).tolist() if hasattr(text_tags, "view") else list(text_tags)
            run_start = 0
            for i in range(1, b - a + 1):
                if i == b - a or tags[i] != tags[run_start]:
                    mod_segments.append((a + run_start, a + i, base + int(tags[run_start])))
                    run_start = i
        else:
            mod_segments.append((a, b, base + SEG_TAG[kind]))
        if kind == "video":
            final_video_rows = list(range(a, b))
        elif kind == "audio":
            final_audio_rows = list(range(a, b))
    return unique_t, seg_t, mod_segments, final_video_rows, final_audio_rows


def rope_cos_sin(position_ids, inv_freq):
    """[S,3] float64 positions -> cos/sin [S,48] float32 (3 axes x 16)"""
    pos = position_ids.to(torch.float32)
    per_axis = pos.unsqueeze(-1) * inv_freq.view(1, 1, -1)   # [S,3,16]
    half = torch.cat(per_axis.unbind(dim=1), dim=-1)          # [S,48]
    return torch.cos(half).float(), torch.sin(half).float()


def rope_cos_sin_text(text_len, inv_freq, text_tags=None, text_positions=None):
    """text-row rotation tables: positions are just arange(text_len) (t axis) —
    the PackedLayout text rows are (t=arange, h=0, w=0)."""
    if text_positions is None:
        p = torch.zeros(text_len, 3, dtype=torch.float64)
        p[:, 0] = torch.arange(text_len, dtype=torch.float64)
    else:
        p = text_positions
    return rope_cos_sin(p, inv_freq)
