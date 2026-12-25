# xpu_addguide_pipeline.py — Python sampler/pipeline stub for AddGuide /
# denoise mask / multi-reference inputs on Intel XPU.
#
# Calls the C++ interface in xpu_addguide.hpp (via your existing C++-Python
# bridge, e.g. pybind11/ctypes). The DiT encode / attention / VAE parts reuse
# your existing XPU port (items 17, 23, 26); this module only adds the
# conditioning / packed-layout / reinject layer.
#
# Original code, Apache-2.0. Prototype: no B70 here; validate on B70 with your
# bridge. Independent module; does not modify existing T2VA/FL2VA/Ref2VA nodes.
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Sequence

# ---------------------------------------------------------------------------
# Data models (mirror xuan H3GuideSpec / H3Ref*Spec / H3FullModeSpec semantics)
# ---------------------------------------------------------------------------


@dataclass
class AddGuideSpec:
    frame_idx: int = 0
    has_image: bool = False
    raw_image_frames: int = 1
    crop_mode: str = "center"  # "center" | "disabled"
    video_latent: Optional[Sequence[float]] = None  # [1,24,t,h,w] f32
    has_audio: bool = False
    raw_audio_latent_t: int = 0
    audio_latent: Optional[Sequence[float]] = None  # [1,32,2,t] f32


@dataclass
class RefImageSpec:
    width: int = 0
    height: int = 0
    latent: Optional[Sequence[float]] = None  # [1,24,1,th/16,tw/16] f32


@dataclass
class RefVideoSpec:
    width: int = 0
    height: int = 0
    frame_count: int = 0
    has_soundtrack: bool = False
    soundtrack_audio_latent_t: int = 0
    video_latent: Optional[Sequence[float]] = None
    audio_latent: Optional[Sequence[float]] = None


@dataclass
class RefAudioSpec:
    audio_latent_t: int = 0
    latent: Optional[Sequence[float]] = None  # [1,32,2,Ta] f32


@dataclass
class FullModeSpec:
    mode: str = "T2VA"          # T2VA | FL2VA | Ref2VA | H3Image
    width: int = 1344
    height: int = 768
    length: int = 124
    steps: int = 20
    denoise: float = 1.0
    cfg: float = 1.0
    prompt: str = ""
    negative_prompt: str = ""
    shift_v: float = 12.0
    shift_a: float = 3.0
    dense_steps: int = 4
    spark_topk: float = 0.20
    lock_audio: bool = False
    guides: List[AddGuideSpec] = field(default_factory=list)
    ref_image_size: str = "max"  # "match" | "max"
    ref_images: List[RefImageSpec] = field(default_factory=list)
    ref_videos: List[RefVideoSpec] = field(default_factory=list)
    ref_audios: List[RefAudioSpec] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Python pipeline: build conditioning layout + per-step reinject
# ---------------------------------------------------------------------------


class XPUAddGuidePipeline:
    """Thin wrapper around the C++ xpu_addguide interface.

    Methods map to ComfyUI MiniMaxH3AddGuide / ref-input / denoise-mask
    semantics. The actual C++ calls go through your bridge; replace the
    _cpp_* placeholders with real bindings.
    """

    def __init__(self, cpp_bridge):
        self.cpp = cpp_bridge  # object exposing resolve_add_guides, etc.

    def resolve_guides(self, spec: FullModeSpec):
        """Resolve AddGuide specs -> resolved keyframes (frame index, offset,
        cropped latents). Host-side; no GPU."""
        guides = [
            {
                "frame_idx": g.frame_idx,
                "has_image": g.has_image,
                "raw_image_frames": g.raw_image_frames,
                "crop_mode": g.crop_mode,
                "video_latent": g.video_latent or [],
                "has_audio": g.has_audio,
                "raw_audio_latent_t": g.raw_audio_latent_t,
                "audio_latent": g.audio_latent or [],
            }
            for g in spec.guides
        ]
        return self.cpp.resolve_add_guides(
            self._latent_t(spec.length), spec.height // 16, spec.width // 16,
            self._audio_t(spec.length), guides)

    def resolve_refs(self, spec: FullModeSpec):
        """Resolve multi references (images/videos/audios) with ref_image_size."""
        mode = 1 if spec.ref_image_size == "max" else 0
        return self.cpp.resolve_multi_refs(
            spec.width, spec.height, spec.length, mode,
            [{"width": r.width, "height": r.height,
              "latent_data": r.latent or []} for r in spec.ref_images],
            [{"width": r.width, "height": r.height, "frame_count": r.frame_count,
              "has_soundtrack": r.has_soundtrack,
              "soundtrack_audio_latent_t": r.soundtrack_audio_latent_t,
              "video_latent_data": r.video_latent or [],
              "audio_latent_data": r.audio_latent or []} for r in spec.ref_videos],
            [{"audio_latent_t": r.audio_latent_t,
              "latent_data": r.latent or []} for r in spec.ref_audios])

    def build_packed_layout(self, spec: FullModeSpec, keyframes, refs,
                            text_len: int):
        """Build ComfyUI-parity packed layout (img_update/audio_update masks)."""
        return self.cpp.build_packed_layout(
            text_len, keyframes, refs, self._audio_t(spec.length),
            spec.height // 16, spec.width // 16)

    def build_reinject_state(self, spec: FullModeSpec, keyframes):
        """Build denoise-mask / inpaint reinject state."""
        return self.cpp.build_reinject_state(
            self._latent_t(spec.length), spec.height // 16, spec.width // 16,
            self._audio_t(spec.length), keyframes)

    def reinject_step(self, state, io_video_x, io_audio_x,
                      sigma_v: float, sigma_a: float, shift_v: float,
                      shift_a: float, queue):
        """Per-step latent mask + replace (XPU SYCL). Device pointers only."""
        if state.has_masked_video:
            self.cpp.launch_reinject_video_step_xpu(
                queue, io_video_x, state.video_clean_latent,
                state.video_denoise_mask,
                self._latent_t_video(spec_len=None),  # filled by caller/context
                0, 0, sigma_v, shift_v)  # placeholder; caller passes dims
        if state.has_masked_audio and not spec_lock_audio:
            self.cpp.launch_reinject_audio_step_xpu(
                queue, io_audio_x, state.audio_clean_latent,
                state.audio_denoise_mask, 0, sigma_a, shift_a)

    # -- helpers ---------------------------------------------------------
    @staticmethod
    def _latent_t(frames: int) -> int:
        return frames // 4  # 4 px / latent frame (xuan convention)

    @staticmethod
    def _audio_t(frames: int) -> int:
        return frames  # audio latent frames approx equal video frames
