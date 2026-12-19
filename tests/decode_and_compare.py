#!/usr/bin/env python3
"""Decode C++ h3_dit_run latent_out.safetensors, mux 24fps+32kHz MP4, extract 1:1 native keyframes,
and run pixel/audio defect QA + frame-by-frame PSNR/SSIM comparison against baseline MP4 (P1-D).

Pipeline:
  1. Load video_latent [1, 24, T, H, W] & audio_latent [1, 32, 2, Ta] from latent_out.safetensors.
  2. Decode video via minimax_h3_video_vae_fp16.safetensors (unload VRAM immediately),
     then decode audio via minimax_h3_audio_vae_fp32.safetensors with ComfyUI std*5 clamp.
  3. Mux 24fps H.264 + 32kHz stereo AAC MP4 via ffmpeg.
  4. Save 1:1 native-resolution PNG keyframes (frames 1, 30, 62, 93, 120 — zero scaling).
  5. Run hard-defect checks: luminance mean/std (anti-gray/black/white screen), chroma saturation,
     column/row 2px patch-grid difference ratio, and audio NaN/Inf/RMS/DC checks.
  6. If --baseline-mp4 is provided (defaults to $TMPDIR/r9700_spark_{544p,1088p}.mp4),
     compute per-frame RGB PSNR & Y-channel SSIM and write JSON + text QA report.
  7. --dry-run runs purely on CPU (zero GPU access), verifying ffmpeg, model/baseline paths,
     defect detectors (both PASS on clean frames and FAIL tripwires on synthetic gray/2px-grid frames),
     muxing, 1:1 keyframe extraction, and PSNR/SSIM calculation.
"""

from __future__ import annotations

import argparse
import os
import gc
import json
import math
import shutil
import subprocess
import sys
import tempfile
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from PIL import Image
from safetensors import safe_open

COMFY_ROOT = os.environ.get("H3_COMFY_ROOT", os.path.expanduser("~/ComfyUI"))
DEFAULT_VIDEO_VAE = os.path.join(os.environ.get("H3_MODELS_DIR", os.path.expanduser("~/ComfyUI/models")), "vae/minimax_h3_video_vae_fp16.safetensors")
DEFAULT_AUDIO_VAE = os.path.join(os.environ.get("H3_MODELS_DIR", os.path.expanduser("~/ComfyUI/models")), "vae/minimax_h3_audio_vae_fp32.safetensors")
DEFAULT_BASELINE_544P = os.path.join(os.environ.get("TMPDIR", "/tmp"), "r9700_spark_544p.mp4")
DEFAULT_BASELINE_1088P = os.path.join(os.environ.get("TMPDIR", "/tmp"), "r9700_spark_1088p.mp4")
DEFAULT_KEYFRAMES_1BASED = [1, 30, 62, 93, 120]


def check_ffmpeg_available() -> str:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise FileNotFoundError("ffmpeg executable not found in PATH")
    return ffmpeg_bin


def compute_frame_psnr(img_a: np.ndarray, img_b: np.ndarray) -> float:
    """RGB PSNR (dB) on uint8 [H, W, 3] frames; caps identical frames at 99.0 dB."""
    diff = img_a.astype(np.float64) - img_b.astype(np.float64)
    mse = float(np.mean(diff * diff))
    if mse <= 1e-10:
        return 99.0
    return float(10.0 * math.log10((255.0 * 255.0) / mse))


def compute_frame_ssim(img_a: np.ndarray, img_b: np.ndarray) -> float:
    """Standard 11x11 Gaussian-window SSIM on BT.601 luma Y in [0, 255]."""
    ya = (
        0.299 * img_a[..., 0].astype(np.float64)
        + 0.587 * img_a[..., 1].astype(np.float64)
        + 0.114 * img_a[..., 2].astype(np.float64)
    )
    yb = (
        0.299 * img_b[..., 0].astype(np.float64)
        + 0.587 * img_b[..., 1].astype(np.float64)
        + 0.114 * img_b[..., 2].astype(np.float64)
    )
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    mu_a = cv2.GaussianBlur(ya, (11, 11), 1.5)
    mu_b = cv2.GaussianBlur(yb, (11, 11), 1.5)
    mu_a_sq = mu_a * mu_a
    mu_b_sq = mu_b * mu_b
    mu_ab = mu_a * mu_b

    sigma_a_sq = cv2.GaussianBlur(ya * ya, (11, 11), 1.5) - mu_a_sq
    sigma_b_sq = cv2.GaussianBlur(yb * yb, (11, 11), 1.5) - mu_b_sq
    sigma_ab = cv2.GaussianBlur(ya * yb, (11, 11), 1.5) - mu_ab

    num = (2.0 * mu_ab + c1) * (2.0 * sigma_ab + c2)
    den = (mu_a_sq + mu_b_sq + c1) * (sigma_a_sq + sigma_b_sq + c2)
    ssim_map = num / np.maximum(den, 1e-12)
    return float(np.mean(ssim_map))


def analyze_frame_defects(frame_rgb: np.ndarray) -> Dict[str, Any]:
    """Inspect a single uint8 RGB [H, W, 3] frame for hard visual defects.

    Detects:
      - Black / white / washed-out gray screen via luminance mean & std
      - Dead / monochrome chroma via HSV saturation mean & std
      - 2px / patch-boundary grid artifacts via even-vs-odd adjacent column/row mean jumps
    """
    if frame_rgb.ndim != 3 or frame_rgb.shape[2] != 3:
        raise ValueError(f"Expected RGB [H, W, 3] frame, got {frame_rgb.shape}")

    rf = frame_rgb[..., 0].astype(np.float64)
    gf = frame_rgb[..., 1].astype(np.float64)
    bf = frame_rgb[..., 2].astype(np.float64)

    luma = 0.299 * rf + 0.587 * gf + 0.114 * bf
    luma_mean = float(np.mean(luma))
    luma_std = float(np.std(luma))

    hsv = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2HSV)
    sat = hsv[..., 1].astype(np.float64)
    sat_mean = float(np.mean(sat))
    sat_std = float(np.std(sat))

    # Column-mean & row-mean 2px periodic grid detector:
    # For 2px vertical stripes/grid, col_means alternates [A, A, B, B, ...] or [A, B, A, B, ...].
    # Compare alternating first-differences (even vs odd step indices) and second-difference energy.
    col_prof = np.mean(luma, axis=0)  # [W]
    col_diffs = np.abs(np.diff(col_prof))  # [W-1]
    even_cd = float(np.mean(col_diffs[0::2])) if col_diffs.size >= 2 else 0.0
    odd_cd = float(np.mean(col_diffs[1::2])) if col_diffs.size >= 2 else 0.0
    col_2px_polarity_ratio = max(even_cd, odd_cd) / (min(even_cd, odd_cd) + 0.05)
    # Also detect [A, B, A, B] 1px/2px checkerboard comb on column profile:
    col_comb = float(np.mean(np.abs(col_prof[0::2][: col_prof.size // 2] - col_prof[1::2][: col_prof.size // 2])))
    smooth_col = np.convolve(col_prof, np.ones(4) / 4.0, mode="valid")
    natural_grad = float(np.mean(np.abs(np.diff(smooth_col)))) if smooth_col.size >= 2 else 0.0
    col_comb_ratio = col_comb / (natural_grad + 0.25)

    row_prof = np.mean(luma, axis=1)  # [H]
    row_diffs = np.abs(np.diff(row_prof))
    even_rd = float(np.mean(row_diffs[0::2])) if row_diffs.size >= 2 else 0.0
    odd_rd = float(np.mean(row_diffs[1::2])) if row_diffs.size >= 2 else 0.0
    row_2px_polarity_ratio = max(even_rd, odd_rd) / (min(even_rd, odd_rd) + 0.05)

    reasons: List[str] = []
    if not (5.0 <= luma_mean <= 250.0):
        reasons.append(f"luma_mean={luma_mean:.2f} out of [5, 250] (black/white screen)")
    if luma_std < 4.0:
        reasons.append(f"luma_std={luma_std:.2f} < 4.0 (flat gray screen)")
    if sat_mean < 2.0 and sat_std < 1.5:
        reasons.append(f"sat_mean={sat_mean:.2f}, sat_std={sat_std:.2f} (dead monochrome chroma)")
    if (col_2px_polarity_ratio > 4.0 and max(even_cd, odd_cd) > 3.0) or (
        col_comb > 4.0 and col_comb_ratio > 4.0
    ):
        reasons.append(
            f"column 2px grid artifact (polarity_ratio={col_2px_polarity_ratio:.2f}, "
            f"comb={col_comb:.2f}, comb_ratio={col_comb_ratio:.2f})"
        )
    if row_2px_polarity_ratio > 4.0 and max(even_rd, odd_rd) > 3.0:
        reasons.append(
            f"row 2px grid artifact (polarity_ratio={row_2px_polarity_ratio:.2f})"
        )

    return {
        "passed": len(reasons) == 0,
        "luma_mean": round(luma_mean, 3),
        "luma_std": round(luma_std, 3),
        "sat_mean": round(sat_mean, 3),
        "sat_std": round(sat_std, 3),
        "col_even_diff": round(even_cd, 4),
        "col_odd_diff": round(odd_cd, 4),
        "col_2px_polarity_ratio": round(col_2px_polarity_ratio, 4),
        "col_comb_diff": round(col_comb, 4),
        "row_2px_polarity_ratio": round(row_2px_polarity_ratio, 4),
        "reasons": reasons,
    }


def analyze_audio_waveform(waveform: np.ndarray, sample_rate: int, allow_silent: bool = False) -> Dict[str, Any]:
    """Inspect decoded stereo audio waveform float32 [C, L] in [-1, 1]."""
    has_nan_or_inf = not bool(np.isfinite(waveform).all())
    if has_nan_or_inf:
        return {
            "passed": False,
            "sample_rate": sample_rate,
            "channels": int(waveform.shape[0]),
            "num_samples": int(waveform.shape[-1]),
            "reasons": ["Audio contains NaN or Inf"],
        }

    rms = float(np.sqrt(np.mean(np.square(waveform, dtype=np.float64))))
    peak = float(np.max(np.abs(waveform))) if waveform.size > 0 else 0.0
    dc_offset = float(np.abs(np.mean(waveform, dtype=np.float64)))
    reasons: List[str] = []
    if not allow_silent and rms < 1e-5:
        reasons.append(f"audio rms={rms:.3e} < 1e-5 (near-dead audio track)")
    if peak > 1.05:
        reasons.append(f"audio peak={peak:.3f} > 1.05 (unclamped clipping)")
    if dc_offset > 0.15:
        reasons.append(f"audio dc_offset={dc_offset:.3f} > 0.15")

    return {
        "passed": len(reasons) == 0,
        "sample_rate": sample_rate,
        "channels": int(waveform.shape[0]),
        "num_samples": int(waveform.shape[-1]),
        "duration_sec": round(waveform.shape[-1] / float(sample_rate), 4),
        "rms": round(rms, 6),
        "peak": round(peak, 6),
        "dc_offset": round(dc_offset, 6),
        "reasons": reasons,
    }


def write_wav_pcm16(wav_path: Path, waveform: np.ndarray, sample_rate: int = 32000) -> None:
    """Write [C, L] float32 [-1, 1] waveform to 16-bit PCM WAV."""
    clipped = np.clip(waveform, -1.0, 1.0)
    pcm16 = np.round(clipped.T * 32767.0).astype("<i2")  # [L, C] little-endian int16
    wav_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(int(waveform.shape[0]))
        wf.setsampwidth(2)
        wf.setframerate(int(sample_rate))
        wf.writeframes(pcm16.tobytes())


def mux_frames_and_audio_mp4(
    frames_rgb: np.ndarray,
    waveform: Optional[np.ndarray],
    out_mp4: Path,
    fps: int = 24,
    audio_sr: int = 32000,
) -> None:
    """Pipe raw RGB24 frames + optional WAV into ffmpeg -> 24fps H.264 + 32kHz AAC MP4."""
    ffmpeg_bin = check_ffmpeg_available()
    n_frames, height, width, ch = frames_rgb.shape
    assert ch == 3 and frames_rgb.dtype == np.uint8
    out_mp4.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="h3_mux_") as tmpd:
        wav_path: Optional[Path] = None
        if waveform is not None:
            wav_path = Path(tmpd) / "track.wav"
            write_wav_pcm16(wav_path, waveform, sample_rate=audio_sr)

        cmd = [
            ffmpeg_bin,
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{width}x{height}",
            "-r",
            str(fps),
            "-i",
            "pipe:0",
        ]
        if wav_path is not None:
            cmd += ["-i", str(wav_path)]
        cmd += [
            "-c:v",
            "libx264",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
        ]
        if wav_path is not None:
            cmd += ["-c:a", "aac", "-ar", str(audio_sr), "-ac", "2", "-b:a", "192k", "-shortest"]
        cmd += ["-movflags", "+faststart", str(out_mp4)]

        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None
        for i in range(n_frames):
            proc.stdin.write(np.ascontiguousarray(frames_rgb[i]).tobytes())
        proc.stdin.close()
        stderr_bytes = proc.stderr.read() if proc.stderr is not None else b""
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg mux failed (rc={rc}): {stderr_bytes.decode(errors='replace')}")


def extract_native_keyframes(
    frames_rgb: np.ndarray,
    keyframes_1based: Sequence[int],
    out_dir: Path,
) -> List[Dict[str, Any]]:
    """Save 1:1 native-resolution PNG keyframes with zero scaling and inspect each frame."""
    out_dir.mkdir(parents=True, exist_ok=True)
    n_frames, height, width, _ = frames_rgb.shape
    results: List[Dict[str, Any]] = []
    for kf1 in keyframes_1based:
        idx0 = min(max(0, int(kf1) - 1), n_frames - 1)
        frame = frames_rgb[idx0]
        png_path = out_dir / f"frame_{kf1:03d}.png"
        Image.fromarray(frame, mode="RGB").save(png_path, compress_level=1)
        with Image.open(png_path) as check_im:
            assert check_im.size == (width, height), (
                f"1:1 native keyframe size mismatch: saved {check_im.size} vs ({width}, {height})"
            )
        qa = analyze_frame_defects(frame)
        qa["frame_1based"] = int(kf1)
        qa["frame_0based_used"] = int(idx0)
        qa["png_path"] = str(png_path)
        qa["resolution"] = f"{width}x{height}"
        results.append(qa)
    return results


def read_mp4_rgb_frames(mp4_path: Path) -> np.ndarray:
    if not mp4_path.is_file():
        raise FileNotFoundError(f"Baseline MP4 not found: {mp4_path}")
    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {mp4_path}")
    frames: List[np.ndarray] = []
    try:
        while True:
            ok, bgr = cap.read()
            if not ok or bgr is None:
                break
            frames.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    if not frames:
        raise RuntimeError(f"Decoded 0 frames from {mp4_path}")
    return np.stack(frames, axis=0)


def compare_against_baseline_frames(
    cand_frames: np.ndarray,
    ref_frames: np.ndarray,
    keyframes_1based: Sequence[int],
) -> Dict[str, Any]:
    if cand_frames.shape[1:] != ref_frames.shape[1:]:
        raise ValueError(
            f"Resolution mismatch vs baseline: candidate {cand_frames.shape} vs baseline {ref_frames.shape}"
        )
    n_cmp = min(cand_frames.shape[0], ref_frames.shape[0])
    psnrs: List[float] = []
    ssims: List[float] = []
    for i in range(n_cmp):
        psnrs.append(compute_frame_psnr(cand_frames[i], ref_frames[i]))
        ssims.append(compute_frame_ssim(cand_frames[i], ref_frames[i]))

    kf_metrics: Dict[str, Dict[str, float]] = {}
    for kf1 in keyframes_1based:
        idx0 = min(max(0, int(kf1) - 1), n_cmp - 1)
        kf_metrics[f"frame_{kf1:03d}"] = {
            "psnr_db": round(psnrs[idx0], 3),
            "ssim": round(ssims[idx0], 5),
        }

    return {
        "compared_frames": n_cmp,
        "candidate_frames": int(cand_frames.shape[0]),
        "baseline_frames": int(ref_frames.shape[0]),
        "mean_psnr_db": round(float(np.mean(psnrs)), 3),
        "min_psnr_db": round(float(np.min(psnrs)), 3),
        "p10_psnr_db": round(float(np.percentile(psnrs, 10)), 3),
        "mean_ssim": round(float(np.mean(ssims)), 5),
        "min_ssim": round(float(np.min(ssims)), 5),
        "keyframes": kf_metrics,
    }


def write_qa_reports(report_dir: Path, report: Dict[str, Any]) -> Tuple[Path, Path]:
    report_dir.mkdir(parents=True, exist_ok=True)
    json_path = report_dir / "qa_report.json"
    txt_path = report_dir / "qa_report.txt"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lines = [
        f"=== H3 P1-D Decode & QA Report ({report.get('mode', 'real')}) ===",
        f"Overall Status : {'PASS' if report['overall_passed'] else 'FAIL'}",
        f"Stage          : {report['stage']}",
        f"Output MP4     : {report['out_mp4']}",
        f"Resolution     : {report['width']}x{report['height']} @ {report['fps']} fps ({report['num_frames']} frames)",
        f"AudioQA        : {'PASS' if report['audio_qa']['passed'] else 'FAIL'} "
        f"(rms={report['audio_qa'].get('rms')}, peak={report['audio_qa'].get('peak')})",
        "Keyframes (1:1 Native):",
    ]
    for kf in report["keyframes_qa"]:
        status = "PASS" if kf["passed"] else f"FAIL ({'; '.join(kf['reasons'])})"
        lines.append(
            f"  - frame {kf['frame_1based']:3d} [{kf['resolution']}]: {status} | "
            f"luma={kf['luma_mean']:.1f}±{kf['luma_std']:.1f} sat={kf['sat_mean']:.1f} "
            f"col2px={kf['col_2px_polarity_ratio']:.2f} -> {kf['png_path']}"
        )
    if report.get("baseline_comparison") is not None:
        bc = report["baseline_comparison"]
        lines.append(
            f"Baseline Compare ({report.get('baseline_mp4')}): "
            f"frames={bc['compared_frames']} mean_PSNR={bc['mean_psnr_db']:.2f} dB "
            f"(min={bc['min_psnr_db']:.2f} dB), mean_SSIM={bc['mean_ssim']:.4f} "
            f"(min={bc['min_ssim']:.4f})"
        )
    txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return json_path, txt_path


def _free_gpu_memory(comfy_mm=None) -> None:
    if comfy_mm is not None:
        comfy_mm.unload_all_models()
        comfy_mm.soft_empty_cache()
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


@torch.inference_mode()
def run_real_decode_and_compare(args: argparse.Namespace) -> None:
    if COMFY_ROOT not in sys.path:
        sys.path.insert(0, COMFY_ROOT)

    import comfy.model_management as comfy_mm
    import comfy.sd
    import comfy.utils

    check_ffmpeg_available()
    if not args.latent.is_file():
        raise FileNotFoundError(f"Input latent_out.safetensors not found: {args.latent}")

    with safe_open(str(args.latent), framework="pt", device="cpu") as f:
        keys = set(f.keys())
        v_key = "video_latent" if "video_latent" in keys else "video"
        a_key = "audio_latent" if "audio_latent" in keys else "audio"
        if v_key not in keys or a_key not in keys:
            raise KeyError(f"Expected video_latent & audio_latent in {args.latent}, found {sorted(keys)}")
        video_latent = f.get_tensor(v_key).to(torch.float32).contiguous()
        audio_latent = f.get_tensor(a_key).to(torch.float32).contiguous()
        latent_meta = dict(f.metadata() or {})

    assert torch.isfinite(video_latent).all(), "video_latent contains NaN/Inf"
    assert torch.isfinite(audio_latent).all(), "audio_latent contains NaN/Inf"

    stage = args.stage
    if stage is None:
        stage = "544p" if int(video_latent.shape[3]) <= 40 else "1088p"

    # Step 1: Video VAE Decode -> uint8 RGB frames on CPU -> free VRAM
    print(f"[1/3] Decoding video_latent {tuple(video_latent.shape)} with {args.video_vae}", flush=True)
    v_sd, v_meta = comfy.utils.load_torch_file(str(args.video_vae), return_metadata=True)
    video_vae = comfy.sd.VAE(sd=v_sd, metadata=v_meta)
    decoded_vid = video_vae.decode(video_latent)
    if decoded_vid.ndim == 5:
        decoded_vid = decoded_vid.reshape(-1, decoded_vid.shape[-3], decoded_vid.shape[-2], decoded_vid.shape[-1])
    frames_u8 = (
        torch.clamp(decoded_vid.detach().cpu().float() * 255.0 + 0.5, 0.0, 255.0)
        .to(torch.uint8)
        .numpy()
    )
    del decoded_vid, video_vae, v_sd, v_meta
    _free_gpu_memory(comfy_mm)

    # Step 2: Audio VAE Decode -> ComfyUI std*5 clamp normalization -> CPU numpy -> free VRAM
    print(f"[2/3] Decoding audio_latent {tuple(audio_latent.shape)} with {args.audio_vae}", flush=True)
    a_sd, a_meta = comfy.utils.load_torch_file(str(args.audio_vae), return_metadata=True)
    audio_vae = comfy.sd.VAE(sd=a_sd, metadata=a_meta)
    decoded_aud = audio_vae.decode(audio_latent)
    if decoded_aud.ndim == 3 and decoded_aud.shape[-1] == 2 and decoded_aud.shape[1] != 2:
        decoded_aud = decoded_aud.movedim(-1, 1)  # [1, 2, L]
    std = torch.std(decoded_aud, dim=[1, 2], keepdim=True) * 5.0
    std[std < 1.0] = 1.0
    decoded_aud = (decoded_aud / std).detach().cpu().float()
    audio_sr = int(getattr(audio_vae, "audio_sample_rate_output", getattr(audio_vae, "audio_sample_rate", args.audio_sr)))
    waveform_np = decoded_aud[0].numpy()  # [2, L]
    del decoded_aud, audio_vae, a_sd, a_meta
    _free_gpu_memory(comfy_mm)

    # Step 3: Mux MP4 + Extract 1:1 Keyframes + QA + Optional Baseline Compare
    print(f"[3/3] Muxing {args.out_mp4} and running 1:1 frame QA", flush=True)
    mux_frames_and_audio_mp4(frames_u8, waveform_np, args.out_mp4, fps=args.fps, audio_sr=audio_sr)
    keyframes_qa = extract_native_keyframes(frames_u8, args.keyframes, args.report_dir / "keyframes")
    audio_qa = analyze_audio_waveform(waveform_np, sample_rate=audio_sr)

    baseline_mp4 = args.baseline_mp4
    if baseline_mp4 is None and not args.no_baseline:
        cand_base = Path(DEFAULT_BASELINE_544P if stage == "544p" else DEFAULT_BASELINE_1088P)
        if cand_base.is_file():
            baseline_mp4 = cand_base

    baseline_cmp: Optional[Dict[str, Any]] = None
    if baseline_mp4 is not None:
        ref_frames = read_mp4_rgb_frames(baseline_mp4)
        baseline_cmp = compare_against_baseline_frames(frames_u8, ref_frames, args.keyframes)

    overall_passed = all(k["passed"] for k in keyframes_qa) and audio_qa["passed"]
    report: Dict[str, Any] = {
        "mode": "real",
        "stage": stage,
        "overall_passed": overall_passed,
        "latent_path": str(args.latent),
        "latent_metadata": latent_meta,
        "out_mp4": str(args.out_mp4),
        "num_frames": int(frames_u8.shape[0]),
        "height": int(frames_u8.shape[1]),
        "width": int(frames_u8.shape[2]),
        "fps": args.fps,
        "audio_qa": audio_qa,
        "keyframes_qa": keyframes_qa,
        "baseline_mp4": str(baseline_mp4) if baseline_mp4 is not None else None,
        "baseline_comparison": baseline_cmp,
    }
    json_path, txt_path = write_qa_reports(args.report_dir, report)
    print(txt_path.read_text(encoding="utf-8"), end="", flush=True)
    print(f"[REPORT] JSON={json_path} TXT={txt_path}", flush=True)
    if not overall_passed:
        sys.exit(2)


def run_dry_run(args: argparse.Namespace) -> None:
    """Pure-CPU self-test verifying ffmpeg, VAE/baseline assets, defect tripwires, muxing & PSNR/SSIM."""
    ffmpeg_bin = check_ffmpeg_available()
    for required_file in (args.video_vae, args.audio_vae):
        if not Path(required_file).is_file():
            raise FileNotFoundError(f"Required VAE model missing on disk: {required_file}")
    for bpath in (DEFAULT_BASELINE_544P, DEFAULT_BASELINE_1088P):
        if not Path(bpath).is_file():
            raise FileNotFoundError(f"Expected baseline MP4 missing: {bpath}")

    # Negative tripwire checks: verify defect detector catches flat gray screen & 2px vertical grid!
    gray_bad = np.full((64, 96, 3), 128, dtype=np.uint8)
    assert not analyze_frame_defects(gray_bad)["passed"], "Defect detector failed to catch flat gray screen"

    grid_bad = np.zeros((64, 96, 3), dtype=np.uint8)
    yy, xx = np.meshgrid(np.arange(64), np.arange(96), indexing="ij")
    base_pat = np.clip(60 + xx + yy, 0, 220).astype(np.uint8)
    grid_bad[..., 0] = base_pat
    grid_bad[..., 1] = np.clip(base_pat + 25, 0, 250)
    grid_bad[..., 2] = np.clip(220 - yy * 2, 20, 240)
    # Inject severe 2px column jump ([A, A, B, B, ...])
    grid_bad[:, (xx[0] // 2) % 2 == 1, :] = np.clip(
        grid_bad[:, (xx[0] // 2) % 2 == 1, :].astype(np.int32) + 30, 0, 255
    ).astype(np.uint8)
    assert not analyze_frame_defects(grid_bad)["passed"], "Defect detector failed to catch 2px patch grid"

    # Synthesize clean 124-frame colorful moving test clip + 32kHz stereo chord on CPU
    n_frames, h, w = 124, 136, 240
    y_grid = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None]
    x_grid = np.linspace(0.0, 1.0, w, dtype=np.float32)[None, :]
    frames = np.empty((n_frames, h, w, 3), dtype=np.uint8)
    for t in range(n_frames):
        phase = 2.0 * math.pi * (t / float(n_frames))
        r = 127.5 + 95.0 * np.sin(2.0 * math.pi * (2.0 * x_grid + y_grid) + phase)
        g = 127.5 + 90.0 * np.cos(2.0 * math.pi * (x_grid - 1.5 * y_grid) + 0.7 * phase)
        b = 127.5 + 85.0 * np.sin(2.0 * math.pi * (1.2 * x_grid + 2.2 * y_grid) - 0.5 * phase)
        frames[t] = np.clip(np.stack([r, g, b], axis=-1), 0.0, 255.0).astype(np.uint8)

    num_samples = int(round((n_frames / float(args.fps)) * args.audio_sr))
    t_aud = np.arange(num_samples, dtype=np.float32) / float(args.audio_sr)
    waveform = np.stack(
        [
            0.25 * np.sin(2.0 * math.pi * 440.0 * t_aud),
            0.25 * np.sin(2.0 * math.pi * 554.37 * t_aud),
        ],
        axis=0,
    ).astype(np.float32)

    report_dir = args.report_dir
    report_dir.mkdir(parents=True, exist_ok=True)
    dry_mp4 = report_dir / "dry_run_out.mp4"
    mux_frames_and_audio_mp4(frames, waveform, dry_mp4, fps=args.fps, audio_sr=args.audio_sr)

    keyframes_qa = extract_native_keyframes(frames, args.keyframes, report_dir / "keyframes")
    audio_qa = analyze_audio_waveform(waveform, sample_rate=args.audio_sr)
    assert all(k["passed"] for k in keyframes_qa), f"Clean synthetic keyframes failed QA: {keyframes_qa}"
    assert audio_qa["passed"], f"Clean synthetic audio failed QA: {audio_qa}"

    # Perturb by +-2 gray levels as synthetic baseline reference and verify PSNR/SSIM
    rng = np.random.default_rng(20261215)
    ref_frames = np.clip(
        frames.astype(np.int16) + rng.integers(-2, 3, size=frames.shape, dtype=np.int16), 0, 255
    ).astype(np.uint8)
    baseline_cmp = compare_against_baseline_frames(frames, ref_frames, args.keyframes)
    assert baseline_cmp["mean_psnr_db"] > 40.0 and baseline_cmp["mean_ssim"] > 0.98, (
        f"Unexpected synthetic PSNR/SSIM: {baseline_cmp}"
    )

    report = {
        "mode": "dry_run",
        "stage": args.stage or "544p",
        "overall_passed": True,
        "out_mp4": str(dry_mp4),
        "num_frames": n_frames,
        "height": h,
        "width": w,
        "fps": args.fps,
        "audio_qa": audio_qa,
        "keyframes_qa": keyframes_qa,
        "baseline_mp4": "synthetic_perturbed_ref",
        "baseline_comparison": baseline_cmp,
    }
    json_path, txt_path = write_qa_reports(report_dir, report)
    print(
        f"[DRY-RUN OK] ffmpeg={ffmpeg_bin} mp4={dry_mp4} ({dry_mp4.stat().st_size} B) "
        f"keyframes={[k['frame_1based'] for k in keyframes_qa]} "
        f"mean_PSNR={baseline_cmp['mean_psnr_db']:.2f}dB mean_SSIM={baseline_cmp['mean_ssim']:.5f} "
        f"report={json_path} (CPU-only)"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Decode H3 latent_out.safetensors and run QA/baseline comparison")
    parser.add_argument("--latent", type=Path, default=(Path(__file__).resolve().parent.parent / "build/latent_out_544p.safetensors"))
    parser.add_argument("--out-mp4", type=Path, default=(Path(__file__).resolve().parent.parent / "build/h3_out_544p.mp4"))
    parser.add_argument("--report-dir", type=Path, default=(Path(__file__).resolve().parent.parent / "build/qa_report"))
    parser.add_argument("--stage", choices=["544p", "1088p"], default=None)
    parser.add_argument("--video-vae", type=Path, default=Path(DEFAULT_VIDEO_VAE))
    parser.add_argument("--audio-vae", type=Path, default=Path(DEFAULT_AUDIO_VAE))
    parser.add_argument("--baseline-mp4", type=Path, default=None)
    parser.add_argument("--no-baseline", action="store_true", help="Skip baseline MP4 PSNR/SSIM comparison")
    parser.add_argument("--keyframes", type=int, nargs="+", default=list(DEFAULT_KEYFRAMES_1BASED))
    parser.add_argument("--fps", type=int, default=24)
    parser.add_argument("--audio-sr", type=int, default=32000)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--dry-run", action="store_true", help="Pure-CPU self-test (zero GPU access)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.dry_run:
        run_dry_run(args)
        return
    run_real_decode_and_compare(args)


if __name__ == "__main__":
    main()
