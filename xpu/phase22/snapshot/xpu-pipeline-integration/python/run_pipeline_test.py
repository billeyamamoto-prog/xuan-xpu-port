#!/usr/bin/env python3
# run_pipeline_test.py — Python test driver for xpu-pipeline-integration.
#
# Exercises the host-side pipeline integration using the Python mirrors of the
# delivered modules (items 35/40/42/44) plus the C++ integration program if
# compiled. stdlib only; no GPU, no DPC++, no B70.
# Original code, Apache-2.0, derivative of xuan src/app/h3_twopass_orchestrator.cpp
# and the xuan-XPU pipeline skeleton (item 33).
import math
import os
import subprocess
import sys
from typing import List, Tuple

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "python"))

passed = 0
failed = 0


def check(ok: bool, name: str) -> None:
    global passed, failed
    if ok:
        passed += 1
        print(f"  PASS {name}")
    else:
        failed += 1
        print(f"  FAIL {name}")


def section(name: str) -> None:
    print(f"=== {name} ===")


# ---------------------------------------------------------------------------
# 1. Tokenizer mirror (item 35 python/tokenizer.py) — if available
# ---------------------------------------------------------------------------
def test_tokenizer() -> None:
    section("tokenizer (item 35 python mirror)")
    try:
        from tokenizer import QwenTokenizer, QwenTokenizerConfig  # type: ignore
    except Exception as e:
        print(f"  (skipped: python tokenizer module not importable: {e})")
        return

    vocab_path = "/tmp/xpu_pipeline_test_vocab.json"
    merges_path = "/tmp/xpu_pipeline_test_merges.txt"
    with open(vocab_path, "w") as f:
        f.write('{"a": 0, "b": 1, "c": 2, " ": 3}')
    with open(merges_path, "w") as f:
        f.write("#version: 1.0\n")

    cfg = QwenTokenizerConfig(vocab_json=vocab_path, merges_txt=merges_path)
    tok = QwenTokenizer()
    ok = tok.load(cfg)
    check(ok and tok.is_loaded(), "tokenizer load synthetic vocab")
    if ok:
        ids = []
        ok = tok.encode("a b c", ids)
        check(ok and len(ids) == 5, "tokenizer encode 'a b c' -> 5 ids")
        check(tok.vocab_size() == 4, "tokenizer vocab_size == 4")
    print(f"  (passed={passed} failed={failed})")


# ---------------------------------------------------------------------------
# 2. Sampler mirror (item 35 python/sampler.py) — build_schedule + euler_step
# ---------------------------------------------------------------------------
def test_sampler() -> None:
    section("sampler (item 35 python mirror)")
    try:
        from sampler import SamplerScheduler, SamplerConfig  # type: ignore
    except Exception as e:
        print(f"  (skipped: python sampler module not importable: {e})")
        return

    sched = SamplerScheduler()
    sc = SamplerConfig(steps=10, denoise=1.0, shift_v=12.0, shift_a=3.0,
                       lock_audio=False)
    sv, sa, maps = sched.build_schedule(sc)
    check(len(sv) == 11 and len(sa) == 11, "sigmas length == steps+1")
    check(sv[0] > sv[-1], "sigmas_v decreasing")
    check(sched.total_steps() == 10, "sampler total_steps == 10")

    n = 64
    vx = [1.0] * n
    va = [1.0] * n
    vv = [2.0] * n
    vap = [2.0] * n
    ok = sched.euler_step(vx, vv, n, 0.9, 0.7, va, vap, n, 0.8, 0.6, False)
    expected = 0.6  # 1.0 + (0.7-0.9)*2.0
    check(ok and all(abs(v - expected) < 1e-6 for v in vx),
          "euler_step x_next = x + (sigma_next-sigma)*v_pred")

    va2 = [1.0] * n
    vap2 = [5.0] * n
    ok = sched.euler_step(vx, vv, n, 0.9, 0.7, va2, vap2, n, 0.8, 0.6, True)
    check(ok and all(abs(v - 1.0) < 1e-6 for v in va2),
          "euler_step lock_audio leaves audio unchanged")
    print(f"  (passed={passed} failed={failed})")


# ---------------------------------------------------------------------------
# 3. Preprocess mirror (item 42 python/xpu_preprocess_pipeline.py)
# ---------------------------------------------------------------------------
def test_preprocess() -> None:
    section("preprocess + packed layout (item 42 python mirror)")
    try:
        from xpu_preprocess_pipeline import (
            compute_ref_image_size, sample_ref_video, prep_audio_latent,
            RefImageSpec, RefVideoSpec, RefAudioSpec, RefImageSizeMode,
            resolve_multimodal_refs, build_packed_layout, PreprocessConfig,
        )
    except Exception as e:
        print(f"  (skipped: python preprocess module not importable: {e})")
        return

    cfg = PreprocessConfig()

    # Ref image resize: Match, never upscale, x32 align
    sw, sh = compute_ref_image_size(4096, 2160, 1344, 768, RefImageSizeMode.MAX)
    check(sw == 2048 and sh == 1080, "ref image resize Max 4096x2160 -> 2048x1080")
    sw2, sh2 = compute_ref_image_size(100, 100, 2048, 2048, RefImageSizeMode.MAX)
    check(sw2 == 100 and sh2 == 100, "ref image resize Max never upscale small")

    # Ref video sampling: 17k+5 family
    vs = sample_ref_video(124, 124)
    check(vs.sampled_frames == 124 and vs.latent_t == 37,
          "ref video sample 124 -> latent_t=37")
    check(len(vs.qwen_timestamps_sec) > 0, "qwen timestamps non-empty")

    # Audio pad/trim
    ain = [1.0] * (64 * 10)
    ap = prep_audio_latent(ain, 10, 5)
    check(ap.out_t == 5 and len(ap.latent) == 64 * 5, "audio trim 10->5")
    ap2 = prep_audio_latent([2.0] * (64 * 5), 5, 10)
    check(ap2.out_t == 10 and all(v == 0.0 for v in ap2.latent[320:]),
          "audio pad 5->10 zero silence")

    # Packed layout
    rif = RefImageSpec(1024, 768)
    rvid = RefVideoSpec(640, 360, 124, True, 37)
    pres, blks = resolve_multimodal_refs(1344, 768, 124, "match",
                                         [rif], [rvid], [], cfg)
    check(len(blks) == 2, "2 ref blocks (image + video+audio)")
    layout = build_packed_layout(128, blks, 100, 31, 48, 84, cfg)
    check(layout.text_len == 128, "layout text_len")
    check(layout.audio_t == 100, "layout audio_t")
    check(len(layout.position_ids) % 3 == 0, "layout position_ids [S,3]")
    # kind codes: 0=Text, 1=CondVideo/RefImg, 2=RefAudio, 3=Audio, 4=Video
    kcs = [layout.segments[i + 2] for i in range(0, len(layout.segments), 4)]
    check(0 in kcs, "layout has Text segment (kind=0)")
    check(4 in kcs, "layout has target Video segment (kind=4)")
    check(any(u == 1 for u in layout.img_update),
          "layout target video img_update=1")
    print(f"  (passed={passed} failed={failed})")


# ---------------------------------------------------------------------------
# 4. Compiled C++ integration test (if built)
# ---------------------------------------------------------------------------
def test_cpp_integration() -> None:
    section("compiled C++ integration test")
    test_bin = os.path.join(os.path.dirname(__file__), "..", "build",
                            "xpu_pipeline_integration_test")
    if not os.path.exists(test_bin):
        print(f"  (skipped: {test_bin} not built; run cmake/ninja first)")
        return
    # Write synthetic vocab/merges for tokenizer test
    with open("/tmp/xpu_pipeline_test_vocab.json", "w") as f:
        f.write('{"a": 0, "b": 1, "c": 2, " ": 3}')
    with open("/tmp/xpu_pipeline_test_merges.txt", "w") as f:
        f.write("#version: 1.0\n")
    res = subprocess.run([test_bin], capture_output=True, text=True, timeout=60)
    print(res.stdout)
    if res.stderr:
        print(res.stderr, file=sys.stderr)
    check(res.returncode == 0, "C++ integration test exits 0")


# ---------------------------------------------------------------------------
def main() -> None:
    test_tokenizer()
    test_sampler()
    test_preprocess()
    test_cpp_integration()

    print(f"\n=== Results: passed={passed} failed={failed} ===")
    sys.exit(1 if failed > 0 else 0)


if __name__ == "__main__":
    main()
