# P87 verification plan — ONE gated B70 run (streaming chunked mux)

Baseline anchors (byte-exact, all phases): mp4 `3a4c13dad9d8416860637d7f26287352b2ee2d1dddb29ee95303b06378f0f0e1`
(5,429,415 B) · wav `d5bb3569ade45bfb6bd202b973345b192b41266c2040005d462b4ab7cbb6f07d` (662,444 B) ·
frames_uint8.npy `75ce3e6abce2bb6de572dac304f06d9cc50ce9fe21c96e4198dc3376feeb3dc4` (383,975,552 B) ·
previews ×5 (2e372494… / e6eed331… / ec59a466… / 5284dc11… / a0b78a1d…) · latents
`a211c114a6640fd4049b949caa8969de7c576d69345c7b8b42a98eb07980d8b0` · reference numbers: wall 65.372,
total 61.613, decode 55.407, mux 1.585, gap 2.569, VRAM peak 6,329 MiB (p86).

Safety envelope (identical to p83–p86): one gated run, no retry; baseline resets/oops/oom/zombies
must be 0 (else exit 4, do not run); 2 s xpu-smi + 2 s host-MemAvailable samplers;
`timeout -k 45 --signal=INT 900`; before/after gate snapshot; single process/queue/handle;
VRAM < 28 GiB; anomalies → STOP and report.

## Step 0 — host preflight (no GPU)

```bash
R=/tmp/xuan-xpu-p87                       # cp -a from p85 (recommended; see A2 note for p86)
cp -a /tmp/xuan-xpu-p85 /tmp/xuan-xpu-p87
cd /tmp/xuan-xpu-p87
cp work/xpu/phase11/p11_run.py work/xpu/phase11/p11_run.py.p87.orig
python3 /home/node/.../patches/p87_p11_stream_mux_patcher.py work/xpu/phase11/p11_run.py --check
python3 /home/node/.../patches/p87_p11_stream_mux_patcher.py work/xpu/phase11/p11_run.py
mkdir -p vendor_snapshot && cp -a /home/imbelliz/h3-intel/vendor/ComfyUI vendor_snapshot/ComfyUI  # read-only tree copy (as p86 did)
python3 /home/node/.../patches/p87_vendor_on_chunk_patcher.py vendor_snapshot/ComfyUI/comfy/ldm/minimax/vae.py --check
python3 /home/node/.../patches/p87_vendor_on_chunk_patcher.py vendor_snapshot/ComfyUI/comfy/ldm/minimax/vae.py
/home/imbelliz/h3-intel/.venv-xpu/bin/python -m py_compile work/xpu/phase11/p11_run.py vendor_snapshot/ComfyUI/comfy/ldm/minimax/vae.py
/home/imbelliz/h3-intel/.venv-xpu/bin/python -c "import ast; ast.parse(open('work/xpu/phase11/p11_run.py').read()); ast.parse(open('vendor_snapshot/ComfyUI/comfy/ldm/minimax/vae.py').read()); print('AST OK')"
```

- Any patcher FAIL → STOP (context drift — reconcile by hand, do not force).
- p86-derived tree instead? Apply the runner patch to `work/xpu/phase11/p11_run.py.p86.orig`
  (same md5), then re-apply `p86_patch_p11.py`; OR run p87 without the p86 instrumentation
  (it is not needed for the streaming verification).
- Runner vendor override: the p86 runner honors `P86_VENDOR`; a p85-derived tree does NOT have
  that override — add the same one-line `VENDOR = os.environ.get("P87_VENDOR") or ...` edit
  (p86 diff line pattern) or export nothing and skip the snapshot (then the vendor patch cannot
  be used → streaming will disable loudly; do NOT patch the owner vendor).

## Step 1 — the single gated run

```bash
export P11_VAE_STREAM_MUX=1 P11_VAE_TIMERS=1 P11_VAE_ASYNC_IO=1 P11_VAE_AUDIO_THREAD=1
export P87_VENDOR=$R/vendor_snapshot/ComfyUI      # if the VENDOR override edit was added
bash ./p87_run_vae.sh p87_stream_mux_124f 900     # clone of p86_run_vae.sh with the new exports
```

Pass criteria (all required):

| Gate | Criterion | Expected |
|---|---|---|
| G1 rc/gate | rc=0, resets 0→0, oops 0→0, oom 0→0, zombies 0→0, healthy 3→3 | same as p86 |
| G2 log | `[orch] stream mux: enabled (frames=124, 1344x768, ...)` present; NO `DISABLED` / `FAILED -> legacy` lines | streaming actually ran (if `DISABLED`: vendor patch/hook missing → fix, still a valid legacy run but NOT the P87 measurement) |
| G3 decode unchanged | `video_vae_decode_s` within ±1 s of 55.407 | the consumer must not slow the decode (its CPU work overlaps the enqueue thread's 92 % idle) |
| G4 wall | `wall_s` ≤ 65.372 − 1.5 (≈ ≤63.9); stretch ≤63.0 | expected −1.5–2.5 s; if −<1 s, check `timings["stream_mux"]` + segments (overlap did not materialize → investigate event semantics A5) |
| G5 mp4 | sha256 == 3a4c13da… **(primary)**; if drifted → frame-exact gate: decode mp4 → uint8 frames == 75ce3e6a… npy (numpy all-equal) **(secondary)** | byte-identical expected; frame-exact equality is an explicit PASS per the rescope plan; neither → FAIL |
| G6 wav / npy / previews | wav d5bb3569…, frames 75ce3e6a…, previews ×5 shas | byte-identical (conversion is elementwise; artifacts are the same arrays) |
| G7 format | mp4 duration = 124/24 s ≈ 5.1667 s, 1344×768, h264; wav 2ch 32 kHz 165,600 samples; frames npy shape (124,768,1344,3) uint8, finite (range [0,255]) | unchanged length/fps/format |
| G8 VRAM | peak < 28 GiB (expect ≈ 6.3 GiB, +0 vs p86) | consumer adds no VRAM |
| G9 timings schema | `timings["stream_mux"] = {enabled: true, fell_back: false, frames: 124}`; `p84_segments` present with `t_stream_mux_consumer_s`; `stream_mux_fell_back` ABSENT (or false) | patch health |
| G10 gap accounting | total_s ≈ 59.3–60.3; gap (total − decode − mux_s − audio segs − loads) ≈ ≤1.5 s (mux now overlaps decode; the residual is comfy import + av + tail) | consistent with §1.7 |

Report line format (keep p86 style): wall / total / decode / mux_s / gap / VRAM peak / G1–G10 verdicts
/ which mp4 gate passed (byte vs frame-exact) / any fallback line.

## Stop conditions (any → STOP, no retry, report)

- G1 failures (reset/oops/oom/zombie delta, rc≠0).
- decode regression > +2 s vs 55.407 (the consumer must never slow the decode).
- G5 fails BOTH the byte and frame-exact gates.
- `timings["stream_mux_fell_back"]=true` — outputs are then legacy-valid (still gate on G5–G8
  against the same anchors) but the P87 claim is "streaming did not hold"; report and stop.

## Post-run collection

- `runs/p87_stream_mux_124f/`: run.log, timings_vae.json (+p84_segments +stream_mux), mon.log,
  host_mem.log, gate.log, env_snapshot.txt (record md5s: patched runner, patched vendor vae.py,
  latents, base .orig copies), wall.txt, rc.txt.
- Console summary: one line per G-gate. Compare against the p86 row of the phase table
  (wall 65.372 / total 61.613 / decode 55.407 / mux 1.585 / gap 2.569).
- If PASS: the roadmap M1.4 entry gains "streaming chunked mux: −<measured> s wall, outputs
  byte-identical (or frame-exact)" and the re-scoped stage target arithmetic updates
  (p86 re-scope "VAE stage ≤ 57–58 s" → with streaming, ~57 s becomes the realistic floor:
  decode 55.4 + ~1.5–2 s tail).
