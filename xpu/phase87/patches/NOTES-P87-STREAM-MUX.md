# P87 NOTES — streaming chunked mux (Roadmap M1.4, item: post-decode overlap)

Static implementation task; no B70, no DPC++, nothing committed. Deliverables: this design + the
interaction matrix, `patches/p87_p11_stream_mux.{patch,py}` (runner, base md5
3b70db9420bedbac4c39e2bf6071e28a = the p85 tree runner), `patches/p87_vendor_on_chunk.{patch,py}`
(vendor snapshot hook), `patches/P87-WEIGHT-CACHE-DESIGN.md` (Task 2), `VERIFICATION-P87.md` (Task 3).

## 0. What Phase 85/86 left as the starting point (measured)

- p86 single gated run: wall 65.372 s, total 61.613 s, **decode 55.407 s unchanged (GPU-bound:
  92.46 % device-async, CPU enqueue 7.54 %)**, mux 1.585 s, timings gap 2.569 s; mp4 3a4c13da… /
  wav d5bb3569… / frames 75ce3e6a… / previews byte-identical to p83/p84/p85.
- p86 segments (toggles on): t_uint8_d2h 0.414, t_av_import 0.046, t_mux 1.585, t_audio (thread)
  0.074+1.807, t_np_save 4.851 + t_previews 1.089 (artifact thread, out-of-band), comfy import 1.810.
- SDPA lever dead (4.6 %); tile-batch rejected; weight-DEQUANT cache not applicable (no XPU dequant —
  eager int8 backend); weight-copy eager body = 799.9 ms ENQUEUE only (~0 wall, see
  P87-WEIGHT-CACHE-DESIGN.md).
- **Remaining serial post-decode video chain = t_uint8_d2h (0.414) + mux (1.585) ≈ 2.0 s** — this is
  what the streaming mux removes from the critical path.

## 1. Design

### 1.1 Why per-chunk streaming CAN overlap this decode (the key structural fact)

`comfy.sd.VAE.decode` preallocates the chunked-io output buffer on `self.output_device =
model_management.intermediate_device()` (public sd.py line 1207; Phase 86 confirmed it is **CPU**
on this setup). `MiniMaxH3VideoVAE.decode_temporal.write_part` therefore copies each finalized
chunk **XPU→CPU in the in-order queue** — chunk data lands on the host progressively DURING the
decode (each copy executes after its own chunk's tiles, before later chunks' work). A consumer
thread that waits on a **`torch.xpu.Event` recorded right after each copy** gets a per-chunk
progress point that does NOT wait for later chunks — that is the mechanism that makes true
encode/mux overlap possible on a single in-order queue.

Consequences baked into the design (each one is fail-closed in code):
- The runner callback (fired at ENQUEUE time inside `decode_temporal`) must be O(microseconds):
  record event + `queue.put` — nothing else on the decode thread.
- The consumer does the uint8 conversion + `av` encode + mux.
- If the buffer turns out NOT to be on CPU (`dec.device.type != "cpu"`), the consumer raises →
  legacy fallback (the design does not silently accept a degenerate queue-order D2H).
- If `torch.xpu.Event` is unavailable → same fallback.

### 1.2 The vendor hook (chosen integration: optional callback, default None)

Chosen over runner-side sharding because runner-side sharding cannot start before `decode()`
returns (the whole point is overlap with the decode tail). The vendor edit is 6 small literal
replacements on the TREE's vendor snapshot (`P86_VENDOR`-style copy, never the owner vendor):

- `decode_temporal(self, z, output_buffer=None, on_chunk_finalize=None)`; after the `write_pos +=
  copy_frames` inside `write_part`: `if on_chunk_finalize is not None: on_chunk_finalize(dec, write_pos)`.
- `decode(self, z, output_buffer=None, on_chunk_finalize=None)` forwards it on the temporal path;
  the **noncausal** and **still-frame** branches raise `NotImplementedError` when a callback is
  supplied (fail-closed: those paths would mis-stream; sd.py's `raise_non_oom` re-raises the
  non-OOM error instead of falling into tiled decode).
- `on_chunk_finalize=None` default ⇒ byte-identical legacy decode (and the hook never fires).

Runner wiring (no `vae_options` — `decode_output_shape()` cannot accept the kwarg): an
**instance-level decode wrapper** (the p86-accepted monkeypatch pattern) binds the callback for the
duration of the decode call and is removed in a `finally`. The runner pre-checks
`inspect.signature(...decode_temporal)` for the kwarg; if missing (vendor patch not applied) it
disables streaming loudly BEFORE the decode and runs the legacy path — the runner patch alone is
safe to apply.

### 1.3 Output equivalence (why the mp4 is expected byte-identical)

- **Pixels**: the per-chunk conversion `dec[:, :, s:e].movedim(1,-1).clamp(0,1)*255 → round →
  uint8` is elementwise-identical to the legacy whole-tensor conversion at the same positions
  (no reductions; verified arithmetic; numpy-level unit check included in the patch sanity tests).
  The accumulated `fr_all` is byte-identical to the legacy `fr` ⇒ `frames_uint8.npy` (75ce3e6a…)
  and the 5 previews are byte-identical.
- **Container**: same filename, same `av.open(mode="w")`, same stream-add ORDER (libx264 then
  aac 32 kHz stereo — added upfront in the consumer, matching the legacy order), same packet
  order (all video packets before all audio packets — audio is only encoded after the video loop
  ends, exactly like legacy), same encoder settings (crf 20 / preset fast), same single encoder
  session fed frame-by-frame in the same order (the legacy loop is already per-frame; streaming
  only spaces the calls over time, and x264 output is a deterministic function of the input
  sequence + settings).
- **wav**: unchanged code path (`audio_wav` → wave) ⇒ byte-identical (d5bb3569…).
- If bytes still drift (e.g. a PyAV/x264 version nuance): the verification gate falls back to
  **frame-exact uint8 equality** (decode the mp4 → frames vs the 75ce3e6a… anchor) per the
  M1.4 rescope plan; either gate passing is a PASS, and the report records which gate was used.

### 1.4 Fail-closed behaviour (never a broken file)

Every failure inside the consumer (or the pre-decode setup) is captured in `_stream_state["err"]`;
the main thread then: deletes the partial `out_mp4`, re-muxes with `_mux_legacy_whole(fr, wav)` —
an exact copy of the legacy whole-file mux — and tags `timings["stream_mux_fell_back"]=True`
(loud `[orch]` line). The fallback inputs are always available: `frames` (the decode output) is
untouched by the consumer, and `fr_all` is used only when fully populated (`_fr_all_ready`).
If the fallback itself raises, the exception propagates (rc≠0, gate fails loudly). Failure modes:

| Failure | Detection | Result |
|---|---|---|
| vendor kwarg missing / shape helper fails / av import fails / xpu Event missing | pre-decode try/except | `[orch] stream mux: DISABLED` → legacy path before the decode |
| buffer not on CPU / event None / parts timeout | consumer raises | fallback → legacy mux from `frames` |
| consumer encode/mux error | consumer raises | fallback → legacy mux from `fr_all` (+wav) |
| audio thread failed (`audio_wav=None`) | consumer sees None on `audio_q` | fallback → legacy no-audio mux (byte-equivalent to legacy behavior in that scenario) |
| consumer hang | join timeout (`P11_VAE_STREAM_TIMEOUT_S`, default 600) | err → fallback |
| fallback mux raises | propagates | rc≠0 → gate fails loudly |

### 1.5 Interaction matrix — P11_VAE_STREAM_MUX × ASYNC_IO × AUDIO_THREAD (all four combos + off)

| STREAM_MUX | ASYNC_IO | AUDIO_THREAD | Behaviour |
|---|---|---|---|
| **0** (default) | any | any | **Legacy p85 path, byte-identical** — all P87 code is behind `if _stream` guards; the only unconditional additions are two stdlib imports, one env read, and an early `fps`/`out_mp4` assignment (pure path computation). |
| **1** | 0 | 0 | Consumer converts+encodes+muxes video chunks during the decode; post-decode: audio runs INLINE (main thread, ~1.9 s), then the wav is handed to the consumer (aac + close ~0.2 s); `np.save`+previews run INLINE after the consumer join (serial +5.9 s to the tail — legal but slow; documented, not recommended). |
| **1** | 0 | 1 | As above but audio on the worker thread (post-decode join ≈1.8 s overlaps the artifact-free tail); artifacts inline afterwards. |
| **1** | 1 | 0 | Artifacts thread starts once `_fr_all_ready` is set (post-decode; `fr_all` complete+immutable by then); audio inline; consumer closes after audio. |
| **1** | 1 | 1 | **Recommended (p86-equivalent config + streaming)**: video encode+mux during decode; post-decode the audio thread (1.8 s) and artifact thread (5.9 s) overlap; main joins audio → hands wav → joins consumer → joins artifacts. Expected post-decode serial tail ≈ 2.1 s. |

Explicit interaction rules encoded in the patch:
1. `_write_artifacts` accepts numpy `fr_all` OR torch `fr` (isinstance check) — needed because
   streaming completes `fr_all` before the artifacts start, legacy converts to a torch tensor.
2. The artifact thread starts only after `_fr_all_ready` in streaming mode (so it never reads a
   partially-filled buffer; if the stream fails early, artifacts run on the legacy `fr` instead).
3. The audio block is UNCHANGED from p85 (thread or inline, join before the mux stage); streaming
   only replaces "mux on the main thread" with "audio handoff to the already-running consumer".
4. `timings["mux_s"]` in streaming success = the consumer's full container wall (overlaps the
   decode; noted in `timings["stream_mux"]`), keeping the schema key present for the collectors;
   `timings["stream_mux_fell_back"]` and `timings["stream_mux"]` are new keys (additive only).
5. `t_av_import_s` in streaming mode is measured pre-decode (moved with the import); schema key kept.

### 1.6 Compliance

- **No new GPU kernels** — the consumer is CPU-side (PyAV + numpy + torch-CPU ops on the host
  buffer); the only GPU-adjacent calls are the already-existing in-queue XPU→CPU copies and
  `torch.xpu.Event` records (progress markers on the SAME in-order queue — no second stream,
  no cross-queue ordering). Single in-order queue preserved ✓.
- **VRAM < 28 GiB** — the consumer adds ZERO VRAM (the output buffer already exists; `fr_all` is
  host RAM +384 MiB; host avail min was 24.6 GB in p86) ✓.
- **WI / SLM limits** — n/a (no custom kernels) ✓.
- **Fail-closed** — §1.4 ✓. **Default off = bit-identical** — §1.5 row 1 ✓.

### 1.7 Expected saving (honest)

The removable serial post-decode video chain is `t_uint8_d2h 0.414 + mux 1.585 ≈ 2.0 s`, minus the
consumer's post-decode tail (last-chunk encode + video flush + aac encode + container close ≈
0.2–0.4 s) ⇒ **expected wall −1.5–2.5 s** (65.372 → ≈ 63.0–64.0 s; total_s 61.613 → ≈ 59.3–60.3 s).
The task brief's "−2–3 s" is the optimistic bound; more than −2.5 s is not available on this path
because the audio decode (1.81 s) must stay serial (GPU saturated during decode — Phase 84/86
saturation principle). A follow-on lever (out of P87 scope, noted for the roadmap): run the audio
VAE decode on **CPU** inside the audio thread DURING the decode (Phase-29 evidence: CPU audio ≈
GPU audio ±3 %; the decode's enqueue thread uses ~7.5 % of one core) — that would hide the whole
1.8 s and bring the post-decode tail to ~0.3 s (≈ −3.5–3.9 s total), at the cost of a device-placement
change that needs its own parity/VRAM check.

### 1.8 Assumptions and drift risks (stated explicitly)

| # | Assumption | Class | Where it is verified |
|---|---|---|---|
| A1 | The runner base is the p85 tree (p11_run.py md5 3b70db94…). The worktree copy here is the pre-p85 original (5e63083b…) — the p85 diff was reconstructed from ref-m14b/p85_patches and **reproduced md5 3b70db94… exactly** (checked). | base | patcher md5 gate (fail-closed) |
| A2 | The B70 p86 tree's ACTIVE runner (cc756276…) has profiler lines inside my hunk contexts → the patch must target `p11_run.py.p86.orig` (or a p85-derived p87 tree). | drift risk | patcher md5 gate + RUNBOOK note |
| A3 | The vendor snapshot's `decode_temporal`/`write_part` bodies match the public-master literals the patcher asserts (Phase 86 profiled exactly these; the p86 vendor snapshot md5 46834758… ≠ my public-master fetch ff8c7c12… — the patcher is literal-context based, not md5-based, and **fails closed** if any context differs). | drift risk | patcher --check on the B70 snapshot |
| A4 | The chunked-io output buffer is on CPU (`intermediate_device()`), so write_part copies are the progressive D2H. | [B70] verify | built into the consumer: `dec.device.type != "cpu"` → fail-closed fallback (and the P87 run log prints it) |
| A5 | `torch.xpu.Event.record/synchronize` gives a per-chunk progress point on the in-order queue. | [B70] verify | first gated run IS the test; wrong semantics → visible as no overlap (mux_s unchanged) or fallback |
| A6 | x264/aac determinism for identical frames+settings+order → byte-identical mp4. | [B70] verify | sha256 gate vs 3a4c13da…; frame-exact uint8 gate as fallback |
| A7 | `decode_output_shape()` accepts the latent shape tuple and returns (1,3,124,768,1344) for this checkpoint. | [INFERRED public source] | pre-decode try/except → fail-closed |

## 2. What P87 answers / cannot

Answers: does streaming chunked mux deliver the overlap on the real path (wall, mux_s, gap), does
it preserve byte-identical outputs (or frame-exact), do the four toggle combinations behave as
documented, does the vendor hook change the decode (it must not: decode 55.4 s ± noise).
Cannot answer without the B70 run: A4/A5/A6 semantics, the exact wall delta (±noise), and whether
the fallback path ever triggers in practice.
