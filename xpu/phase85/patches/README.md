# P84 patch drafts — DRAFTS ONLY (not applied, not compiled, not run, not committed)

Apply ONLY on a B70 `/tmp/xuan-xpu-p84` tree (`cp -a /tmp/xuan-xpu-p83 /tmp/xuan-xpu-p84`) — never
on the owner's read-only vendor or the p82/p83 trees. `patch` skips the leading comment block.

| File | Target | Toggles (all default OFF) | Expected | Priority |
|---|---|---|---|---|
| `p11_vae_stage_p84.patch` | `work/xpu/phase11/p11_run.py` (md5 5e63083b…) | `P11_VAE_TIMERS=1` (segment timers + decode-drain sync); `P11_VAE_ASYNC_IO=1` (npy+previews on a worker thread, joined after mux; failures re-raised); `P11_VAE_AUDIO_THREAD=1` (audio load+decode on a worker thread, joined before mux) | see NOTES-M14-VENDOR-PATH.md ROII #1–#3: −1.5–4.0 s and −1.8–2.2 s (enable the two thread toggles together — #2 overlaps its GPU work into #1's CPU window); mp4/wav/frames npy expected **sha256-identical** to the p83 default run | ★★★★★ / ★★★★☆ / ★★★★☆ |
| `vendor_decode_batch.patch` | vendored `comfy/ldm/minimax/vae.py` (`_decode_tile_row`) | `P11_VAE_TILE_BATCH=8` (validated default 4 when unset) | −0–0.5 s (GPU is bandwidth-saturated; only trims dispatch); frames expected **relL2 = 0 vs p83** (row-independent batching) | ★★☆ opportunistic |
| `SDPA-PROBE.md` | (design, no patch) | `P11_VAE_SDP_FLASH=1` (mechanics decided AFTER the probe) | conditional −5–15 s; gate vs p83 frames + Phase-50 gold | ★★★★☆ conditional |

Verification rules for every toggle run (from the Phase-83 runner pattern): one gated run per toggle,
no retry; baseline resets/oops/oom/zombies must be 0; `timeout -k 45 --signal=INT 900`; before/after
gate snapshot; single 2 s xpu-smi sampler + 2 s host MemAvailable sampler; VRAM < 28 GiB; parity per
VERIFICATION-P84-85.md. Unset-env runs must be byte-identical to the validated path (spot-check:
same run.log lines, same mp4 sha).
