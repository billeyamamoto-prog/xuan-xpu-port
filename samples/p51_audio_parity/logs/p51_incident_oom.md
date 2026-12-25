# Phase 51 incident: host OOM during chaos probe (2026-12-24 16:35–16:45 UTC; 00:35–00:45 +08)

- Event: my `p51_gold20_chaos.py` called `p13b_open(CKPT, 50, 1)` **4 times in one process**
  (base + 3 perturbed trials), each loading the ~20.3 GiB DiT weights into device + host
  staging and never freeing the previous P6Ctx (p13b_close does not call p6_close; weights are
  leaked by design "device memory is reclaimed by process exit").  ~4 x 20.3 GiB = ~81 GiB
  device demand on a 32 GiB device → the process hung in p13b_open (t2) and the host hit
  global OOM at 00:45:08 (+08): dmesg `sshd invoked oom-killer`, `postgres invoked oom-killer`,
  killed dbus-daemon + systemd user instance; sshd stopped answering for ~10 min (banner
  exchange timeout until 00:47 UTC+8; back 00:47:32).  GPU did NOT reset: dmesg `Engine reset`
  count stayed 1 (baseline; last reset 2026-12-24 16:19:04 +08, before Phase 50).  Oops 0.
  xpu-smi: GPU Memory Used 228 MiB idle, 0% util; 0 zombies; owner containers healthy (6 up,
  open-webui / artex-postgres / artex-docker-socket-proxy healthy); uptime continuous
  (2 days 8:07, no reboot).  No owner venv / ~/h3-intel / system packages modified.
- Culprit: my script (repeated opens), NOT a DiT/GPU fault; no kernel was run for t2.
  Partial outputs: chaos/base (ok), chaos/t0 (ok), chaos/t1 (ok) — 3 full layer_20 dumps;
  chaos/t2 empty.  Memory now back to 29 GB available.
- Rule reinforced: ONE p13b_open per process; close via process exit; never reopen per trial.
- Re-run design (safe): single p13b_open in ONE process; the probes are cheap relative to
  the weights: base + perturbed inputs via p6_upload + p13b_forward_fp(P13B_LAYER_ONLY=20)
  reused handle; timeout 420s; pre/post gate (dmesg resets, Oops, zombies, healthy, xpu-smi,
  free).
