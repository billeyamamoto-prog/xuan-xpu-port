# Phase 52 harness patches (documents every edit made to the /tmp/xuan-xpu-p52 copy of
# /home/node/.orca/bots/nimnim/xpu-omni-bench; the original bot-2 copy was NOT touched)

1. scripts/monitor_xpu.sh: `xpu-smi process -d 0` -> `xpu-smi ps -d 0` (xpu-smi 2.2.0.20250225 on the
   B70 has no `process` subcommand; `ps` prints `No data` when idle). Same for the busy-check helper.
2. scripts/check_b70_env.sh: `docker image ls` / `docker image inspect` -> `sudo -n docker ...`
   (imbelliz is not in the docker group on the B70; plain docker fails with permission denied).
3. run_omni_cell.sh (new driver, xpu/phase52/patches/): performs the same steps as
   run_omni_t2va.sh (docker run per omni/README.md, /prompt via omni_submit.py, monitor_xpu.sh
   sampler + snapshots) with `sudo -n docker`, a hard submit timeout per run, a MemAvailable check
   before every submit and a cleanup trap (docker stop/rm + monitor stop). The frozen
   run_omni_t2va.sh itself was NOT edited (its `docker` calls would fail on this host);
   run_omni_cell.sh is the executed equivalent. `docker logs -F` in the frozen script is not a
   valid docker logs flag (the frozen script's follower exits with "unknown shorthand flag: 'F'");
   the driver uses `sudo -n docker logs -f`.
4. wall time source: the frozen omni_submit.py greps "Prompt executed in ([0-9.]+) seconds" and
   would record null for runs > 600 s (image ComfyUI main.py prints "HH:MM:SS" instead). All runs
   in this phase were < 600 s; a parse_hms fallback is noted as a required fix, not applied.
5. Variants B/C (SaveLatent) are INVALID on this image: SaveLatent (ComfyUI 0.45.0 nodes.py:558)
   does `samples["samples"].contiguous()` and MiniMax-H3 latents are NestedTensor ->
   AttributeError. Any SaveLatent-terminated decomposition errors after the sampler; it cannot
   time TE+DiT(8) vs TE+DiT(7). Documented as a blocker; no stage decomposition was derived.
