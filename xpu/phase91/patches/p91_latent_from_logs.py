#!/usr/bin/env python3
"""Phase-91 (CPU-only, pure-python replay from logs): estimate the sampler
trajectory endpoints of the p90 anchor run and of a p91 spectral run from the
per-step `x_v rms / x_a rms` lines of their run logs, and report the implied
consistency (not a substitute for the latent compare).

  For each logged step i: x[i+1] rms is printed.  The step update is
    x_v = exp(-h)*x_v + ... (res_multistep); we can only recompute the
  RATIO r_i = rms(x[i+1]) / rms(x[i]) from the logs.  With the printed final
  rms we integrate the printed per-step rms into the final and report the
  ANCHOR/run ratio of normative power (rms) per step:
      ratio_i = rms_run[i] / rms_anchor[i]   (a 1.0 = same scale, not same vector)
  The visual/audio rms per step of the runs' x_v/x_a are printed by the runner.
usage: python3 p91_latent_from_logs.py <anchor_run_dit.log> <spectral_run_dit.log>
"""
import re, sys, json

def parse(path):
    rv, ra, fin = [], [], []
    for ln in open(path, errors="replace"):
        m = re.search(r"step (\d+): sigma [\d.]+ -> [\d.]+; x_v rms ([\d.]+) x_a rms ([\d.]+) finite=(\w+)/(\w+)", ln)
        if m:
            rv.append(float(m.group(2))); ra.append(float(m.group(3))); fin.append(m.group(4) == "True" and m.group(5) == "True")
    return {"x_v_rms": rv, "x_a_rms": ra, "finite": fin}

a = parse(sys.argv[1]); s = parse(sys.argv[2])
if len(a["x_v_rms"]) != len(s["x_v_rms"]):
    print(json.dumps({"error": "step count mismatch", "a": len(a["x_v_rms"]), "s": len(s["x_v_rms"])})); sys.exit(1)
out = {"anchor": a, "spectral": s,
       "x_v_rms_ratio_per_step": [round(s["x_v_rms"][i] / a["x_v_rms"][i], 4) for i in range(len(a["x_v_rms"]))],
       "x_a_rms_ratio_per_step": [round(s["x_a_rms"][i] / a["x_a_rms"][i], 4) for i in range(len(a["x_a_rms"]))],
       "final_abs_xv_rms_diff": round(s["x_v_rms"][-1] - a["x_v_rms"][-1], 4),
       "final_abs_xa_rms_diff": round(s["x_a_rms"][-1] - a["x_a_rms"][-1], 4)}
print(json.dumps(out, indent=1))
