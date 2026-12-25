#!/usr/bin/env python3
"""Phase-75: summarize an xpu-smi mon.log (per-2s RAW blocks) and host_mem.log.
usage: python p75_mon_summ.py <mon.log> <host_mem.log> [json_out]
Prints peak GPU util / VRAM used / power / core+memory temps, and host MemAvailable min,
plus the count of RAW samples. Uses the max stated in each block's 'avg: X, min: Y, max: Z'
(or the scalar for utilization)."""
import re, sys, json

def parse(mon):
    power, vram, temp_c, temp_m, util = [], [], [], [], []
    vram_peer = []
    with open(mon, errors="replace") as f:
        for ln in f:
            m = re.search(r"GPU Power \(W\)\s+Tile 0: avg: (\d+), min: (\d+), max: (\d+)", ln)
            if m: power.append(int(m.group(3)))
            m = re.search(r"GPU Memory Used \(MiB\)\s+Tile 0: avg: (\d+), min: (\d+), max: (\d+)", ln)
            if m: vram.append(int(m.group(3)))
            m = re.search(r"GPU Core Temperature\s+Tile 0: avg: (\d+), min: (\d+), max: (\d+)", ln)
            if m: temp_c.append(int(m.group(3)))
            m = re.search(r"GPU Memory Temperature\s+Tile 0: avg: (\d+), min: (\d+), max: (\d+)", ln)
            if m: temp_m.append(int(m.group(3)))
            m = re.search(r"GPU Utilization \(%\)\s+Tile 0: (\d+)\s*$", ln)
            if m: util.append(int(m.group(1)))
    return {"power": power, "vram": vram, "temp_core": temp_c, "temp_mem": temp_m, "util": util}

def host(hm):
    av = []
    for ln in open(hm, errors="replace"):
        p = ln.strip().split(",")
        if len(p) >= 3 and p[1] == "avail_mib":
            try: av.append(int(p[2]))
            except ValueError: pass
    return av

mon, hm = sys.argv[1], sys.argv[2]
d = parse(mon); av = host(hm)
out = {
 "raw_samples": len(d["power"]),
 "power_peak_w": max(d["power"]) if d["power"] else None,
 "power_avg_w": round(sum(d["power"]) / len(d["power"]), 1) if d["power"] else None,
 "vram_peak_mib": max(d["vram"]) if d["vram"] else None,
 "vram_avg_mib": round(sum(d["vram"]) / len(d["vram"]), 1) if d["vram"] else None,
 "temp_core_peak_c": max(d["temp_core"]) if d["temp_core"] else None,
 "temp_mem_peak_c": max(d["temp_mem"]) if d["temp_mem"] else None,
 "util_peak_pct": max(d["util"]) if d["util"] else None,
 "util_avg_pct": round(sum(d["util"]) / len(d["util"]), 1) if d["util"] else None,
 "host_avail_min_mib": min(av) if av else None,
 "host_avail_max_mib": max(av) if av else None,
 "host_samples": len(av),
}
print(json.dumps(out, indent=1))
if len(sys.argv) > 3:
    json.dump(out, open(sys.argv[3], "w"), indent=1)
