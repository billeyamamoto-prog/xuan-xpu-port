# sampler.py — Euler / res_multistep sampler scheduler (pure Python, host only).
# Mirrors include/sampler.hpp and xuan h3_sampler.cpp. No GPU required.
import math


def time_shift_sigma(sigma, from_shift, to_shift):
    denom_from = from_shift + sigma * (1.0 - from_shift)
    if denom_from == 0.0:
        return 0.0
    base = sigma / denom_from
    denom_to = 1.0 + (to_shift - 1.0) * base
    if denom_to == 0.0:
        return 0.0
    return (to_shift * base) / denom_to


def build_discrete_flow_table_1000(shift_v):
    table = []
    for k in range(1, 1001):
        frac = k / 1000.0
        ts = frac * 1000.0
        t = ts / 1000.0
        table.append(time_shift_sigma(t, shift_v, 1.0))
    return table


def simple_scheduler_from_table(table, steps):
    if steps <= 0 or not table:
        return []
    sigs = []
    ss = len(table) / steps
    n = len(table)
    for x in range(steps):
        offset_from_end = 1 + int(x * ss)
        idx = n - offset_from_end
        idx = max(0, min(n - 1, idx))
        sigs.append(table[idx])
    sigs.append(0.0)
    return sigs


class SamplerScheduler:
    def __init__(self):
        self.sigmas_v = []
        self.sigmas_a = []
        self.unique_t = []
        self.step_maps = []

    def build_schedule(self, cfg):
        table = build_discrete_flow_table_1000(cfg["shift_v"])
        if cfg["denoise"] > 0.9999:
            self.sigmas_v = simple_scheduler_from_table(table, cfg["steps"])
        else:
            new_steps = int(cfg["steps"] / cfg["denoise"])
            full = max(new_steps, cfg["steps"])
            full_sigmas = simple_scheduler_from_table(table, full)
            tail = cfg["steps"] + 1
            if len(full_sigmas) <= tail:
                self.sigmas_v = full_sigmas
            else:
                self.sigmas_v = full_sigmas[-tail:]
        if len(self.sigmas_v) < 2:
            raise ValueError("sigma schedule must have >= 2 entries")
        self.sigmas_a = []
        for sv in self.sigmas_v:
            if sv <= 0.0:
                self.sigmas_a.append(0.0)
            else:
                self.sigmas_a.append(time_shift_sigma(sv, cfg["shift_v"], cfg["shift_a"]))
        self.unique_t = [0.999, 1.0]
        self.step_maps = []
        num_steps = len(self.sigmas_v) - 1
        for s in range(num_steps):
            m = {
                "step": s,
                "sigma_v": self.sigmas_v[s],
                "sigma_v_next": self.sigmas_v[s + 1],
                "sigma_a": self.sigmas_a[s],
                "sigma_a_next": self.sigmas_a[s + 1],
            }
            sv_clamped = max(m["sigma_v"], 1e-6)
            sa_clamped = time_shift_sigma(sv_clamped, cfg["shift_v"], cfg["shift_a"])
            m["t_v"] = 1.0 - sv_clamped
            m["t_a"] = 1.0 if cfg["lock_audio"] else (1.0 - sa_clamped)
            m["t_vcond"] = max(m["t_v"], 0.999)
            m["t_acond"] = max(m["t_a"], 1.0)
            self.unique_t.extend([m["t_v"], m["t_a"], m["t_vcond"], m["t_acond"]])
            self.step_maps.append(m)
        self.unique_t = sorted(set(self.unique_t))
        for m in self.step_maps:
            m["idx_v"] = self.unique_t.index(m["t_v"])
            m["idx_a"] = self.unique_t.index(m["t_a"])
            m["idx_vcond"] = self.unique_t.index(m["t_vcond"])
            m["idx_acond"] = self.unique_t.index(m["t_acond"])
        return self.sigmas_v, self.sigmas_a, self.step_maps

    def euler_step(self, video_x, v_pred_video, sigma_v, sigma_v_next,
                   audio_x, v_pred_audio, sigma_a, sigma_a_next, lock_audio):
        dt_v = sigma_v_next - sigma_v
        for i in range(len(video_x)):
            video_x[i] += dt_v * v_pred_video[i]
        if not lock_audio and audio_x is not None and v_pred_audio is not None:
            dt_a = sigma_a_next - sigma_a
            for i in range(len(audio_x)):
                audio_x[i] += dt_a * v_pred_audio[i]


if __name__ == "__main__":
    import json, sys
    if len(sys.argv) < 5:
        print("usage: sampler.py <steps> <denoise> <shift_v> <shift_a> [dense_steps]")
        sys.exit(2)
    cfg = {
        "steps": int(sys.argv[1]),
        "denoise": float(sys.argv[2]),
        "shift_v": float(sys.argv[3]),
        "shift_a": float(sys.argv[4]),
        "dense_steps": int(sys.argv[5]) if len(sys.argv) > 5 else 4,
        "spark_topk": 0.2,
        "lock_audio": False,
        "reuse_kv": False,
    }
    s = SamplerScheduler()
    sv, sa, maps = s.build_schedule(cfg)
    print("step\tsigma_v\tsigma_v_next\tsigma_a\tsigma_a_next\tt_v\tt_a")
    for m in maps:
        print(f"{m['step']}\t{m['sigma_v']}\t{m['sigma_v_next']}\t{m['sigma_a']}\t{m['sigma_a_next']}\t{m['t_v']}\t{m['t_a']}")
