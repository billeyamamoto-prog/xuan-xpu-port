# Head-to-head comparison (per-stage; PROTOCOL.md section 5)

Cells: ['omni/res8_a', 'port/res8_port']

| stage | port | omni | ratio port/omni | comparable | note |
|---|---|---|---|---|---|
| end_to_end_wall_s (includes different load paths - see PROTOCOL.md 5.3) | 292.654 | 5.005 | 58.472 | labeled | load paths differ structurally |
| dit_sampler_s (port native vs omni decomp-B, single sample) | 212.442 | None | - | yes | both dense base recipe, same weights |
| per_step_s (port native vs omni B-C derived, single sample) | 26.206 | None | - | yes | both dense base recipe, same weights |
| vae_decode_s (port int8 native vs omni A-B = decode+encode, single sample) | 55.537 | None | - | partial | omni value includes CreateVideo+SaveVideo; port mux reported separately |
| te_encode_s | None | None | - | NON-COMPARABLE | TE quantization differs (port int8 vs omni nvfp4) unless the aligned cell ran |
| peak_vram_mib (DiT stage) | None | 24950.0 | - | yes | same workload; omni value is whole-container |

## Per-cell stats

### omni/res8_a

```json
{
 "warm_wall_s": {
  "n": 2,
  "median": 5.005,
  "min": 5.004,
  "max": 5.005,
  "stddev": 0.001
 },
 "warm_peak_vram_mib": {
  "n": 2,
  "median": 24950.0,
  "min": 24950,
  "max": 24950,
  "stddev": 0.0
 },
 "cold_wall_s": {
  "n": 1,
  "median": 267.57,
  "min": 267.57,
  "max": 267.57,
  "stddev": null
 },
 "derived_stages": {}
}
```

### port/res8_port

```json
{
 "warm_wall_s": {
  "n": 1,
  "median": 292.654,
  "min": 292.654,
  "max": 292.654,
  "stddev": null
 },
 "warm_sampler_s": {
  "n": 1,
  "median": 212.442,
  "min": 212.442,
  "max": 212.442,
  "stddev": null
 },
 "warm_per_step_s": {
  "n": 1,
  "median": 26.206,
  "min": 26.206,
  "max": 26.206,
  "stddev": null
 },
 "warm_video_vae_decode_s": {
  "n": 1,
  "median": 55.537,
  "min": 55.537,
  "max": 55.537,
  "stddev": null
 },
 "warm_peak_vram_mib": null,
 "cold_wall_s": {
  "n": 1,
  "median": 298.114,
  "min": 298.114,
  "max": 298.114,
  "stddev": null
 }
}
```

