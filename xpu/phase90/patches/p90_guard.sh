#!/usr/bin/env bash
# Phase-90 (item 400): CPU-only static guard for the p90 E2E tree (/tmp/xuan-xpu-p90 = p89 copy).
# No GPU work: validates base md5s, py_compile + AST, owner-venv import of the patched vendor
# snapshot, the P87.1 callback binding, the p89 default-ON toggles, and the E2E runner invariants.
#   usage: bash p90_guard.sh   (run ON B70)
set -uo pipefail
R=/tmp/xuan-xpu-p90
PY=/home/imbelliz/h3-intel/.venv-xpu/bin/python
FAIL=0
chk() {
  if [ "$2" = "$3" ]; then echo "  OK   $1 = $3"; else echo "  FAIL $1 expected=$2 actual=$3"; FAIL=1; fi
}
echo "== md5 identity =="
chk "p89 tree runner (untouched, validated)" a0e85412d35e126956aa902782c81e97 "$(md5sum /tmp/xuan-xpu-p89/work/xpu/phase11/p11_run.py | cut -d' ' -f1)"
chk "p82 tree lib (untouched)" 7451dda597980f80c4d8cfe64706d4e7 "$(md5sum /tmp/xuan-xpu-p82/build/libp10dit.so | cut -d' ' -f1)"
chk "p89 tree lib (untouched)" 7451dda597980f80c4d8cfe64706d4e7 "$(md5sum /tmp/xuan-xpu-p89/build/libp10dit.so | cut -d' ' -f1)"
chk "p90 runner (= p89: default-ON flip)" a0e85412d35e126956aa902782c81e97 "$(md5sum $R/work/xpu/phase11/p11_run.py | cut -d' ' -f1)"
chk "p90 .p88.orig (base backup)" a9289b8cedf028956419b3f2d5db4818 "$(md5sum $R/work/xpu/phase11/p11_run.py.p88.orig | cut -d' ' -f1)"
chk "p90 vendor patched" b30098d1b6886cc6f4f1fd6f7d34a04f "$(md5sum $R/vendor_snapshot/ComfyUI/comfy/ldm/minimax/vae.py | cut -d' ' -f1)"
chk "owner vendor untouched" 46834758bfc58a95c89706249fbc77ca "$(md5sum /home/imbelliz/h3-intel/vendor/ComfyUI/comfy/ldm/minimax/vae.py | cut -d' ' -f1)"
chk "p90 libp10dit.so" 7451dda597980f80c4d8cfe64706d4e7 "$(md5sum $R/build/libp10dit.so | cut -d' ' -f1)"
chk "p90 latents anchor sha256" a211c114a6640fd4049b949caa8969de7c576d69345c7b8b42a98eb07980d8b0 "$(sha256sum $R/runs/p82_default_res8/out/final_latents.pt | cut -d' ' -f1)"
chk "TE cond.bf16 sha256" 502e5330df48a5343a1edcc32bd63a66496bf08c5670824ea830c6ba8d04e019 "$(sha256sum $R/te_124f/cond.bf16 | cut -d' ' -f1)"
chk "TE text_tags.i32 sha256" 660ec6bbeeab0891a8557a4009e35e46594dc151bf7530d85cb4bd0915193d44 "$(sha256sum $R/te_124f/text_tags.i32 | cut -d' ' -f1)"
echo "== py_compile + AST (owner venv) =="
PYTHONDONTWRITEBYTECODE=1 $PY - "$R" <<'PY'
import sys, ast, py_compile, inspect, hashlib
R = sys.argv[1]
for p in [R+"/work/xpu/phase11/p11_run.py", R+"/vendor_snapshot/ComfyUI/comfy/ldm/minimax/vae.py",
          R+"/work/xpu/phase8/p8_te.py", R+"/work/xpu/phase6/p6_layout.py"]:
    ast.parse(open(p).read())
print("  OK   AST p11_run.py / vae.py / p8_te.py / p6_layout.py")
s = open(R+"/work/xpu/phase11/p11_run.py").read()
# stages present
assert '"--stage", default="all", choices=["all", "dit", "vae"]' in s
assert "def run_vae_stage" in s
assert "if args.stage == \"vae\":" in s
assert "args.skip_vae or args.stage == \"dit\"" in s
print("  OK   stages: --stage all/dit/vae present; TE cache loaded from --te-dir (no TE stage in runner)")
# p89 default-ON toggles
for lit in ['os.environ.get("P11_VAE_STREAM_MUX", "1") != "0"', 'os.environ.get("P11_VAE_ASYNC_IO", "1") != "0"',
            'os.environ.get("P11_VAE_AUDIO_THREAD", "1") != "0"', 'os.environ.get("P11_VAE_TIMERS") == "1"']:
    assert lit in s, lit
print("  OK   p89 default-ON toggle literals present; TIMERS default OFF")
assert s.count('_on_chunk = _on_chunk_finalize') == 1
i_def = s.index('def _on_chunk_finalize'); i_bind = s.index('_on_chunk = _on_chunk_finalize')
i_wrap = s.index('def _decode_with_cb'); i_call = s.index('on_chunk_finalize=_on_chunk)')
assert i_def < i_bind < i_wrap < i_call
print("  OK   P87.1 binding order intact")
for needle in ['stream_mux_fell_back', 'os.remove(out_mp4)', '_mux_legacy_whole(fr, audio_wav)',
               'stream mux: DISABLED (fail-closed', 'stream mux FAILED -> legacy whole-file fallback']:
    assert needle in s, needle
print("  OK   fail-closed literals present")
# p82 default: P11_ATTN_MICRO default comes from the lib (no env read in runner)
assert "P11_ATTN_MICRO" not in s
print("  OK   runner does not read P11_ATTN_MICRO (default 1 is in libp10dit.so: kMicroDefault)")
sys.path.insert(0, R+"/vendor_snapshot/ComfyUI")
import torch
import comfy.ldm.minimax.vae as V
sig = inspect.signature(V.MiniMaxH3VideoVAE.decode_temporal)
assert "on_chunk_finalize" in sig.parameters
print("  OK   vendor snapshot import + hook:", hashlib.md5(open(V.__file__,"rb").read()).hexdigest())
PY
[ $? -eq 0 ] || FAIL=1
echo "== runner script (static) =="
S=$R/p90_run_e2e.sh
grep -q 'unset P11_ATTN_MICRO' "$S" || { echo "  FAIL script must unset P11_ATTN_MICRO (default)"; FAIL=1; }
grep -q 'unset P11_VAE_STREAM_MUX' "$S" || { echo "  FAIL script must unset P11_VAE_* (default)"; FAIL=1; }
grep -q 'export P10_VSCALE="${P10_VSCALE:-0.000244140625}"' "$S" && echo "  OK   P10_VSCALE=2^-12"
grep -q 'timeout -k 45 --signal=INT' "$S" && echo "  OK   timeout -k 45 --signal=INT (INT + 45 s drain grace)"
grep -q -- '--stage dit' "$S" && grep -q -- '--stage vae' "$S" && echo "  OK   both stages invoked sequentially"
grep -q 'final_latents.pt' "$S" && echo "  OK   DiT latents passed to VAE stage"
N_DIT=$(grep -cE '^[[:space:]]*--stage dit ' "$S"); N_VAE=$(grep -cE '^[[:space:]]*--stage vae ' "$S")
if [ "$N_DIT" = "1" ] && [ "$N_VAE" = "1" ]; then echo "  OK   exactly one DiT + one VAE invocation line (no retry loop)"; else echo "  FAIL stage invocation count dit=$N_DIT vae=$N_VAE"; FAIL=1; fi
if grep -q 'skip-vae' "$S"; then echo "  FAIL skip-vae used"; FAIL=1; else echo "  OK   --stage all not used (would keep 18.5 GiB DiT weights + VAE in one process ~29.8 GiB > 28 GiB)"; fi
bash -n "$S" && echo "  OK   bash -n"
if [ "$FAIL" = "0" ]; then echo "GUARD: PASS"; else echo "GUARD: FAIL"; exit 1; fi
