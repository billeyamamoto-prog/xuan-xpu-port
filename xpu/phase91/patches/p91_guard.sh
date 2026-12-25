#!/usr/bin/env bash
# Phase-91 (item 410): CPU-only static guard for the p91 spectral tree (/tmp/xuan-xpu-p91 = p90 copy
# + reconciled M3.1 spectral patch in work/xpu/phase11/p11_run.py). No GPU work: validates base md5s
# (validated trees untouched), py_compile + AST, owner-venv import of the patched vendor snapshot,
# the p89 default-ON toggles, the p82 default (P11_ATTN_MICRO unset -> lib default), the spectral
# default-off + fail-closed literals, runner script invariants, and runs:
#   test_spectral_host_py.py (NIMNIM host mirror, unchanged), p89_static_runner_check.py (p89 checks on
#   the p91 runner), p91_selftest_runner.py (CPU self-test of the spectral paths, mock lib, no XPU).
#   usage: bash p91_guard.sh   (run ON B70)
set -uo pipefail
R=/tmp/xuan-xpu-p91
PY=/home/imbelliz/h3-intel/.venv-xpu/bin/python
FAIL=0
chk() {
  if [ "$2" = "$3" ]; then echo "  OK   $1 = $3"; else echo "  FAIL $1 expected=$2 actual=$3"; FAIL=1; fi
}
echo "== md5 identity (validated trees untouched) =="
chk "p90 tree runner (untouched, validated)" a0e85412d35e126956aa902782c81e97 "$(md5sum /tmp/xuan-xpu-p90/work/xpu/phase11/p11_run.py | cut -d' ' -f1)"
chk "p90 tree lib (untouched)" 7451dda597980f80c4d8cfe64706d4e7 "$(md5sum /tmp/xuan-xpu-p90/build/libp10dit.so | cut -d' ' -f1)"
chk "p89 tree runner (untouched, validated)" a0e85412d35e126956aa902782c81e97 "$(md5sum /tmp/xuan-xpu-p89/work/xpu/phase11/p11_run.py | cut -d' ' -f1)"
chk "p82 tree lib (untouched)" 7451dda597980f80c4d8cfe64706d4e7 "$(md5sum /tmp/xuan-xpu-p82/build/libp10dit.so | cut -d' ' -f1)"
chk "p91 runner (reconciled spectral)" 4f4c518a8a64099c71d900882eecd1a6 "$(md5sum $R/work/xpu/phase11/p11_run.py | cut -d' ' -f1)"
chk "p91 .p90.orig (p90 base backup)" a0e85412d35e126956aa902782c81e97 "$(md5sum $R/work/xpu/phase11/p11_run.py.p90.orig | cut -d' ' -f1)"
chk "p91 vendor patched (p90 snapshot)" b30098d1b6886cc6f4f1fd6f7d34a04f "$(md5sum $R/vendor_snapshot/ComfyUI/comfy/ldm/minimax/vae.py | cut -d' ' -f1)"
chk "owner vendor untouched" 46834758bfc58a95c89706249fbc77ca "$(md5sum /home/imbelliz/h3-intel/vendor/ComfyUI/comfy/ldm/minimax/vae.py | cut -d' ' -f1)"
chk "p91 libp10dit.so (= p82/p90: P11_ATTN_MICRO default 1)" 7451dda597980f80c4d8cfe64706d4e7 "$(md5sum $R/build/libp10dit.so | cut -d' ' -f1)"
chk "p91 latents anchor sha256" a211c114a6640fd4049b949caa8969de7c576d69345c7b8b42a98eb07980d8b0 "$(sha256sum $R/runs/p82_default_res8/out/final_latents.pt | cut -d' ' -f1)"
chk "TE cond.bf16 sha256" 502e5330df48a5343a1edcc32bd63a66496bf08c5670824ea830c6ba8d04e019 "$(sha256sum $R/te_124f/cond.bf16 | cut -d' ' -f1)"
chk "TE text_tags.i32 sha256" 660ec6bbeeab0891a8557a4009e35e46594dc151bf7530d85cb4bd0915193d44 "$(sha256sum $R/te_124f/text_tags.i32 | cut -d' ' -f1)"
chk "reconciled diff file md5" 4922e9b28c7b12f7d55d6c12b662dcaf "$(md5sum $R/p91_spectral_reconciled_p11run.diff | cut -d' ' -f1)"
chk "diff applies to p90 base -> p91 runner (git apply --check on a copy)" ok "$( cd $R && rm -rf /tmp/p91_diffchk && mkdir -p /tmp/p91_diffchk/xpu/phase11 && cp work/xpu/phase11/p11_run.py.p90.orig /tmp/p91_diffchk/xpu/phase11/p11_run.py && (cd /tmp/p91_diffchk && git apply -p1 --check $R/p91_spectral_reconciled_p11run.diff && echo ok) || echo fail )"
chk "diff-applied copy md5 == p91 runner" 4f4c518a8a64099c71d900882eecd1a6 "$(cd /tmp/p91_diffchk && git apply -p1 $R/p91_spectral_reconciled_p11run.diff && md5sum xpu/phase11/p11_run.py | cut -d' ' -f1 2>/dev/null || echo n/a)"
echo "== py_compile + AST (owner venv) =="
PYTHONDONTWRITEBYTECODE=1 $PY - "$R" <<'PY'
import sys, ast, py_compile, inspect, hashlib
R = sys.argv[1]
for p in [R+"/work/xpu/phase11/p11_run.py", R+"/vendor_snapshot/ComfyUI/comfy/ldm/minimax/vae.py",
          R+"/work/xpu/phase8/p8_te.py", R+"/work/xpu/phase6/p6_layout.py"]:
    ast.parse(open(p).read())
print("  OK   AST p11_run.py / vae.py / p8_te.py / p6_layout.py")
py_compile.compile(R+"/work/xpu/phase11/p11_run.py", cfile="/tmp/p91_p11_run.pyc", doraise=True)
print("  OK   py_compile p11_run.py (cfile in /tmp; tree untouched)")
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
# M3.1 spectral (p91 reconcile)
assert 'os.environ.get("P11_SPECTRAL", "off")' in s
assert 'ap.add_argument("--spectral", default=None, choices=[None, "off", "on", "speed"]' in s
assert s.count('def model_step(x_v_c, x_a_c, sigma_v):') == 1
assert s.count('def model_step_spectral(x_v_c, x_a_c, sigma_v, st):') == 1
assert s.count('def model_step_auto(x_v_c, x_a_c, sigma_v, si):') == 1
assert s.count('model_step_auto(x_v, x_a, sigma, i)') == 2
assert s.count('    mv, ma = model_step(x_v, x_a, sigma)') == 0
assert s.count('except Exception as e:   # fail-closed: full-res step instead') == 1
assert s.count('return model_step(x_v_c, x_a_c, sigma_v)') == 2  # fail-closed fallback in model_step_spectral + full-res call in model_step_auto
assert s.count('mode="bilinear"') == 2 and s.count("align_corners=False") == 2
print("  OK   spectral: default off literal, --spectral choices, model_step/spectral/auto, 2 dispatch sites, fail-closed fallback, 2 bilinear upsample sites")
sys.path.insert(0, R+"/vendor_snapshot/ComfyUI")
import torch
import comfy.ldm.minimax.vae as V
sig = inspect.signature(V.MiniMaxH3VideoVAE.decode_temporal)
assert "on_chunk_finalize" in sig.parameters
print("  OK   vendor snapshot import + hook:", hashlib.md5(open(V.__file__,"rb").read()).hexdigest())
PY
[ $? -eq 0 ] || FAIL=1
echo "== runner script (static) =="
S=$R/p91_run_spectral.sh
grep -q 'unset P11_ATTN_MICRO' "$S" || { echo "  FAIL script must unset P11_ATTN_MICRO (default)"; FAIL=1; }
grep -q 'unset P11_VAE_STREAM_MUX' "$S" || { echo "  FAIL script must unset P11_VAE_* (default)"; FAIL=1; }
grep -q 'unset P11_SPECTRAL' "$S" && grep -q 'export P11_SPECTRAL="$SPEC"' "$S" && echo "  OK   P11_SPECTRAL explicit per run (unset stray then export mode)"
grep -q 'export P10_VSCALE="${P10_VSCALE:-0.000244140625}"' "$S" && echo "  OK   P10_VSCALE=2^-12"
grep -q 'timeout -k 45 --signal=INT' "$S" && echo "  OK   timeout -k 45 --signal=INT (INT + 45 s drain grace)"
grep -q -- '--stage dit' "$S" && echo "  OK   --stage dit invoked"
N_DIT=$(grep -cE '^[[:space:]]*timeout -k 45 --signal=INT .*xpu/phase11/p11_run.py' "$S")
if [ "$N_DIT" = "1" ]; then echo "  OK   exactly one DiT invocation line (no retry loop)"; else echo "  FAIL p11_run invocation count=$N_DIT"; FAIL=1; fi
if grep -q -- '--stage all' "$S" || grep -q 'skip-vae' "$S"; then echo "  FAIL --stage all/skip-vae used"; FAIL=1; else echo "  OK   no --stage all (DiT-only stage; peak 24.3 GiB)"; fi
if grep -q "spectral step failed" "$S"; then echo "  OK   gate fails on fail-closed fallback line"; else echo "  FAIL gate must fail on fallback line"; FAIL=1; fi
if grep -q "spectral mode=\$SPEC" "$S"; then echo "  OK   gate requires the spectral mode log line"; else echo "  FAIL gate must require spectral mode line"; FAIL=1; fi
bash -n "$S" && echo "  OK   bash -n"
[ -f "$R/test_spectral_host_py.py" ] || echo "  FAIL test_spectral_host_py.py missing in p91 tree" 
echo "== NIMNIM host mirror (unchanged; 13 checks) =="
$PY "$R/test_spectral_host_py.py" 2>&1 | tail -3
[ "${PIPESTATUS[0]}" = "0" ] || { echo "  FAIL test_spectral_host_py.py"; FAIL=1; }
echo "== p89 static runner check on the p91 runner (p89 checks only) =="
# p89_static_runner_check's two diff-vs-p88 checks are scoped to the p89 tree (the p91 runner adds the
# spectral patch on top of the p89 runner), so they are expected to FAIL here.  Every other p89 check
# (toggle semantics, P87.1 binding order, fail-closed paths, vendor hook, AST/import) must PASS.
$PY "$R/p89_static_runner_check.py" "$R" 2>&1 | grep -v "OK   " | tail -4
P89OUT=$($PY "$R/p89_static_runner_check.py" "$R" 2>&1)
NFAIL=$(echo "$P89OUT" | grep -c "^  FAIL ")
OTHER=$(echo "$P89OUT" | grep "^  FAIL " | grep -vcE "diff vs p88|all changed lines belong to the toggle block")
if [ "$NFAIL" = "2" ] && [ "$OTHER" = "0" ]; then echo "  OK   p89 checks: all PASS except the 2 diff-vs-p88 scope checks (expected on the spectral-patched runner)"; else echo "  FAIL p89 static check: $NFAIL fails, $OTHER unexpected"; FAIL=1; fi
# the p89 toggle block itself is byte-identical to the p90/p89 runner: diff the toggle lines only
if diff <(sed -n '/P89: the Phase 85\/88 VAE-stage toggles are ON BY DEFAULT/,/out_mp4 = os.path.join(args.out_dir, out_name + "\.mp4")/p' "$R/work/xpu/phase11/p11_run.py.p90.orig") <(sed -n '/P89: the Phase 85\/88 VAE-stage toggles are ON BY DEFAULT/,/out_mp4 = os.path.join(args.out_dir, out_name + "\.mp4")/p' "$R/work/xpu/phase11/p11_run.py") >/dev/null; then echo "  OK   p89 toggle block byte-identical to p90 base"; else echo "  FAIL p89 toggle block changed"; FAIL=1; fi
echo "== p91 CPU self-test (mock lib; torch CPU only; no XPU tensor) =="
PYTHONDONTWRITEBYTECODE=1 $PY "$R/p91_selftest_runner.py" "$R" 2>&1 | tail -2
[ "${PIPESTATUS[0]}" = "0" ] || { echo "  FAIL p91_selftest_runner.py"; FAIL=1; }
if [ "$FAIL" = "0" ]; then echo "GUARD: PASS"; else echo "GUARD: FAIL"; exit 1; fi
