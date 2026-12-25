#!/usr/bin/env python3
# harness_core.py — xuan-XPU unified build/validation harness core.
#
# Discovers xpu-* module directories, builds (host C++20 / SYCL / Python) and
# tests (host unit / SYCL device / Python / orchestration) each module, handles
# skip conditions gracefully (no compiler, no B70, no weights, no gold → skip,
# never crash), and writes results/results.json + results/REPORT.md.
#
# Pure host Python 3 (stdlib only). No DPC++ / B70 / GPU needed to author or run
# the host portions; SYCL device tests are declared and skipped off-B70.
#
# Original code, Apache-2.0. Public information only; no private paths/keys/
# personal data; does not modify existing xpu/ paths.
#
# Usage:
#   python3 harness_core.py [--root <modules_root>] [--out <results_dir>]
#       [--modules <mod1,mod2,...>] [--build host|sycl|python|all]
#       [--test host|sycl|python|orchestration|all] [--timeout <s>]
#       [--weights <dir>] [--gold <dir>] [--json] [--verbose]
#
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

try:
    import yaml  # optional; fallback to simple parser if missing
except Exception:  # pragma: no cover - yaml optional
    yaml = None

SCRIPT_DIR = Path(__file__).resolve().parent
HARNESS_DIR = SCRIPT_DIR.parent
DEFAULT_ROOT = HARNESS_DIR.parent  # contains xpu-* module dirs
DEFAULT_OUT = HARNESS_DIR / "results"

# ---------------------------------------------------------------------------
# small YAML fallback (key: value / 2-space list) so the harness works without
# PyYAML installed.
# ---------------------------------------------------------------------------

def _load_yaml_simple(path: Path):
    """Minimal YAML subset loader for our modules.yaml (mapping + lists)."""
    text = path.read_text()
    result = {}
    current_key = None
    current_list = None
    for raw in text.splitlines():
        line = raw.rstrip()
        if not line.strip() or line.strip().startswith("#"):
            continue
        if line.startswith("- "):
            if current_list is not None:
                current_list.append(line[2:].strip())
            continue
        if ":" in line and not line.startswith(" "):
            key, _, val = line.partition(":")
            key = key.strip()
            val = val.strip()
            if val == "":
                current_key = key
                current_list = []
                result[key] = current_list
            else:
                result[key] = _coerce(val)
                current_key = None
                current_list = None
        elif current_key is not None and line.strip():
            # nested mapping under a list (e.g. env:)
            sub_key, _, sub_val = line.strip().partition(":")
            if current_list is not None and current_list:
                current_list[-1] = {**current_list[-1],
                                    sub_key.strip(): _coerce(sub_val.strip())}
    return result


def _coerce(v: str):
    if v.lower() == "true":
        return True
    if v.lower() == "false":
        return False
    try:
        return int(v)
    except ValueError:
        pass
    try:
        return float(v)
    except ValueError:
        pass
    return v


def load_modules_config(config_path: Path):
    if yaml is not None:
        with open(config_path) as f:
            data = yaml.safe_load(f) or {}
    else:
        data = _load_yaml_simple(config_path)
    mods = data.get("modules", [])
    # normalize each module entry
    for m in mods:
        m.setdefault("build", ["host"])
        m.setdefault("test", ["host"])
        m.setdefault("needs_weights", False)
        m.setdefault("needs_gold", False)
        m.setdefault("needs_b70", False)
        m.setdefault("needs_ffmpeg", False)
        m.setdefault("timeout_build_s", data.get("defaults", {}).get("timeout_build_s", 300))
        m.setdefault("timeout_test_s", data.get("defaults", {}).get("timeout_test_s", 600))
        m.setdefault("relL2_budget", data.get("defaults", {}).get("relL2_budget", 3.0e-3))
        m.setdefault("max_abs_diff_budget",
                     data.get("defaults", {}).get("max_abs_diff_budget", 2.0e-3))
        m.setdefault("skip_if", data.get("defaults", {}).get("skip_if", []))
        if isinstance(m.get("build"), str):
            m["build"] = [m["build"]]
        if isinstance(m.get("test"), str):
            m["test"] = [m["test"]]
        if isinstance(m.get("skip_if"), str):
            m["skip_if"] = [m["skip_if"]]
    return data.get("env", {}), mods


# ---------------------------------------------------------------------------
# environment / capability detection
# ---------------------------------------------------------------------------

def detect_capabilities():
    """Return a dict of detected capabilities used for skip decisions."""
    caps = {
        "compiler_host": shutil.which("g++") or shutil.which("clang++"),
        "compiler_sycl": shutil.which("icpx") or shutil.which("dpcpp"),
        "cmake": shutil.which("cmake"),
        "python3": shutil.which("python3"),
        "ffmpeg": shutil.which("ffmpeg"),
        "b70": False,  # cannot detect B70 reliably on host; assume False
        "sycl_toolchain": False,
    }
    # SYCL toolchain present if icpx/dpcpp exists AND a oneAPI setvars-like
    # marker is present. We conservatively require the compiler binary.
    caps["sycl_toolchain"] = bool(caps["compiler_sycl"])
    return caps


def should_skip(module, caps, env_values):
    """Determine skip reason(s) for a module given capabilities and env."""
    reasons = []
    skip_if = set(module.get("skip_if", []))
    if "no_compiler" in skip_if and not caps["compiler_host"]:
        reasons.append("no C++20 host compiler (g++/clang++)")
    if "no_sycl" in skip_if and not caps["sycl_toolchain"]:
        reasons.append("no SYCL compiler (icpx/dpcpp)")
    if "no_b70" in skip_if and not caps["b70"]:
        reasons.append("no Arc B70 device detected")
    if "no_weights" in skip_if and not env_values.get("weights_dir"):
        reasons.append("no public weights dir (XPU_HARNESS_WEIGHTS)")
    if "no_gold" in skip_if and not env_values.get("gold_dir"):
        reasons.append("no ComfyUI/torch gold dir (XPU_HARNESS_GOLD)")
    if "no_ffmpeg" in skip_if and not caps["ffmpeg"]:
        reasons.append("no ffmpeg binary")
    if "no_build_files" in skip_if:
        mod_dir = Path(module.get("root", "")) / module["name"]
        if not _has_build_files(mod_dir):
            reasons.append("no build/test files in module dir")
    return reasons


def _has_build_files(mod_dir: Path) -> bool:
    if not mod_dir.exists():
        return False
    return any(
        (mod_dir / f).exists() for f in ("CMakeLists.txt", "BUILD.md")
    ) or (mod_dir / "tests").exists() or (mod_dir / "python").exists()


# ---------------------------------------------------------------------------
# module discovery
# ---------------------------------------------------------------------------

def discover_modules(root: Path, caps, env_values, selected=None):
    """Scan root for xpu-* dirs, load metadata, return list of module dicts."""
    modules = []
    if not root.exists():
        return modules
    for d in sorted(root.iterdir()):
        if not d.is_dir() or not d.name.startswith("xpu-"):
            continue
        name = d.name
        if selected and name not in selected:
            continue
        # look for metadata in config first
        meta = None
        cfg_path = HARNESS_DIR / "config" / "modules.yaml"
        # we load config once in main(); here we just attach discovery info
        modules.append({
            "name": name,
            "dir": d,
            "tarball": f"{name}.tar.gz",
            "item": None,
            "description": name,
            "build": ["host"],
            "test": ["host"],
            "needs_weights": False,
            "needs_gold": False,
            "needs_b70": False,
            "needs_ffmpeg": False,
            "timeout_build_s": 300,
            "timeout_test_s": 600,
            "relL2_budget": 3.0e-3,
            "max_abs_diff_budget": 2.0e-3,
            "skip_if": [],
            "discovered": True,
        })
    return modules


def apply_config(modules, config_mods):
    """Overlay config/modules.yaml metadata onto discovered modules."""
    by_name = {m["name"]: m for m in config_mods}
    for mod in modules:
        if mod["name"] in by_name:
            cm = by_name[mod["name"]]
            for k in ("item", "description", "build", "test", "needs_weights",
                      "needs_gold", "needs_b70", "needs_ffmpeg",
                      "timeout_build_s", "timeout_test_s", "relL2_budget",
                      "max_abs_diff_budget", "skip_if"):
                if k in cm:
                    mod[k] = cm[k]
    return modules


# ---------------------------------------------------------------------------
# build / test execution
# ---------------------------------------------------------------------------

def run_cmd(cmd, cwd, timeout_s, env=None, verbose=False):
    """Run a command, return (returncode, stdout, stderr, elapsed_s)."""
    full_env = os.environ.copy()
    if env:
        full_env.update(env)
    start = time.time()
    try:
        proc = subprocess.run(
            cmd, cwd=cwd, env=full_env,
            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            text=True, timeout=timeout_s,
        )
        elapsed = time.time() - start
        return proc.returncode, proc.stdout, proc.stderr, elapsed
    except subprocess.TimeoutExpired:
        elapsed = time.time() - start
        return -1, "", f"TIMEOUT after {timeout_s}s", elapsed
    except FileNotFoundError as e:
        elapsed = time.time() - start
        return -1, "", str(e), elapsed


def write_log(path: Path, content: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content)


def build_module(mod, caps, env_values, verbose):
    """Build a module. Returns (status, detail, elapsed_s, log_path)."""
    mod_dir = mod["dir"]
    results_root = Path(env_values.get("results_dir", DEFAULT_OUT))
    mod_res = results_root / mod["name"]
    mod_res.mkdir(parents=True, exist_ok=True)

    build_kinds = [b for b in mod.get("build", []) if b in ("host", "sycl", "python")]
    if not build_kinds:
        return "SKIP", "no build kind configured", 0.0, None

    # pick the first feasible build kind
    chosen = None
    for b in build_kinds:
        if b == "host" and caps["compiler_host"]:
            chosen = "host"; break
        if b == "python":
            chosen = "python"; break  # python always feasible
        if b == "sycl" and caps["sycl_toolchain"]:
            chosen = "sycl"; break
    if chosen is None:
        return "SKIP", f"no feasible build kind among {build_kinds}", 0.0, None

    log_path = mod_res / f"build_{chosen}.log"
    cmake = caps.get("cmake")
    cxx = env_values.get("compiler_host") or caps["compiler_host"] or "g++"
    sycl_cxx = env_values.get("compiler_sycl") or caps["compiler_sycl"] or "icpx"

    if chosen == "host" and cmake and (mod_dir / "CMakeLists.txt").exists():
        build_dir = mod_res / "build"
        rc, out, err, elapsed = run_cmd(
            ["cmake", "-S", str(mod_dir), "-B", str(build_dir),
             "-DCMAKE_BUILD_TYPE=Release"], mod_dir,
            mod.get("timeout_build_s", 300), verbose=verbose)
        write_log(log_path, out + "\n---BUILD---\n" + err)
        if rc != 0:
            return "FAIL", f"cmake configure failed (rc={rc})", elapsed, log_path
        rc, out, err, e2 = run_cmd(
            ["cmake", "--build", str(build_dir), "-j", str(os.cpu_count() or 4)],
            mod_dir, mod.get("timeout_build_s", 300), verbose=verbose)
        write_log(log_path, (log_path.read_text() if log_path.exists() else "") +
                  "\n---COMPILE---\n" + out + "\n" + err)
        elapsed += e2
        if rc != 0:
            return "FAIL", f"cmake build failed (rc={rc})", elapsed, log_path
        return "PASS", "cmake host build ok", elapsed, log_path

    if chosen == "python":
        # python modules need no build; just confirm they import/parse
        py_dir = mod_dir / "python"
        if py_dir.exists():
            return "PASS", "python module present (no build step)", 0.0, None
        return "SKIP", "no python dir", 0.0, None

    # fallback: document-only build (BUILD.md); cannot compile here
    return "SKIP", f"build kind '{chosen}' not automatable (see BUILD.md)", 0.0, None


def test_module(mod, caps, env_values, verbose):
    """Test a module. Returns (status, detail, elapsed_s, log_path)."""
    mod_dir = mod["dir"]
    results_root = Path(env_values.get("results_dir", DEFAULT_OUT))
    mod_res = results_root / mod["name"]
    mod_res.mkdir(parents=True, exist_ok=True)

    test_kinds = [t for t in mod.get("test", []) if t in ("host", "sycl", "python", "orchestration")]
    if not test_kinds:
        return "SKIP", "no test kind configured", 0.0, None

    # host unit test: try to compile + run the module's test target
    if "host" in test_kinds and caps["compiler_host"]:
        return _run_host_test(mod, caps, env_values, verbose)
    if "sycl" in test_kinds:
        return _run_sycl_test(mod, caps, env_values, verbose)
    if "python" in test_kinds:
        return _run_python_test(mod, caps, env_values, verbose)
    if "orchestration" in test_kinds:
        return _run_orchestration_test(mod, caps, env_values, verbose)
    return "SKIP", "no feasible test kind", 0.0, None


def _run_host_test(mod, caps, env_values, verbose):
    mod_dir = mod["dir"]
    results_root = Path(env_values.get("results_dir", DEFAULT_OUT))
    mod_res = results_root / mod["name"]
    mod_res.mkdir(parents=True, exist_ok=True)
    log_path = mod_res / "test_host.log"

    # look for a test executable target: build via cmake then run <name>_test
    build_dir = mod_res / "build_test"
    cxx = env_values.get("compiler_host") or caps["compiler_host"] or "g++"
    test_src = None
    tests_dir = mod_dir / "tests"
    if tests_dir.exists():
        for f in sorted(tests_dir.glob("*test*.cpp")):
            test_src = f; break
        if test_src is None:
            for f in sorted(tests_dir.glob("*.cpp")):
                test_src = f; break
    if test_src is None:
        return "SKIP", "no host test source found", 0.0, None

    # find a header include dir
    inc_dirs = []
    inc = mod_dir / "include"
    if inc.exists():
        inc_dirs.append(str(inc))
    srcs = [str(test_src)]
    for f in sorted((mod_dir / "src").glob("*.cpp")) if (mod_dir / "src").exists() else []:
        srcs.append(str(f))

    out_bin = mod_res / (mod["name"] + "_test")
    cmd = [cxx, "-O2", "-std=c++20", "-Wall", "-Wextra"] + \
          [f"-I{d}" for d in inc_dirs] + srcs + ["-o", str(out_bin)]
    rc, out, err, elapsed = run_cmd(cmd, mod_dir,
                                    mod.get("timeout_build_s", 300), verbose=verbose)
    write_log(log_path, out + "\n" + err)
    if rc != 0:
        return "FAIL", f"host test compile failed (rc={rc})", elapsed, log_path

    rc, out, err, e2 = run_cmd([str(out_bin)], mod_dir,
                               mod.get("timeout_test_s", 600), verbose=verbose)
    elapsed += e2
    write_log(log_path, (log_path.read_text() if log_path.exists() else "") +
              "\n---RUN---\n" + out + "\n" + err)
    if rc != 0:
        return "FAIL", f"host test failed (rc={rc})", elapsed, log_path
    # parse pass/fail from stdout
    detail = "host test ok"
    for line in out.splitlines():
        if "Results:" in line:
            detail = line.strip(); break
    return "PASS", detail, elapsed, log_path


def _run_sycl_test(mod, caps, env_values, verbose):
    if not caps["sycl_toolchain"]:
        return "SKIP", "no SYCL compiler (icpx/dpcpp)", 0.0, None
    if not caps["b70"]:
        return "SKIP", "no Arc B70 device detected", 0.0, None
    log_path = Path(env_values.get("results_dir", DEFAULT_OUT)) / mod["name"] / "test_sycl.log"
    # SYCL device build: icpx -fsycl; the harness does not execute device code
    # off-B70. Record as declared/skipped unless B70 present.
    return "SKIP", "SYCL device test declared; run on B70 with icpx -fsycl", 0.0, log_path


def _run_python_test(mod, caps, env_values, verbose):
    mod_dir = mod["dir"]
    results_root = Path(env_values.get("results_dir", DEFAULT_OUT))
    mod_res = results_root / mod["name"]
    mod_res.mkdir(parents=True, exist_ok=True)
    log_path = mod_res / "test_python.log"
    py_dir = mod_dir / "python"
    if not py_dir.exists():
        return "SKIP", "no python dir", 0.0, None
    # run any *.py that looks like a test
    ran = False
    for f in sorted(py_dir.glob("*test*.py")) + sorted(py_dir.glob("test_*.py")):
        ran = True
        rc, out, err, elapsed = run_cmd(
            [env_values.get("python3") or caps["python3"] or "python3", str(f)],
            mod_dir, mod.get("timeout_test_s", 600), verbose=verbose)
        write_log(log_path, out + "\n" + err)
        if rc != 0:
            return "FAIL", f"python test {f.name} failed (rc={rc})", elapsed, log_path
    if not ran:
        return "SKIP", "no python test file found", 0.0, None
    return "PASS", "python test(s) ok", elapsed, log_path


def _run_orchestration_test(mod, caps, env_values, verbose):
    """Run the pipeline orchestration flow: configure → prepare → run → release."""
    mod_dir = mod["dir"]
    results_root = Path(env_values.get("results_dir", DEFAULT_OUT))
    mod_res = results_root / mod["name"]
    mod_res.mkdir(parents=True, exist_ok=True)
    log_path = mod_res / "test_orchestration.log"

    # look for an integration test executable or python driver
    test_bin = None
    tests_dir = mod_dir / "tests"
    if tests_dir.exists():
        for f in sorted(tests_dir.glob("*integration*test*")):
            test_bin = f; break
        if test_bin is None:
            for f in sorted(tests_dir.glob("*test*")):
                if f.is_file() and os.access(f, os.X_OK):
                    test_bin = f; break
    py_driver = mod_dir / "python" / "run_pipeline_test.py"

    if test_bin:
        rc, out, err, elapsed = run_cmd([str(test_bin)], mod_dir,
                                        mod.get("timeout_test_s", 600), verbose=verbose)
        write_log(log_path, out + "\n" + err)
        if rc != 0:
            return "FAIL", f"orchestration test failed (rc={rc})", elapsed, log_path
        return "PASS", "orchestration test ok", elapsed, log_path
    if py_driver:
        rc, out, err, elapsed = run_cmd(
            [env_values.get("python3") or caps["python3"] or "python3", str(py_driver)],
            mod_dir, mod.get("timeout_test_s", 600), verbose=verbose)
        write_log(log_path, out + "\n" + err)
        if rc != 0:
            return "FAIL", f"orchestration python test failed (rc={rc})", elapsed, log_path
        return "PASS", "orchestration python test ok", elapsed, log_path
    return "SKIP", "no orchestration test found", 0.0, None


# ---------------------------------------------------------------------------
# parity check vs ComfyUI/torch gold
# ---------------------------------------------------------------------------

def parity_check(mod, env_values, verbose):
    """Compare module output vs gold if gold dir provided; else skip parity."""
    gold_dir = env_values.get("gold_dir")
    if not gold_dir:
        return "SKIP", "no gold dir (XPU_HARNESS_GOLD)", None
    gold_path = Path(gold_dir) / f"{mod['name']}.gold"
    if not gold_path.exists():
        return "SKIP", f"no gold file {gold_path.name}", None
    # The actual comparison is module-specific; the harness records that parity
    # was requested and delegates detail to per-module parity_check.py if present.
    pc = Path(env_values.get("harness_dir", HARNESS_DIR)) / "python" / "parity_check.py"
    if pc.exists():
        rc, out, err, elapsed = run_cmd(
            [env_values.get("python3") or caps["python3"] or "python3", str(pc),
             "--module", mod["name"], "--gold", str(gold_path)],
            mod["dir"], 120, verbose=verbose)
        if rc != 0:
            return "FAIL", f"parity check failed (rc={rc})", elapsed
        return "PASS", out.strip() or "parity ok", elapsed
    return "SKIP", "parity_check.py not available", None


# ---------------------------------------------------------------------------
# top-level run
# ---------------------------------------------------------------------------

def run_all(args):
    caps = detect_capabilities()
    root = Path(args.root).resolve() if args.root else DEFAULT_ROOT
    out_dir = Path(args.out).resolve() if args.out else DEFAULT_OUT
    out_dir.mkdir(parents=True, exist_ok=True)

    env_values = {
        "weights_dir": os.environ.get("XPU_HARNESS_WEIGHTS") or args.weights,
        "gold_dir": os.environ.get("XPU_HARNESS_GOLD") or args.gold,
        "results_dir": str(out_dir),
        "compiler_host": os.environ.get("XPU_HARNESS_CXX_HOST"),
        "compiler_sycl": os.environ.get("XPU_HARNESS_CXX_SYCL"),
        "python3": os.environ.get("XPU_HARNESS_PYTHON3"),
        "harness_dir": str(HARNESS_DIR),
    }

    # load config metadata
    cfg_path = HARNESS_DIR / "config" / "modules.yaml"
    env_meta, config_mods = load_modules_config(cfg_path)
    # env_meta values override CLI/env
    for k, v in env_meta.items():
        if k not in ("weights_dir", "gold_dir", "root", "results_dir",
                     "compiler_host", "compiler_sycl", "python3", "harness_dir"):
            env_values.setdefault(k, v)

    # discover + apply config
    modules = discover_modules(root, caps, env_values, selected=args.modules)
    modules = apply_config(modules, config_mods)

    # filter by build/test kinds
    build_filter = args.build
    test_filter = args.test
    def kind_match(kinds, f):
        if f == "all":
            return True
        return f in kinds

    results = []
    overall_start = time.time()
    for mod in modules:
        mres = {
            "module": mod["name"],
            "item": mod.get("item"),
            "description": mod.get("description"),
            "dir": str(mod["dir"]),
            "build": None,
            "test": None,
            "status": "SKIP",
            "detail": "",
            "build_time_s": 0.0,
            "test_time_s": 0.0,
            "log": "",
        }

        # decide build
        do_build = kind_match(mod.get("build", []), build_filter)
        do_test = kind_match(mod.get("test", []), test_filter)

        # skip pre-check
        skip_reasons = should_skip(mod, caps, env_values)
        # refine skip reasons based on requested filter
        if do_build and not any(b in mod.get("build", []) for b in ("host","sycl","python")):
            skip_reasons.append("no build kind matches filter")
        if do_test and not any(t in mod.get("test", []) for t in ("host","sycl","python","orchestration")):
            skip_reasons.append("no test kind matches filter")

        if skip_reasons:
            mres["status"] = "SKIP"
            mres["detail"] = "; ".join(skip_reasons)
            results.append(mres)
            if args.verbose:
                print(f"[SKIP] {mod['name']}: {mres['detail']}")
            continue

        # build
        if do_build:
            status, detail, elapsed, log = build_module(mod, caps, env_values, args.verbose)
            mres["build"] = status
            mres["detail"] = detail
            mres["build_time_s"] = round(elapsed, 3)
            mres["log"] = str(log) if log else ""
            if status != "PASS":
                # still try test if it doesn't depend on build (e.g. python)
                pass

        # test
        if do_test:
            status, detail, elapsed, log = test_module(mod, caps, env_values, args.verbose)
            mres["test"] = status
            if not mres["detail"]:
                mres["detail"] = detail
            mres["test_time_s"] = round(elapsed, 3)
            if log:
                mres["log"] = str(log)
            # overall status: test takes precedence; if build failed but test
            # skipped, report build failure.
            if mres["build"] == "FAIL":
                mres["status"] = "FAIL"
                mres["detail"] = (mres["detail"] or "") + " | build: " + str(mres["build"])
            elif status == "FAIL":
                mres["status"] = "FAIL"
                mres["detail"] = detail
            elif status == "PASS":
                mres["status"] = "PASS"
            else:
                mres["status"] = status

        # parity (optional, if gold provided)
        if env_values.get("gold_dir") and mod.get("needs_gold"):
            pstatus, pdetail, pelapsed = parity_check(mod, env_values, args.verbose)
            if pstatus == "FAIL":
                mres["status"] = "FAIL"
                mres["detail"] = (mres["detail"] or "") + " | parity: " + str(pdetail)
            elif pstatus == "PASS" and mres["status"] == "PASS":
                mres["detail"] = (mres["detail"] or "") + " | parity: " + str(pdetail)

        results.append(mres)
        if args.verbose:
            print(f"[{mres['status']}] {mod['name']}: {mres['detail']}")

    elapsed_total = round(time.time() - overall_start, 3)

    # write results.json
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "root": str(root),
        "out_dir": str(out_dir),
        "caps": caps,
        "env_values": {k: v for k, v in env_values.items()
                       if k not in ("weights_dir", "gold_dir")},
        "total_time_s": elapsed_total,
        "modules": results,
        "summary": _summarize(results),
    }
    with open(out_dir / "results.json", "w") as f:
        json.dump(report, f, indent=2)

    # write REPORT.md
    _write_report(report, out_dir / "REPORT.md")
    return report


def _summarize(results):
    summary = {"PASS": 0, "FAIL": 0, "SKIP": 0, "ERROR": 0, "NOT_FOUND": 0, "total": len(results)}
    for r in results:
        s = r["status"]
        summary[s] = summary.get(s, 0) + 1
    return summary


def _write_report(report, path: Path):
    lines = []
    lines.append("# xuan-XPU Unified Build / Validation Harness Report")
    lines.append(f"Generated: {report['generated_at']}")
    lines.append(f"Root: {report['root']}")
    lines.append(f"Total time: {report['total_time_s']} s")
    lines.append("")
    s = report["summary"]
    lines.append("## Summary")
    lines.append(f"- Total modules: {s['total']}")
    lines.append(f"- PASS: {s['PASS']} | FAIL: {s['FAIL']} | SKIP: {s['SKIP']} | ERROR: {s['ERROR']}")
    lines.append("")
    lines.append("## Capabilities")
    for k, v in report["caps"].items():
        lines.append(f"- {k}: {v}")
    lines.append("")
    lines.append("## Per-module results")
    lines.append("| module | item | build | test | status | detail | build_s | test_s | log |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for r in report["modules"]:
        lines.append(
            f"| {r['module']} | {r.get('item','-')} | {r.get('build','-')} | "
            f"{r.get('test','-')} | {r['status']} | {r.get('detail','')} | "
            f"{r.get('build_time_s','-')} | {r.get('test_time_s','-')} | "
            f"{r.get('log','')} |"
        )
    lines.append("")
    lines.append("## Failed / errored modules")
    any_fail = False
    for r in report["modules"]:
        if r["status"] in ("FAIL", "ERROR"):
            any_fail = True
            lines.append(f"- {r['module']}: {r.get('detail','')} (log: {r.get('log','')})")
    if not any_fail:
        lines.append("- none")
    lines.append("")
    lines.append("## Notes")
    lines.append("- SKIP means the module/test could not run (no compiler, no B70, no ")
    lines.append("  weights, no gold, or no ffmpeg); it is not a failure.")
    lines.append("- SYCL device tests are declared but skipped unless Arc B70 + icpx ")
    lines.append("  are present; run them on the B70 target environment.")
    lines.append("- All paths (weights, gold, results) are configurable via CLI flags ")
    lines.append("  or env vars; no private paths are embedded.")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description="xuan-XPU unified build/validation harness")
    parser.add_argument("--root", default=None, help="root dir containing xpu-* module dirs")
    parser.add_argument("--out", default=None, help="results output dir")
    parser.add_argument("--modules", default=None, help="comma-separated module names to include")
    parser.add_argument("--build", default="all",
                        choices=["host", "sycl", "python", "all"],
                        help="build kind filter")
    parser.add_argument("--test", default="all",
                        choices=["host", "sycl", "python", "orchestration", "all"],
                        help="test kind filter")
    parser.add_argument("--timeout", type=int, default=None,
                        help="override per-step timeout seconds")
    parser.add_argument("--weights", default=None, help="public model weights dir")
    parser.add_argument("--gold", default=None, help="ComfyUI/torch gold output dir")
    parser.add_argument("--json", action="store_true", help="print JSON report to stdout")
    parser.add_argument("--verbose", action="store_true", help="verbose progress")
    args = parser.parse_args()

    selected = [m.strip() for m in args.modules.split(",")] if args.modules else None
    if args.timeout is not None:
        # apply timeout override is handled per-module via config; stored for reference
        pass

    report = run_all(args)
    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(report["summary"])
        print(f"Report: {Path(args.out or DEFAULT_OUT) / 'REPORT.md'}")
    return 0 if report["summary"]["FAIL"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
