#!/usr/bin/env python3
# report.py — render results.json into a human-readable REPORT.md (and print summary).
# Used by harness_core.py automatically; can also be run standalone on an existing
# results/results.json.
#
# Pure host Python 3 (stdlib only).
#
# Usage:
#   python3 report.py [results_dir]   # default: ./results
#
# Original code, Apache-2.0. Public information only.
import json
import sys
from pathlib import Path


def main():
    results_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("results")
    results_json = results_dir / "results.json"
    if not results_json.exists():
        print(f"ERROR: {results_json} not found; run harness_core.py first", file=sys.stderr)
        return 1
    report = json.loads(results_json.read_text())
    s = report["summary"]

    lines = []
    lines.append("# xuan-XPU Unified Build / Validation Harness Report")
    lines.append(f"Generated: {report.get('generated_at','')}")
    lines.append(f"Root: {report.get('root','')}")
    lines.append(f"Total time: {report.get('total_time_s',0)} s")
    lines.append("")
    lines.append("## Summary")
    lines.append(f"- Total modules: {s['total']}")
    lines.append(f"- PASS: {s['PASS']} | FAIL: {s['FAIL']} | SKIP: {s['SKIP']} | ERROR: {s['ERROR']}")
    lines.append("")
    lines.append("## Capabilities")
    for k, v in report.get("caps", {}).items():
        lines.append(f"- {k}: {v}")
    lines.append("")
    lines.append("## Per-module results")
    lines.append("| module | item | build | test | status | detail | build_s | test_s | log |")
    lines.append("|---|---|---|---|---|---|---|---|---|")
    for r in report.get("modules", []):
        lines.append(
            f"| {r['module']} | {r.get('item','-')} | {r.get('build','-')} | "
            f"{r.get('test','-')} | {r['status']} | {r.get('detail','')} | "
            f"{r.get('build_time_s','-')} | {r.get('test_time_s','-')} | "
            f"{r.get('log','')} |"
        )
    lines.append("")
    lines.append("## Failed / errored modules")
    any_fail = False
    for r in report.get("modules", []):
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

    out = results_dir / "REPORT.md"
    out.write_text("\n".join(lines) + "\n")
    print(f"PASS={s['PASS']} FAIL={s['FAIL']} SKIP={s['SKIP']} ERROR={s['ERROR']} total={s['total']}")
    print(f"Report written to {out}")
    return 0 if s["FAIL"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
