#!/usr/bin/env python3
"""Phase-87 (Roadmap M1.4): add the optional on_chunk_finalize hook to the TREE's
vendored comfy/ldm/minimax/vae.py COPY (the vendor snapshot inside /tmp/xuan-xpu-p87,
selected via the runner's vendor-path override). NEVER the owner's read-only vendor.

Literal string replacements, fail-closed: every replacement asserts exactly one
occurrence (--check dry-run). The hook defaults to None -> byte-identical legacy
decode when the runner does not pass it. Unsupported branches (noncausal decoder,
still-frame decoders) raise NotImplementedError if a callback is supplied, so the
runner's fail-closed fallback takes over instead of silently mis-streaming.

Expected base md5 (Phase 86 recorded owner value): 46834758bfc58a95c89706249fbc77ca.
This patcher was generated against PUBLIC ComfyUI master (fetched 2026-12-25); if the
B70 snapshot md5 differs, the --check still validates the exact function-body contexts
that Phase 86 profiled (decode_temporal/write_part) -- if any context trips, STOP and
reconcile against the actual snapshot instead of forcing the edit.

usage: python3 p87_vendor_on_chunk_patcher.py <comfy/ldm/minimax/vae.py> [--check]
"""
import hashlib
import os
import sys

EXPECTED_MD5 = "46834758bfc58a95c89706249fbc77ca"  # informational; drift -> see docstring

EDITS = []  # (old, new, tag, first_only)


def rep(old, new, tag):
    EDITS.append((old, new, tag, False))


def rep_first(old, new, tag):
    # replaces the FIRST occurrence only (the signature also occurs in the
    # H3ImageVAE subclass on current master; MiniMaxH3VideoVAE.decode comes first)
    EDITS.append((old, new, tag, True))


# ---- 1. decode_temporal signature ----
rep(
    "    def decode_temporal(self, z, output_buffer=None):",
    "    def decode_temporal(self, z, output_buffer=None, on_chunk_finalize=None):",
    "1-sig-temporal",
)

# ---- 2. write_part hook (after the chunk's XPU->CPU copy is enqueued) ----
rep(
    "            if copy_frames > 0:\n"
    "                dec[:, :, write_pos:write_pos + copy_frames, :, :].copy_(\n"
    "                    part[:, :, :copy_frames, :, :]\n"
    "                )\n"
    "                write_pos += copy_frames\n",
    "            if copy_frames > 0:\n"
    "                dec[:, :, write_pos:write_pos + copy_frames, :, :].copy_(\n"
    "                    part[:, :, :copy_frames, :, :]\n"
    "                )\n"
    "                write_pos += copy_frames\n"
    "            if on_chunk_finalize is not None:\n"
    "                # P87 (draft): optional per-chunk hook, called after this part's XPU->CPU copy is\n"
    "                # ENQUEUED (not completed); receives (output_buffer, frames_finalized_so_far).\n"
    "                # Default None -> byte-identical legacy behavior.\n"
    "                on_chunk_finalize(dec, write_pos)\n",
    "2-writepart-hook",
)

# ---- 3. decode signature (MiniMaxH3VideoVAE.decode -- first occurrence in the file) ----
rep_first(
    "    def decode(self, z, output_buffer=None):",
    "    def decode(self, z, output_buffer=None, on_chunk_finalize=None):",
    "3-sig-decode",
)

# ---- 4. noncausal branch: fail-closed when a callback is supplied ----
rep(
    "            return self.decode_noncausal(z, output_buffer)",
    "            if on_chunk_finalize is not None:\n"
    "                raise NotImplementedError(\"on_chunk_finalize is only supported on the stock temporal decoder\")\n"
    "            return self.decode_noncausal(z, output_buffer)",
    "4-noncausal-guard",
)

# ---- 5. still-frame branch: fail-closed when a callback is supplied ----
rep(
    "        if z.shape[2] == 1:\n"
    "            if self.still_frame is not None:",
    "        if z.shape[2] == 1:\n"
    "            if on_chunk_finalize is not None:\n"
    "                raise NotImplementedError(\"on_chunk_finalize is only supported on the stock temporal decoder\")\n"
    "            if self.still_frame is not None:",
    "5-still-guard",
)

# ---- 6. forward to decode_temporal ----
rep(
    "        return self.decode_temporal(z, output_buffer)",
    "        return self.decode_temporal(z, output_buffer, on_chunk_finalize)",
    "6-forward",
)


def main():
    argv = [a for a in sys.argv[1:] if a != "--check"]
    check = "--check" in sys.argv
    if len(argv) != 1:
        print(__doc__)
        sys.exit(2)
    path = argv[0]
    with open(path, "rb") as f:
        data = f.read()
    md5 = hashlib.md5(data).hexdigest()
    if md5 != EXPECTED_MD5:
        print(f"WARN: base md5 {md5} != the recorded owner value {EXPECTED_MD5}\n"
              "      (the snapshot may differ from the master this patcher was generated against;\n"
              "       continuing -- the per-edit context assertions below are the real gate).", file=sys.stderr)
    src = data.decode("utf-8")
    for old, new, tag, first_only in EDITS:
        n = src.count(old)
        if n < 1 or (n != 1 and not first_only):
            print(f"FAIL [{tag}]: {n} occurrence(s) of the expected context "
                  f"(expected exactly {'>=1, first replaced' if first_only else '1'})\n"
                  "      -> STOP: reconcile this edit against the actual vendor snapshot by hand.", file=sys.stderr)
            sys.exit(2)
        print(f"  [{tag}]: context OK ({n} occurrence(s), first replaced)" if first_only else f"  [{tag}]: context OK")
    if check:
        print("CHECK OK (all contexts present; nothing written)")
        return
    for old, new, tag, first_only in EDITS:
        if first_only:
            i = src.find(old)
            src = src[:i] + new + src[i + len(old):]
        else:
            src = src.replace(old, new, 1)
    with open(path, "w") as f:
        f.write(src)
    print(f"PATCHED {path} (md5 {hashlib.md5(src.encode()).hexdigest()}); run: "
          f"python -m py_compile {path} && python -c \"import ast; ast.parse(open('{path}').read())\"")


if __name__ == "__main__":
    main()
