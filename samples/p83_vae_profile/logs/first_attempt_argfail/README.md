# first attempt (no GPU work)

Run 1's first invocation of `p83_run_vae.sh` was rejected by `p11_run.py` argparse
(rc=2, wall 0.90 s): `--te-dir` is `required=True` in p11_run.py even for
`--stage vae`. No GPU handle, no torch import, no GPU work (gate.log before/after:
resets 0, GPU idle). The run dir was deleted and the runner fixed with
`--te-dir "$R/te_124f"`; the next invocation is Run 1 (`../runs/p83_vae_default_124f`).
NOT a GPU retry.
