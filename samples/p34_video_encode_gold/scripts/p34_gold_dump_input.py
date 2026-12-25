# p34_gold_dump_input.py — write gold["x"][0] (the exact clip p14_gold.py encoded) as raw
# float32 [3,T,H,W] for p34_gold_driver.  usage: <gold.npz> <out.f32>
import sys, numpy as np
g = np.load(sys.argv[1]); x = np.ascontiguousarray(g["x"][0].astype(np.float32))
x.tofile(sys.argv[2]); print("wrote", sys.argv[2], x.shape, "absmax", float(np.abs(x).max()))
