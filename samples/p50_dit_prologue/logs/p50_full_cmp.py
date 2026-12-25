import numpy as np
def bf2f(a): return (np.asarray(a).astype(np.uint32)<<16).view(np.float32)
D="/tmp/xuan-xpu-p50_tmp/dump_full/"
def rel(a,b):
    a=np.asarray(a,dtype=np.float64).reshape(-1); b=np.asarray(b,dtype=np.float64).reshape(-1)
    return round(float(np.sqrt(((a-b)**2).sum()/(b*b).sum())),4)
def load(n): return bf2f(np.frombuffer(open(D+n,"rb").read(),dtype=np.uint16))
gs={i:np.load("/tmp/p49tmp/golddump/xp_gold_after_blk%d.npy"%i).astype(np.float64) for i in (0,1,10,20,30,40,49)}
print("with REAL rope:")
for i in sorted(gs):
    x=load("xp13b_layer_%d.bf16"%i).reshape(37,5376).astype(np.float64)
    print(" layer",i,"rel vs gold after_blk", rel(x, gs[i]), "rms ours", round(float(np.sqrt((x**2).mean())),1), "gold", round(float(np.sqrt((gs[i]**2).mean())),1))
p=load("xp13b_s0_prologue.bf16").reshape(37,5376).astype(np.float64); gi=np.load("/tmp/p49tmp/golddump/xp_gold_l0_attn_in.npy").astype(np.float64)
print("prologue (with rope) vs gold attn_in:", rel(p,gi))
att=load("xp13b_s0_attn.bf16").reshape(37,7168).astype(np.float64); d1=load("xp13b_s0_delta1.bf16").reshape(37,5376).astype(np.float64)
print("delta1 vs gold l0_attn_out:", rel(d1, np.load("/tmp/p49tmp/golddump/xp_gold_l0_attn_out.npy")))
# final output compare to gold final v_packed
ov=np.load(D+"out_v.npy").astype(np.float64); oa=np.load(D+"out_a.npy").astype(np.float64)
gv=np.load("/tmp/p49tmp/golddump/xp_gold_final_v.npy").astype(np.float64); ga=np.load("/tmp/p49tmp/golddump/xp_gold_final_a.npy").astype(np.float64)
print("our out_v vs gold final_v:", rel(ov,gv), "out_a vs gold final_a:", rel(oa,ga), "rms ours", np.sqrt((ov**2).mean()), np.sqrt((oa**2).mean()), "gold", np.sqrt((gv**2).mean()), np.sqrt((ga**2).mean()))
