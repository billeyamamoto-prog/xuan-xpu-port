import numpy as np
def rel(a,b):
    a=np.asarray(a,dtype=np.float64).reshape(-1); b=np.asarray(b,dtype=np.float64).reshape(-1)
    return round(float(np.sqrt(((a-b)**2).sum()/(b*b).sum())),4)
def cos(a,b):
    a=np.asarray(a,dtype=np.float64).reshape(-1); b=np.asarray(b,dtype=np.float64).reshape(-1)
    return round(float((a*b).sum()/np.linalg.norm(a)/np.linalg.norm(b)),4)
oa=np.load("/tmp/xuan-xpu-p50_tmp/dump_full/out_a.npy").astype(np.float64)   # rows ch*5+t x 32
g="/tmp/xuan-xpu-p49_out/gold_t2va/"
fa=np.load(g+"final_audio_latent.npy").reshape(-1).astype(np.float64); ia=np.load(g+"init_audio.npy").reshape(-1).astype(np.float64)
raw_gold=fa-ia   # [c*2*5 + ch*5 + t]
# probe out_a -> latent layout a[c, ch, t]
a=np.zeros((32,2,5))
for ch in range(2):
    for t in range(5):
        a[:,ch,t]=oa[ch*5+t]
print("probe out_a rms", np.sqrt((a**2).mean()), "raw_gold rms", np.sqrt((raw_gold**2).mean()))
print("probe out_a vs raw_gold:", rel(a,raw_gold), "cos", cos(a,raw_gold))
print("probe out_a vs -raw_gold:", rel(a,-raw_gold), "cos", cos(a,-raw_gold))
print("probe out_a vs gold final_a:", rel(a,fa), "cos", cos(a,fa))
# our CLI latent=ia+raw_ours → raw_ours=lat-ia
lat=np.fromfile("/tmp/xuan-xpu-p50_out/cli_t2va/latent.f32",dtype=np.float32).astype(np.float64)[1920:]
raw_ours=lat-ia
print("CLI raw_ours rms", np.sqrt((raw_ours**2).mean()), "vs raw_gold rel", rel(raw_ours,raw_gold), "cos", cos(raw_ours,raw_gold))
