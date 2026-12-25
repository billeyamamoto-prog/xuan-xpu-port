import numpy as np
def rel(a,b):
    a=np.asarray(a,dtype=np.float64).reshape(-1); b=np.asarray(b,dtype=np.float64).reshape(-1)
    return round(float(np.sqrt(((a-b)**2).sum()/(b*b).sum())),4)
def cos(a,b):
    a=np.asarray(a,dtype=np.float64).reshape(-1); b=np.asarray(b,dtype=np.float64).reshape(-1)
    return round(float((a*b).sum()/np.linalg.norm(a)/np.linalg.norm(b)),4)
ov=np.load("/tmp/xuan-xpu-p50_tmp/dump_full/out_v.npy").astype(np.float64)   # [20,96] rows (t,i,j) x (c,di,dj) raw rows
g="/tmp/xuan-xpu-p49_out/gold_t2va/"
fv=np.load(g+"final_video_latent.npy").reshape(-1).astype(np.float64); iv=np.load(g+"init_video.npy").reshape(-1).astype(np.float64)
raw_gold=(fv-iv).reshape(24,5,4,4)   # latent [c,t,h,w]
# unpatchify probe rows -> latent
a=np.zeros((24,5,4,4)); r=0
for t in range(5):
    for i in range(2):
        for j in range(2):
            k=0
            for c in range(24):
                for di in range(2):
                    for dj in range(2):
                        a[c,t,2*i+di,2*j+dj]=ov[r][k]; k+=1
            r+=1
print("probe out_v rms", np.sqrt((a**2).mean()), "raw_gold(video) rms", np.sqrt((raw_gold**2).mean()))
print("probe out_v vs raw_gold video:", rel(a,raw_gold), "cos", cos(a,raw_gold))
# CLI raw video = lat-iv
lat=np.fromfile("/tmp/xuan-xpu-p50_out/cli_t2va/latent.f32",dtype=np.float32).astype(np.float64)[:1920]
print("CLI raw_v vs raw_gold video:", rel(lat-iv, raw_gold), "cos", cos(lat-iv, raw_gold))
