import numpy as np
def rel(a,b):
    a=np.asarray(a,dtype=np.float64).reshape(-1); b=np.asarray(b,dtype=np.float64).reshape(-1)
    return round(float(np.sqrt(((a-b)**2).sum()/(b*b).sum())),4)
def cos(a,b):
    a=np.asarray(a,dtype=np.float64).reshape(-1); b=np.asarray(b,dtype=np.float64).reshape(-1)
    return round(float((a*b).sum()/np.linalg.norm(a)/np.linalg.norm(b)),4)
g="/tmp/xuan-xpu-p49_out/gold_t2va/"
fa=np.load(g+"final_audio_latent.npy").reshape(-1).astype(np.float64); ia=np.load(g+"init_audio.npy").reshape(-1).astype(np.float64)
out1=np.load(g+"step0_v_packed.npy").reshape(-1).astype(np.float64)[1920:]
x=np.load(g+"step0_x_packed.npy").reshape(-1).astype(np.float64)[1920:]
print("x (in) vs ia:", rel(x, ia))
print("out1 rms", np.sqrt((out1**2).mean()), "4fa rms", np.sqrt(((4*fa)**2).mean()), "fa rms", np.sqrt((fa**2).mean()))
print("ia - out1 vs 4fa:", rel(ia-out1, 4*fa), "cos", cos(ia-out1, 4*fa))
print("ia + out1 vs 4fa:", rel(ia+out1, 4*fa), "cos", cos(ia+out1, 4*fa))
print("out1 vs 4fa-ia:", rel(out1, 4*fa-ia), "cos", cos(out1, 4*fa-ia))
print("out1 vs ia-4fa:", rel(out1, ia-4*fa), "cos", cos(out1, ia-4*fa))
print("out1 vs -(ia-4fa):", rel(out1, -(ia-4*fa)))
# maybe final = process_latent_out(x - out1) with x = ia: fa = (ia - out1)/scale → out1 = ia - 4fa
print("ia - out1 vs 4fa maxabs", float(np.abs(ia-out1-4*fa).max()), "rms diff", float(np.sqrt(((ia-out1-4*fa)**2).mean())))
print("ia+out1 vs 4fa maxabs", float(np.abs(ia+out1-4*fa).max()))
# what is fa*4 relative to out1 and ia: fit fa*4 = a*ia + b*out1
A=np.stack([ia,out1],1); sol=np.linalg.lstsq(A, 4*fa, rcond=None)[0]; print("lstsq 4fa = a*ia+b*out1:", sol, "resid", rel(A@sol, 4*fa))
