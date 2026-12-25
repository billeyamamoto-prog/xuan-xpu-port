import numpy as np
def rel(a,b):
    a=np.asarray(a,dtype=np.float64).reshape(-1); b=np.asarray(b,dtype=np.float64).reshape(-1)
    return round(float(np.sqrt(((a-b)**2).sum()/(b*b).sum())),4)
n="/tmp/xuan-xpu-p50_out/cli_t2va/"; p49="/tmp/xuan-xpu-p49_out/cli_t2va_s42/"; g="/tmp/xuan-xpu-p49_out/gold_t2va/"
# this run vs phase 49 CLI
for f in ["latent.f32","video_pixels.f32","audio_pcm.f32","text_embed.f32"]:
    a=np.fromfile(n+f,dtype=np.float32); b=np.fromfile(p49+f,dtype=np.float32)
    print(f,"new-vs-p49 rel",rel(a,b),"maxabs diff",float(np.abs(a-b).max()), "rms", float(np.sqrt((a.astype(np.float64)**2).mean())))
# vs gold
lat=np.fromfile(n+"latent.f32",dtype=np.float32).astype(np.float64)
fv=np.load(g+"final_video_latent.npy").reshape(-1).astype(np.float64); fa=np.load(g+"final_audio_latent.npy").reshape(-1).astype(np.float64)
print("final latent video rel vs gold:", rel(lat[:1920],fv), "audio:", rel(lat[1920:],fa))
iv=np.load(g+"init_video.npy").reshape(-1).astype(np.float64); ia=np.load(g+"init_audio.npy").reshape(-1).astype(np.float64)
# video velocity = init - final
print("velocity video rel vs gold (init-final):", rel(iv-lat[:1920], iv-fv), "cos", round(float(((iv-lat[:1920])*(iv-fv)).sum()/np.linalg.norm(iv-lat[:1920])/np.linalg.norm(iv-fv)),4))
print("velocity audio rel vs gold:", rel(ia-lat[1920:], ia-fa))
gv=np.transpose(np.load(g+"video_pixels.npy"), [0,4,1,2,3]).astype(np.float64); cv=np.fromfile(n+"video_pixels.f32",dtype=np.float32).reshape(1,3,17,64,64).astype(np.float64)
print("video pixels rel vs gold:", rel(cv,gv), "cos", round(float((cv*gv).sum()/np.linalg.norm(cv)/np.linalg.norm(gv)),4), "rms ours/gold", np.sqrt((cv**2).mean()), np.sqrt((gv**2).mean()))
ga=np.load(g+"audio_out.npy").reshape(4000,2).T.astype(np.float64); ca=np.fromfile(n+"audio_pcm.f32",dtype=np.float32).reshape(2,4000).astype(np.float64)
print("audio pcm rel vs gold:", rel(ca,ga), "cos", round(float((ca*ga).sum()/np.linalg.norm(ca)/np.linalg.norm(ga)),4), "rms ours/gold", np.sqrt((ca**2).mean()), np.sqrt((ga**2).mean()))
