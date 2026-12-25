import numpy as np, torch, sys, os
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
import xuan_ref as X
S,H=256,8; NQ=4
g=torch.Generator("cpu").manual_seed(0)
q=torch.randn(S,H*128,generator=g).to(torch.bfloat16); k=torch.randn(S,H*128,generator=g).to(torch.bfloat16); v=torch.randn(S,H*128,generator=g).to(torch.bfloat16)
f=torch.cat([q,k,v],1).float().numpy().reshape(S,3,H,128)
qt=torch.from_numpy(np.ascontiguousarray(f[:,0].transpose(1,0,2))); kt=torch.from_numpy(np.ascontiguousarray(f[:,1].transpose(1,0,2))); vt=torch.from_numpy(np.ascontiguousarray(f[:,2].transpose(1,0,2)))
to=np.fromfile("/tmp/xuan-xpu-p12/logs/tailo.bin", dtype=np.float32).reshape(H,NQ,128)  # from the r=0.2 dump (second call in dbg_sel2 writes r=0.2)
s=np.fromfile("/tmp/xuan-xpu-p12/logs/sblk.bin", dtype=np.float32).reshape(H,NQ,NQ)
# reference: r=0.2
r=0.2
def bmean(x):
    pad=torch.zeros(H,NQ*64,128); pad[:,:S]=x; return pad.reshape(H,NQ,64,128).mean(2)
qm=bmean(qt); km=bmean(kt); kmc=km-kt.mean(1,keepdim=True)
sb=X.ord16((qm@kmc.transpose(1,2))*(1/128**0.5*1.4426950408889634))
vpad=torch.zeros(H,NQ*64,128); vpad[:,:S]=vt
vsum=vpad.reshape(H,NQ,64,128).sum(2)
h=0; qbi=0
kth=sb[h,qbi].sort(descending=True).values[0]
kb=torch.arange(NQ); qb=torch.arange(NQ)[:,None]
diag=((kb-qbi).abs()<=1)
ex=diag | (sb[h,qbi]>=kth)
tm=~ex
print("tail blocks", tm.nonzero(as_tuple=True)[0].tolist())
u=sb[h,qbi][tm]; mt=u.max()
w=torch.exp2(u-mt)
ot=(w[:,None]*vsum[h,tm]).sum(0).numpy()
print("SYCL tail_o[0,0,:6]", to[0,0,:6])
print("ref  tail_o[0,0,:6]", ot[:6])
print("relL2", np.linalg.norm(to[0,0]-ot)/np.linalg.norm(ot))
print("SYCL sblk[0,0]", s[0,0], "ref", sb[0,0].numpy())
