import json, sys, math
a=json.load(open(sys.argv[1])); b=json.load(open(sys.argv[2]))
va=a["values"]; vb=b["values"]
n=min(len(va),len(vb))
num=den=0.0; mx=0.0
for i in range(n):
    d=va[i]-vb[i]; num+=d*d; den+=vb[i]*vb[i]; mx=max(mx,abs(d))
print("shapes", a["out"], b.get("out"), "len", len(va), len(vb))
print("relL2=%.4e maxabs=%.4e"%(math.sqrt(num/den), mx))
# also compare scaled per-channel absmax? print max abs of each
print("cpp absmax", max(abs(x) for x in va), "torch absmax", max(abs(x) for x in vb))
