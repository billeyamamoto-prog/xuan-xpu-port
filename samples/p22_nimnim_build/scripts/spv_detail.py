import struct, sys, collections
data=open(sys.argv[1],"rb").read(); n=len(data)//4
words=list(struct.unpack("<%dI"%n, data)); i=5
# find strings (OpName etc.)
res_types={}
for i2 in range(5,n):
    pass
i=5
var=[]
while i<n:
    w=words[i]; wc=w>>16; op=w&0xffff
    if op==59:
        var.append((words[i+1],words[i+2],words[i+3]))
    i+=wc
print("variables (result-type-id, result-id, storage class):", var)
# find pointer types: op32: result id, storage class
i=5; ptrs={}
while i<n:
    w=words[i]; wc=w>>16; op=w&0xffff
    if op==32: ptrs[words[i+1]]=words[i+2]
    i+=wc
print("pointer type id -> storage class:", ptrs)
# print type of variables
for rt,rid,sc in var:
    print("var",rid,"type",rt,"storageclass",sc,"ptr_sc",ptrs.get(rt))
