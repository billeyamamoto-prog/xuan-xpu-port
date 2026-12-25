import struct, sys, collections
data=open(sys.argv[1],"rb").read()
n=len(data)//4
words=list(struct.unpack("<%dI"%n, data))
assert words[0]==0x07230203
i=5
ops=collections.Counter()
storages=collections.Counter()
ptr_storages=collections.Counter()
op_names={}
# minimal opcode table from SPIR-V headers
KNOWN={
  59:"OpVariable",224:"OpControlBarrier",225:"OpMemoryBarrier",32:"OpTypePointer",28:"OpTypeArray",23:"OpTypeVector",
  21:"OpTypeFloat",22:"OpTypeInt", 30:"OpTypeStruct", 61:"OpLoad",62:"OpStore", 4457:"OpCooperativeMatrixMulAddKHR",
  5359:"OpCooperativeMatrixLoadKHR", 5360:"OpCooperativeMatrixStoreKHR", 4456:"OpCooperativeMatrixLengthKHR",
  30:"OpTypeStruct", 43:"OpTypeImage", 47:"OpTypeFunction", 54:"OpFunction", 56:"OpFunctionEnd", 57:"OpFunctionParameter",
  19:"OpTypeVoid", 20:"OpTypeBool", 33:"OpTypeVector", 26:"OpTypeVoid", 8:"OpLine",
}
while i < n:
    w=words[i]; wc=w>>16; op=w&0xffff
    ops[op]+=1
    if op==59 and i+3 < n:
        storages[words[i+3]]+=1   # OpVariable: result type, result id, storage class
    if op==32 and i+2 < n:
        ptr_storages[words[i+2]]+=1  # OpTypePointer: element type, storage class
    i+=wc
print("total instructions:",sum(ops.values()))
print("OpVariable storage classes (counts):", dict(storages))
print("OpTypePointer storage classes (counts):", dict(ptr_storages))
print("OpControlBarrier:",ops.get(224,0), "OpMemoryBarrier:",ops.get(225,0))
print("CooperativeMatrixMulAdd(op4457):",ops.get(4457,0))
for op,c in sorted(ops.items()):
    if op in (4457,5359,5360,224,225) or op in KNOWN and op>=4000:
        print(KNOWN.get(op,op), c)
# list function names from OpName debug: not parsed; dump opcodes >= 4000
print("opcodes >=4000:", {k:v for k,v in ops.items() if k>=4000})
