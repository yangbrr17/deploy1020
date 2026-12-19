import sys, struct
out, syms = sys.argv[1], set(sys.argv[2:])
f = sys.stdin.buffer; fh = {}; loc = {}; n = 0
rd = f.read
while True:
    h = rd(2)
    if len(h) < 2: break
    L = (h[0] << 8) | h[1]; m = rd(L)
    if len(m) < L: break
    c = m[0]
    if c == 82:
        s = m[11:19].decode().strip()
        if s in syms: loc[m[1:3]] = s; fh[s] = open(f"{out}/{s}.bin", "wb")
    else:
        s = loc.get(m[1:3])
        if s is not None and c in (65, 70, 69, 67, 88, 68, 85): fh[s].write(h); fh[s].write(m)
for x in fh.values(): x.close()
print("done")
