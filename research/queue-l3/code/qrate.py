# Queue rates for virtual tail orders. Every 5 s (09:35-15:50) a virtual order joins the tail of the best bid and best ask.
# Followed until: queue ahead is gone (front), a better same-side price appears (away), or 300 s.
import sys, struct, numpy as np
sym, raw, out = sys.argv[1:4]
NS = 10**9; u = struct.unpack_from
orders = {}                      # ref -> [side, price, shares, seq]
lev = [{}, {}]                   # side -> price -> shares
best = [None, None]; seq = 0
cum = [[0, 0, 0], [0, 0, 0]]     # per side at the best price: executed, cancelled, added shares
hist = []                        # per second: (ex0, can0, add0, ex1, can1, add1)
vq = {}                          # (side, price) -> list of live virtual orders
live = [[], []]; recs = []
CK = (10, 30, 60)
class V: pass
def newbest(s):
    k = lev[s]
    best[s] = (max(k) if s == 0 else min(k)) if k else None
def finish(v, t, why):
    v.done = True
    recs.append([v.t / NS, v.s, v.A0, v.n, v.r10[0], v.r10[1], v.r10[2], v.r60[0], v.r60[1], v.r60[2],
                 (t - v.t) / NS, why, v.ex, v.can, v.A0 - v.ex - v.can] + v.ck)
    vq[(v.s, v.p)].remove(v); live[v.s].remove(v)
def add(ref, s, p, sh, t):
    global seq
    seq += 1; orders[ref] = [s, p, sh, seq]; k = lev[s]; k[p] = k.get(p, 0) + sh
    b = best[s]
    if b is None or (p > b if s == 0 else p < b):
        best[s] = p
        for v in live[s][:]: finish(v, t, 2)          # better price appeared: away
    elif p == b: cum[s][2] += sh
def reduce(ref, sh, t, kind, full=False):
    o = orders.get(ref)
    if o is None: return
    s, p, q, sq = o
    if full: sh = q
    o[2] = q - sh
    if o[2] <= 0: del orders[ref]
    k = lev[s]; k[p] -= sh
    if p == best[s]: cum[s][kind] += sh
    L = vq.get((s, p))
    if L:
        for v in L[:]:
            if sq <= v.seq:
                if kind == 0: v.ex += sh
                else: v.can += sh
                if v.ex + v.can >= v.A0: finish(v, t, 1)   # queue ahead gone: front
    if k[p] <= 0:
        del k[p]
        if p == best[s]: newbest(s)
def place(t):
    for s in (0, 1):
        p = best[s]
        if p is None: continue
        v = V(); v.t, v.s, v.p, v.seq, v.A0 = t, s, p, seq, lev[s][p]; v.ex = v.can = 0; v.done = False; v.ck = [np.nan] * (2 * len(CK))
        v.n = sum(1 for o in orders.values() if o[0] == s and o[1] == p)
        h = len(hist); c = cum[s]
        def rate(w):
            if h <= w: return [np.nan] * 3
            a = hist[h - 1 - w][3 * s:3 * s + 3]; return [(c[i] - a[i]) / w for i in range(3)]
        v.r10, v.r60 = rate(10), rate(60)
        vq.setdefault((s, p), []).append(v); live[s].append(v)
def tick(t):
    hist.append(cum[0] + cum[1])
    for s in (0, 1):
        for v in live[s][:]:
            el = (t - v.t) / NS
            for i, c in enumerate(CK):
                if el >= c and v.ck[2 * i] != v.ck[2 * i]: v.ck[2 * i], v.ck[2 * i + 1] = v.ex, v.can
            if el >= 300: finish(v, t, 0)
d = open(f"{raw}/{sym}.bin", "rb").read(); i = 0; N = len(d)
T0, T1 = int(9.5 * 3600 * NS), 16 * 3600 * NS; P0, P1 = int((9.5 * 3600 + 300) * NS), int((15 * 3600 + 50 * 60) * NS)
nsec = T0; nplace = P0
while i < N:
    L = (d[i] << 8) | d[i + 1]; b = i + 2; i = b + L; c = d[b]
    t = int.from_bytes(d[b + 5:b + 11], "big")
    if t > T1: break
    while t >= nsec and nsec <= T1:
        tick(nsec)
        if nsec == nplace and nplace <= P1: place(nsec); nplace += 5 * NS
        nsec += NS
    if c == 65 or c == 70:
        ref, sd, sh = u(">QcI", d, b + 11); p = u(">I", d, b + 32)[0]; add(ref, 0 if sd == b"B" else 1, p, sh, t)
    elif c == 69 or c == 67:
        ref, sh = u(">QI", d, b + 11); reduce(ref, sh, t, 0)
    elif c == 88:
        ref, sh = u(">QI", d, b + 11); reduce(ref, sh, t, 1)
    elif c == 68:
        reduce(u(">Q", d, b + 11)[0], 0, t, 1, True)
    elif c == 85:
        old, new, sh, p = u(">QQII", d, b + 11); o = orders.get(old)
        if o is not None: s = o[0]; reduce(old, 0, t, 1, True); add(new, s, p, sh, t)
COLS = ["t", "side", "A0", "n", "ex10", "can10", "add10", "ex60", "can60", "add60", "dur", "why", "ex_a", "can_a", "left"] + [f"{k}{c}" for c in CK for k in ("exa", "cana")]
np.savez_compressed(f"{out}/{sym}.npz", recs=np.array(recs, dtype=float), cols=np.array(COLS)); print(sym, len(recs))
