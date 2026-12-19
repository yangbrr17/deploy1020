# From order-level data, build what a tick-by-tick L2 feed shows (each event: add / fill / cancel with its size at a price),
# reconstruct the queue's age make-up from that alone, and compare with the truth.
# Virtual tail order every 5 s at best bid and ask (09:35-15:50); followed until queue ahead is gone or 300 s.
import sys, struct, numpy as np
sym, raw, out = sys.argv[1:4]
NS = 10**9; u = struct.unpack_from; nan = float("nan")
orders = {}            # ref -> [side, price, shares, seq, t_add]
refs = {}              # (side, price) -> {ref: None}   true queue in priority order
est = {}               # (side, price) -> list of [t_add, size]   queue as reconstructed from L2 events
lev = [{}, {}]; best = [None, None]; seq = 0; tlev = {}
cum = [[0, 0, 0], [0, 0, 0]]; hist = []
vq = {}; live = [[], []]; recs = []
CK = (10, 30, 60)
class V: pass
def newbest(s):
    k = lev[s]; best[s] = (max(k) if s == 0 else min(k)) if k else None
def finish(v, t, why):
    for i in range(len(CK)):
        if v.ck[2*i] != v.ck[2*i]: v.ck[2*i], v.ck[2*i+1] = (v.ex, v.can) if why == 1 else (nan, nan)
    recs.append([v.t/NS, v.s, v.A0, (t-v.t)/NS, why, v.ta, v.ex, v.can] + v.f + v.ck)
    vq[(v.s, v.p)].remove(v); live[v.s].remove(v)
def add(ref, s, p, sh, t):
    global seq
    seq += 1; orders[ref] = [s, p, sh, seq, t]; k = lev[s]; key = (s, p)
    if p not in k: k[p] = 0; tlev[key] = t; refs[key] = {}; est[key] = []
    k[p] += sh; refs[key][ref] = None; est[key].append([t, sh])
    b = best[s]
    if b is None or (p > b if s == 0 else p < b):
        best[s] = p
        for v in live[s]:
            if v.ta != v.ta: v.ta = (t - v.t)/NS
    elif p == b: cum[s][2] += sh
def reduce(ref, sh, t, kind, full=False):
    o = orders.get(ref)
    if o is None: return
    s, p, q, sq, _ = o; key = (s, p)
    if full: sh = q
    o[2] = q - sh
    if o[2] <= 0: del orders[ref]; del refs[key][ref]
    E = est[key]
    if kind == 0:                                   # fill: L2 knows it comes off the front
        r = sh
        while r > 0 and E:
            if E[0][1] <= r: r -= E[0][1]; E.pop(0)
            else: E[0][1] -= r; r = 0
    else:                                           # cancel of size sh: youngest entry of exactly that size, else youngest larger, else from the back
        j = -1
        for i in range(len(E)-1, -1, -1):
            if E[i][1] == sh: j = i; break
        if j >= 0: E.pop(j)
        else:
            for i in range(len(E)-1, -1, -1):
                if E[i][1] > sh: j = i; break
            if j >= 0: E[j][1] -= sh
            else:
                r = sh
                while r > 0 and E:
                    if E[-1][1] <= r: r -= E[-1][1]; E.pop()
                    else: E[-1][1] -= r; r = 0
    k = lev[s]; k[p] -= sh
    if p == best[s]: cum[s][kind] += sh
    L = vq.get(key)
    if L:
        for v in L[:]:
            if sq <= v.seq:
                if kind == 0: v.ex += sh
                else: v.can += sh
                if v.ex + v.can >= v.A0: finish(v, t, 1)
    if k[p] <= 0:
        del k[p]; del refs[key]; del est[key]; del tlev[key]
        if p == best[s]: newbest(s)
def comp(pairs, t, A0):                              # shares of volume older than 1, 10, 60 s; count; largest entry share
    a1 = a10 = a60 = 0; mx = 0; n = 0
    for ta, sh in pairs:
        n += 1; d = t - ta
        if d > NS: a1 += sh
        if d > 10*NS: a10 += sh
        if d > 60*NS: a60 += sh
        if sh > mx: mx = sh
    return [a1/A0, a10/A0, a60/A0, n, mx/A0]
def place(t):
    for s in (0, 1):
        p = best[s]
        if p is None: continue
        key = (s, p); A0 = lev[s][p]
        v = V(); v.t, v.s, v.p, v.seq, v.A0 = t, s, p, seq, A0; v.ex = v.can = 0; v.ta = nan; v.ck = [nan]*(2*len(CK))
        h = len(hist); c = cum[s]
        def rate(w):
            if h <= w: return [nan]*3
            a = hist[h-1-w][3*s:3*s+3]; return [(c[i]-a[i])/w for i in range(3)]
        o = best[1-s]; oq = lev[1-s][o] if o is not None else nan
        v.f = [oq, (t - tlev[key])/NS] + rate(10) + rate(60) + comp([(orders[r][4], orders[r][2]) for r in refs[key]], t, A0) + comp(est[key], t, A0)
        vq.setdefault(key, []).append(v); live[s].append(v)
def tick(t):
    hist.append(cum[0] + cum[1])
    for s in (0, 1):
        for v in live[s][:]:
            el = (t - v.t)/NS
            for i, c in enumerate(CK):
                if el >= c and v.ck[2*i] != v.ck[2*i]: v.ck[2*i], v.ck[2*i+1] = v.ex, v.can
            if el >= 300: finish(v, t, 0)
d = open(f"{raw}/{sym}.bin", "rb").read(); i = 0; N = len(d)
T0, T1 = int(9.5*3600*NS), 16*3600*NS; P0, P1 = int((9.5*3600+300)*NS), int((15*3600+50*60)*NS)
nsec = T0; nplace = P0
while i < N:
    L = (d[i] << 8) | d[i+1]; b = i + 2; i = b + L; c = d[b]
    t = int.from_bytes(d[b+5:b+11], "big")
    if t > T1: break
    while t >= nsec and nsec <= T1:
        tick(nsec)
        if nsec == nplace and nplace <= P1: place(nsec); nplace += 5*NS
        nsec += NS
    if c == 65 or c == 70:
        ref, sd, sh = u(">QcI", d, b+11); p = u(">I", d, b+32)[0]; add(ref, 0 if sd == b"B" else 1, p, sh, t)
    elif c == 69 or c == 67:
        ref, sh = u(">QI", d, b+11); reduce(ref, sh, t, 0)
    elif c == 88:
        ref, sh = u(">QI", d, b+11); reduce(ref, sh, t, 1)
    elif c == 68:
        reduce(u(">Q", d, b+11)[0], 0, t, 1, True)
    elif c == 85:
        old, new, sh, p = u(">QQII", d, b+11); o = orders.get(old)
        if o is not None: s = o[0]; reduce(old, 0, t, 1, True); add(new, s, p, sh, t)
COLS = ["t", "side", "A0", "dur", "why", "t_away", "ex_a", "can_a", "oppq", "lvl_age", "ex10", "can10", "add10", "ex60", "can60", "add60",
        "T_old1", "T_old10", "T_old60", "T_n", "T_max", "E_old1", "E_old10", "E_old60", "E_n", "E_max"] + [f"{k}{c}" for c in CK for k in ("exa", "cana")]
np.savez_compressed(f"{out}/{sym}.npz", recs=np.array(recs, dtype=float), cols=np.array(COLS)); print(sym, len(recs))
