# Per-stock summary of one day of order-level messages (regular hours 09:30-16:00; book statistics time-weighted over 09:35-15:55).
import sys, struct, json, numpy as np
sym, raw, out = sys.argv[1:4]
NS = 10**9; u = struct.unpack_from
orders = {}; lev = [{}, {}]; cnt = [{}, {}]; best = [None, None]
T0, T1 = int(9.5*3600*NS), 16*3600*NS; W0, W1 = T0 + 300*NS, T1 - 300*NS
n = dict(add=0, exe=0, can=0, rep=0); vol = 0; notional = 0.0; ntr = 0; life_c = []; life_e = []; add_sh = 0; exe_sh = 0
acc = dict(w=0.0, spr=0.0, one=0.0, mid=0.0, q=0.0, k=0.0, lock=0.0); last = None; state = None
def newbest(s):
    k = lev[s]; best[s] = (max(k) if s == 0 else min(k)) if k else None
def snap(t):
    global last, state
    if state is not None and last is not None:
        a, b = max(last, W0), min(t, W1)
        if b > a:
            w = (b - a)/NS; spr, mid, q, k = state
            if spr > 0:
                acc["w"] += w; acc["spr"] += w*spr; acc["one"] += w*(spr == 100); acc["mid"] += w*mid; acc["q"] += w*q; acc["k"] += w*k
            else: acc["lock"] += w
    last = t
    if best[0] is not None and best[1] is not None:
        b0, b1 = best
        state = (b1 - b0, (b0 + b1)/2, (lev[0][b0] + lev[1][b1])/2, (cnt[0][b0] + cnt[1][b1])/2)
    else: state = None
def add(ref, s, p, sh, t):
    orders[ref] = [s, p, sh, t]; k = lev[s]; k[p] = k.get(p, 0) + sh; cnt[s][p] = cnt[s].get(p, 0) + 1
    b = best[s]
    if b is None or (p > b if s == 0 else p < b): best[s] = p
def reduce(ref, sh, t, kind, full=False):
    o = orders.get(ref)
    if o is None: return 0
    s, p, q, ta = o
    if full: sh = q
    o[2] = q - sh
    if o[2] <= 0:
        del orders[ref]; cnt[s][p] -= 1
        if T0 <= t <= T1: (life_e if kind == 0 else life_c).append((t - ta)/NS)
    lev[s][p] -= sh
    if lev[s][p] <= 0:
        del lev[s][p]; del cnt[s][p]
        if p == best[s]: newbest(s)
    return sh, p
d = open(f"{raw}/{sym}.bin", "rb").read(); i = 0; N = len(d)
while i < N:
    L = (d[i] << 8) | d[i+1]; b = i + 2; i = b + L; c = d[b]
    t = int.from_bytes(d[b+5:b+11], "big")
    if t > T1: break
    hrs = t >= T0
    if c == 65 or c == 70:
        ref, sd, sh = u(">QcI", d, b+11); p = u(">I", d, b+32)[0]; add(ref, 0 if sd == b"B" else 1, p, sh, t)
        if hrs: n["add"] += 1; add_sh += sh
    elif c == 69 or c == 67:
        ref, sh = u(">QI", d, b+11); r = reduce(ref, sh, t, 0)
        if hrs and r: n["exe"] += 1; vol += r[0]; notional += r[0]*r[1]/1e4; exe_sh += r[0]
    elif c == 88:
        ref, sh = u(">QI", d, b+11); r = reduce(ref, sh, t, 1)
        if hrs and r: n["can"] += 1
    elif c == 68:
        r = reduce(u(">Q", d, b+11)[0], 0, t, 1, True)
        if hrs and r: n["can"] += 1
    elif c == 85:
        old, new, sh, p = u(">QQII", d, b+11); o = orders.get(old)
        if o is not None:
            s = o[0]; reduce(old, 0, t, 1, True); add(new, s, p, sh, t)
            if hrs: n["rep"] += 1; add_sh += sh
    if hrs: snap(t)
w = acc["w"]; mid = acc["mid"]/w/1e4
res = dict(sym=sym, price=mid, spread_cents=acc["spr"]/w/100, spread_bps=acc["spr"]/w/1e4/mid*1e4, one_tick_share=acc["one"]/w, tick_bps=0.01/mid*1e4,
           depth_shares=acc["q"]/w, depth_usd=acc["q"]/w*mid, orders_at_best=acc["k"]/w, adds=n["add"], execs=n["exe"], cancels=n["can"], replaces=n["rep"],
           volume=vol, notional=notional, exec_size=vol/max(n["exe"], 1), add_size=add_sh/max(n["add"]+n["rep"], 1), exec_share_of_added=exe_sh/max(add_sh, 1),
           life_cancel_med=float(np.median(life_c)), life_cancel_p10=float(np.quantile(life_c, .1)), cancel_within_1s=float(np.mean(np.array(life_c) < 1)), life_exec_med=float(np.median(life_e)))
json.dump(res, open(f"{out}/{sym}.json", "w")); print(sym, "ok")
