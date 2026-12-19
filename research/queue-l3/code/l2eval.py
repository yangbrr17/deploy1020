import sys, numpy as np, warnings, json
warnings.filterwarnings("ignore"); np.seterr(all="ignore")
from sklearn.ensemble import HistGradientBoostingRegressor as GR, HistGradientBoostingClassifier as GC
from sklearn.metrics import r2_score, roc_auc_score
out, days = sys.argv[1], sys.argv[2:]; SY = ["F", "GE", "BAC", "CSCO", "INTC", "MSFT", "AMD", "AAPL"]
res = {}
for s in SY:
    R = []; D = []
    for i, d in enumerate(days):
        z = np.load(f"{out}/{d}/{s}.npz"); R.append(z["recs"]); D.append(np.full(len(z["recs"]), i)); c = {k: j for j, k in enumerate(z["cols"])}
    R = np.concatenate(R); day = np.concatenate(D); g = lambda k: R[:, c[k]]; A0 = g("A0")
    base = np.c_[np.log(A0), (A0-g("oppq"))/(A0+g("oppq")), np.log1p(g("lvl_age")), g("side")] 
    base = np.c_[base, *[np.log1p(g(k)/A0) for k in ("ex10", "can10", "add10", "ex60", "can60", "add60")]]
    E = np.c_[g("E_old1"), g("E_old10"), g("E_old60"), g("E_n"), g("E_max")]; T = np.c_[g("T_old1"), g("T_old10"), g("T_old60"), g("T_n"), g("T_max")]
    sets = {"base": base, "base+count": np.c_[base, g("T_n")], "base+L2rec": np.c_[base, E], "base+count+L2rec": np.c_[base, g("T_n"), E], "base+true": np.c_[base, T]}
    ys = {"can30": g("cana30")/A0, "cons30": np.minimum(1, (g("exa30")+g("cana30"))/A0), "front60": ((g("why") == 1) & (g("dur") <= 60)).astype(float)}
    r = {"n": int(len(R)), "rec": {}, "truth": {}}
    for k in ("old1", "old10", "old60", "n"):
        a, b = g("E_"+k), g("T_"+k); r["rec"][k] = [float(np.corrcoef(a, b)[0, 1]), float(np.mean(np.abs(a-b))), float(np.mean(b))]
    r["ybar"] = {k: float(np.nanmean(v)) for k, v in ys.items()}
    for yn, y in ys.items():
        ok = np.isfinite(y); r[yn] = {}
        for sn, X in sets.items():
            P = np.full(len(y), np.nan)
            for i in range(len(days)):
                tr, te = ok & (day != i), ok & (day == i)
                if yn == "front60": P[te] = GC(max_depth=4, max_iter=150, learning_rate=0.06, min_samples_leaf=100, l2_regularization=1.0).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
                else: P[te] = GR(max_depth=4, max_iter=150, learning_rate=0.06, min_samples_leaf=100, l2_regularization=1.0).fit(X[tr], y[tr]).predict(X[te])
            r[yn][sn] = float(roc_auc_score(y[ok], P[ok]) if yn == "front60" else r2_score(y[ok], P[ok]))
    # by true old60 tercile: share of queue ahead cancelled within 30 s
    q = np.quantile(g("T_old60"), [1/3, 2/3]); gi = np.digitize(g("T_old60"), q); y = ys["can30"]
    r["truth"]["can30_by_old60"] = [[float(np.mean(g("T_old60")[gi == k])), float(np.nanmean(y[gi == k]))] for k in range(3)]
    res[s] = r
json.dump(dict(days=days, res=res), open(f"{out}/l2eval_{len(days)}d.json", "w"), indent=1)
print("reconstruction: corr / MAE / true mean")
for s in SY: print(f"{s:5s}", "  ".join(f"{k}: {v[0]:.2f}/{v[1]:.2f}/{v[2]:.2f}" for k, v in res[s]["rec"].items()))
print("\ntrue share older than 60 s (tercile mean) -> share of queue ahead cancelled in 30 s")
for s in SY: print(f"{s:5s}", "  ".join(f"{a:.2f}->{b:.2f}" for a, b in res[s]["truth"]["can30_by_old60"]))
for yn in ("can30", "cons30", "front60"):
    print(f"\n{yn} ({'AUC' if yn == 'front60' else 'R2'}), mean target; base | +count | +L2rec | +count+L2rec | +true")
    for s in SY: print(f"{s:5s} {res[s]['ybar'][yn]:.2f} ; " + " | ".join(f"{v:.3f}" for v in res[s][yn].values()))
