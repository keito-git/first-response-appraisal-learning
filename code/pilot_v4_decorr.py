"""Pilot v4 (experiment 2): regime switch E1 and invariance E2 under the decorrelated
prior B (Corr(a,b) = -0.69 among cooperators instead of -0.94). Main config of
pilot_v2_robust (k=2, sigma=0.1, Sp_train=(0,1,3), 4000 steps), 10 seeds.
Also reports the share of Var(b) not explained by a (kNN), and the E2 invariance
measure per seed."""
import json, os, sys
import numpy as np
from sklearn.neighbors import KNeighborsRegressor
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import pilot_v1 as P
import pilot_v1c_sufficiency as S
import pilot_v2_robust_lib as L

P.set_prior("B")
rng = np.random.default_rng(0); th = P.sample_types(200_000, rng); a, b = P.ab(th)
n = len(a) // 2
knn = KNeighborsRegressor(50).fit(a[:n, None], b[:n])
share = float(np.var(b[n:] - knn.predict(a[n:, None])) / np.var(b[n:]))
print(f"prior B: corr(a,b)={np.corrcoef(a, b)[0,1]:.3f}  Var(b beyond a)/Var(b)={share:.3f}", flush=True)
out = {"corr_ab": float(np.corrcoef(a, b)[0, 1]), "share_b_beyond_a": share}
r1 = [L.run((0.0,), s, 0.1, 4000) for s in range(10)]
r2 = [L.run((0.0, 1.0, 3.0), s, 0.1, 4000) for s in range(10)]
keys = list(r1[0].keys())
out["summary"] = {k: {"(i)": round(float(np.mean([r[k] for r in r1])), 4),
                      "(ii)": round(float(np.mean([r[k] for r in r2])), 4),
                      "diff_CI95": L.ci([r[k] for r in r1], [r[k] for r in r2])} for k in keys}
out["runs_i"], out["runs_ii"] = r1, r2
print(json.dumps(out["summary"]), flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
print("DONE", flush=True)
