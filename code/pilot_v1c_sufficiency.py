"""Pilot v1c: nearest-neighbour sufficiency of the LEARNED codes (same metric as
theory_check_v3): fraction of nearest-neighbour pairs in message space whose actions
differ in at least one evaluation context. Also nonparametric (kNN) information:
how much of b beyond a, and of the Sp=4 decision variable, is recoverable from m.
Reference values for fixed messages (intent = a, appraisal (a,b)) are computed on the
same sample."""
import json, sys
import numpy as np
from scipy.spatial import cKDTree
from sklearn.neighbors import KNeighborsRegressor
sys.path.insert(0, "code")
import pilot_v1 as P
rng0 = np.random.default_rng(7)
C_q = [(q, 0.0) for q in (0.2, 0.3, 0.7, 0.8, 0.9)]
C_ev = C_q + [(q, Sp) for q in (0.2, 0.3, 0.7, 0.8, 0.9) for Sp in (2.0, 4.0)]   # held-out Sp

def disagree(th, m, ctxs):
    m = m.reshape(len(m), -1); m = (m - m.mean(0)) / (m.std(0) + 1e-12)
    m = m + 1e-9 * rng0.standard_normal(m.shape)
    _, idx = cKDTree(m).query(m, k=2); j = idx[:, 1]
    A = np.stack([P.label(th, q, Sp) for q, Sp in ctxs], 1)
    return float((A != A[j]).any(1).mean())

def knn_r2(X, y):
    X = X.reshape(len(X), -1); X = (X - X.mean(0)) / (X.std(0) + 1e-12); n = len(X) // 2
    return float(KNeighborsRegressor(30).fit(X[:n], y[:n]).score(X[n:], y[n:]))

def measures(th, m):
    a, b = P.ab(th)
    rb = b - KNeighborsRegressor(30).fit(a[:, None], b).predict(a[:, None])   # b beyond a (nonparametric)
    return {"disagree_new_q": disagree(th, m, C_q), "disagree_new_q_and_heldout_Sp": disagree(th, m, C_ev),
            "knnR2_b_beyond_a": knn_r2(m, rb), "knnR2_a": knn_r2(m, a), "knnR2_dec_Sp4": knn_r2(m, a + 4 * b)}

if __name__ == "__main__":
    out = {}
    th_ref = P.sample_types(20000, rng0); a, b = P.ab(th_ref)
    for name, m in {"ref: intent (a)": a, "ref: appraisal (a,b)": np.stack([a, b], 1), "ref: type (g,T,R)": th_ref}.items():
        out[name] = measures(th_ref, m); print(name, {k: round(v, 4) for k, v in out[name].items()}, flush=True)
    for regime, sps in (("(i) q only", (0.0,)), ("(ii) q and Sp", P.SP_TRAIN_II)):
        for k in (1, 2):
            runs = []
            for s in (0, 1, 2):
                enc, rec, rng = P.train(None, k, sps, s, learn_sender=True)
                th, m, _ = P.evaluate(enc, rec, rng, ())
                runs.append(measures(th, m))
            key = f"learned {regime} k={k}"; out[key] = runs
            print(key, {kk: round(float(np.mean([r[kk] for r in runs])), 4) for kk in runs[0]}, flush=True)
    json.dump(out, open(sys.argv[1], "w"), indent=1)
