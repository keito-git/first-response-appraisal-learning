"""Pilot v7: test of Proposition B (theory memo v3).
For each evaluation direction (fixed Sp), the receiver's decision boundaries in message
space at different thresholds (different q) should be PARALLEL iff the code is affine in
(a, b). We fit a logistic regression per context (q, Sp) in standardized message space,
take the boundary normal, and report the angular spread across q within each Sp
(mean over Sp of max pairwise angle, degrees). Also: affinity = linear R^2 of the message
from (a, b) (min over message components).
Codes: fixed appraisal (a, b); fixed projective (a, b)/(1 + lam*b~); fixed nonlinear
(a + 3b^2, exp b); learned codes in regimes (i) and (ii), prior B, 5 seeds."""
import json, os, sys
import numpy as np
from sklearn.linear_model import LogisticRegression, LinearRegression
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import pilot_v1 as P

P.set_prior("B")
QS = (0.2, 0.3, 0.45, 0.6, 0.75, 0.9); SPS = (0.0, 1.0, 2.0, 3.0, 4.0)


def normals(th, m):
    m = (m - m.mean(0)) / m.std(0); out = {}
    for Sp in SPS:
        ws = []
        for q in QS:
            y = P.label(th, q, Sp)
            if 0.05 < y.mean() < 0.95:
                w = LogisticRegression(C=1e4, max_iter=5000).fit(m, y).coef_[0]
                ws.append(w / np.linalg.norm(w))
        if len(ws) >= 2:
            ang = [np.degrees(np.arccos(np.clip(abs(ws[i] @ ws[j]), -1, 1)))
                   for i in range(len(ws)) for j in range(i + 1, len(ws))]
            out[Sp] = float(max(ang))
    return out


def affinity(th, m):
    a, b = P.ab(th); X = np.stack([a, b], 1)
    return float(min(LinearRegression().fit(X, m[:, j]).score(X, m[:, j]) for j in range(m.shape[1])))


def summarize(th, m):
    nr = normals(th, m)
    return {"parallel_spread_deg_mean": float(np.mean(list(nr.values()))), "per_Sp": nr,
            "affinity_minR2": affinity(th, m)}


if __name__ == "__main__":
    rng = np.random.default_rng(3); th = P.sample_types(20000, rng); a, b = P.ab(th)
    bz = (b - b.min()) / (b.max() - b.min())
    fixed = {"appraisal (a, b)": np.stack([a, b], 1),
             "projective (a, b)/(1 + 2 b~)": np.stack([a, b], 1) / (1 + 2 * bz)[:, None],
             "nonlinear (a + 3b^2, exp b)": np.stack([a + 3 * b ** 2, np.exp(b)], 1)}
    out = {}
    for k, m in fixed.items():
        out[k] = summarize(th, m); print(k, round(out[k]["parallel_spread_deg_mean"], 2), round(out[k]["affinity_minR2"], 4), flush=True)
    for regime, sps in (("learned (i) q only", (0.0,)), ("learned (ii) q and Sp", (0.0, 1.0, 3.0))):
        runs = []
        for s in range(5):
            enc, rec, rng2 = P.train(None, 2, sps, s, learn_sender=True)
            th2, m2, _ = P.evaluate(enc, rec, rng2, ())
            runs.append(summarize(th2, m2))
        out[regime] = runs
        print(regime, "spread", [round(r["parallel_spread_deg_mean"], 2) for r in runs],
              "affinity", [round(r["affinity_minR2"], 3) for r in runs], flush=True)
        json.dump(out, open(sys.argv[1], "w"), indent=1)
    print("DONE", flush=True)
