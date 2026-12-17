"""Pilot v1b: direction of the learned code in the standardized (a, b) plane.
Because a and b are correlated among cooperators, raw R^2 cannot tell which one the
signal carries. Here we (1) fit m ~ w_a a~ + w_b b~ (k=1) and report the angle
atan2(w_b, w_a) (theory: 0 deg in regime (i), ~17.5 deg in regime (ii), see
theory_check_v4), and (2) for k=2 report the incremental R^2 of b given a and of a
given b when predicting each from m (partial information)."""
import json, sys
import numpy as np
from sklearn.linear_model import LinearRegression
sys.path.insert(0, "code")
import pilot_v1 as P

def angle(th, m):
    a, b = P.ab(th); X = np.stack([(a - a.mean()) / a.std(), (b - b.mean()) / b.std()], 1)
    w = LinearRegression().fit(X, m[:, 0]).coef_
    if w[0] < 0: w = -w                      # sign of the code is arbitrary
    return float(np.degrees(np.arctan2(w[1], w[0]))), float(LinearRegression().fit(X, m[:, 0]).score(X, m[:, 0]))

def partial(th, m):
    a, b = P.ab(th)
    r2 = lambda X, y: LinearRegression().fit(X, y).score(X, y)
    # residualize b on a, then ask how much of that residual m explains (and vice versa)
    rb = b - LinearRegression().fit(a[:, None], b).predict(a[:, None])
    ra = a - LinearRegression().fit(b[:, None], a).predict(b[:, None])
    return {"R2_b_resid_given_a_from_m": float(r2(m, rb)), "R2_a_resid_given_b_from_m": float(r2(m, ra))}

out = {}
for regime, sps in (("(i) q only", (0.0,)), ("(ii) q and Sp", P.SP_TRAIN_II)):
    for k in (1, 2):
        runs = []
        for s in (0, 1, 2):
            enc, rec, rng = P.train(None, k, sps, s, learn_sender=True)
            th, m, acc = P.evaluate(enc, rec, rng, (0.0, 2.0, 4.0))
            r = {**acc, **partial(th, m)}
            if k == 1:
                r["angle_deg"], r["linR2_m_from_ab"] = angle(th, m)
            runs.append(r)
        out[f"{regime} k={k}"] = runs
        print(regime, k, {kk: round(float(np.mean([r[kk] for r in runs])), 4) for kk in runs[0]},
              "angles" if k == 1 else "", [round(r.get("angle_deg", np.nan), 1) for r in runs] if k == 1 else "", flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
