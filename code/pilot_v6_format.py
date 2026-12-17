"""Pilot v6: P3 as a FORMAT question (after pilot v5 showed that the information is
present in the recurrent sender's state h under every condition).
Same training as pilot_v5. Measure LINEAR accessibility (RidgeCV, 5-fold CV R^2) from h of
  - g, r(D|C,Sp=2), the residual of r(D|C,2) beyond (R, r0), and the Sp=4 decision
    variable a + 4b,
compared with the experienced appraisals R and r0 (format control).
Prediction: a social demand for new-event predictions makes the unexperienced appraisal
linearly accessible in h; the sender's own needs (no communication / (i)) do not."""
import json, os, sys
import numpy as np
import torch
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import cross_val_score
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import pilot_v5_recurrent_p3 as V


def lin(X, y):
    return float(np.mean(cross_val_score(RidgeCV(alphas=np.logspace(-4, 3, 15)), X, y, cv=5, scoring="r2")))


@torch.no_grad()
def measure(snd, seed, n=6000):
    rng = np.random.default_rng(10_000 + seed)
    th = V.sample_types(n, rng); h = snd.state(V.history(th, rng)).numpy()
    g, T, R = th.T; r0 = T * (1 - g); r2 = T - g * (T - 2); a = r0 - R
    exp = np.stack([R, r0], 1)
    resid = r2 - V._KNN.predict((exp - V._MU) / V._SD)
    return {"lin_R": lin(h, R), "lin_r0": lin(h, r0), "lin_g": lin(h, g), "lin_r2": lin(h, r2),
            "lin_resid": lin(h, resid), "lin_dec_Sp4": lin(h, a + 4 * g),
            "lin_resid_from_exp_only": lin(exp, resid)}


if __name__ == "__main__":
    out = {}
    for cond in ("no communication", "(i) new q", "(ii) new q and Sp", "(ii) no reward loss"):
        runs = [measure(V.train(cond, s), s) for s in range(6)]
        out[cond] = runs
        print(cond, {k: (round(float(np.mean([r[k] for r in runs])), 3), round(float(np.std([r[k] for r in runs])), 3))
                     for k in runs[0]}, flush=True)
        json.dump(out, open(sys.argv[1], "w"), indent=1)
    print("DONE", flush=True)
