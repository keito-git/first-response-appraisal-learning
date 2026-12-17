"""Pilot v3b: P3 with a NONLINEAR held-out decoder. Decode the residual of the
unexperienced appraisal r(D|C,Sp=2) beyond the experienced appraisals (R, r0) from
  (a) z alone, and (b) [z, R, r0] minus the baseline [R, r0] alone
(incremental R^2 = information in z beyond experience). MLP regressor, 5-fold CV.
Seeds: 8 per condition."""
import json, sys
import numpy as np
from sklearn.neural_network import MLPRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
sys.path.insert(0, "code")
import pilot_v3_p3 as P

big = P.make_senders(200_000, np.random.default_rng(12345))
Xb = np.stack([big[:, 2], P.rDC(big, 0.0)], 1); MU, SD = Xb.mean(0), Xb.std(0)
KNN = KNeighborsRegressor(50).fit((Xb - MU) / SD, P.rDC(big, 2.0))

def decode(X, y):
    mdl = make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 64), alpha=1e-3, max_iter=800,
                        early_stopping=True, random_state=0))
    return float(np.mean(cross_val_score(mdl, X, y, cv=5, scoring="r2")))

out = {}
for cond in ("no communication", "(i) new q", "(ii) new q and Sp"):
    runs = []
    for s in range(8):
        Z, th = P.run(cond, s, return_latent=True)
        R, r0, r2 = th[:, 2], P.rDC(th, 0.0), P.rDC(th, 2.0)
        exp = np.stack([R, r0], 1)
        resid = r2 - KNN.predict((exp - MU) / SD)
        runs.append({"resid_from_z": decode(Z, resid),
                     "resid_from_z_and_exp": decode(np.concatenate([Z, exp], 1), resid),
                     "resid_from_exp_only": decode(exp, resid)})
    out[cond] = runs
    summ = {k: (round(float(np.mean([r[k] for r in runs])), 3), round(float(np.std([r[k] for r in runs])), 3)) for k in runs[0]}
    print(cond, summ, flush=True)
    json.dump(out, open(sys.argv[1], "w"), indent=1)
print("DONE", flush=True)
