"""Sufficiency check without binning: a message is sufficient for the receiver's
predictions iff types with (nearly) the same message take the same action in every
evaluation context. We pair each cooperator with its nearest neighbour in
standardized message space and report the fraction of pairs whose actions differ
in at least one context (small residual = boundary effects of the finite sample)."""
import numpy as np, json, sys
from scipy.spatial import cKDTree
rng = np.random.default_rng(1)
N = 400_000
g = rng.uniform(0, 2, N); T = rng.uniform(4, 8, N); R = rng.uniform(2, 4, N)
def rDC(Sp): return T - g * np.maximum(T - Sp, 0)
def QD(q, Sp=0.0): return q * rDC(Sp) + (1 - q)
def QC(q): return q * R
def defects(q, Sp=0.0): return QD(q, Sp) > QC(q)
q0 = 0.5; coop = ~defects(q0)
C1 = [(q, 0.0) for q in (0.2, 0.3, 0.7, 0.8, 0.9)]
C2 = C1 + [(q, 2.0) for q in (0.2, 0.3, 0.7, 0.8, 0.9)]
def disagree(msg, ctxs):
    m = msg[coop]; m = m.reshape(len(m), -1)
    sd = m.std(0); sd[sd == 0] = 1; m = m / sd
    if np.all(m.std(0) == 0):           # constant message: compare random pairs
        j = rng.permutation(len(m))
    else:
        m = m + 1e-9 * rng.standard_normal(m.shape)
        _, idx = cKDTree(m).query(m, k=2); j = idx[:, 1]
    A = np.stack([defects(q, Sp)[coop] for q, Sp in ctxs], 1)
    return float((A != A[j]).any(1).mean())
M = {
 "behavior only / experienced appraisals": np.zeros(N),
 "preference g": g,
 "intent at q0 (logit Q(C)-Q(D))": QC(q0) - QD(q0),
 "anticipated appraisal of avoided action Q_q0(D)": QD(q0),
 "anticipated appraisals of both actions": np.stack([QC(q0), QD(q0)], 1),
 "event appraisals r(D|C,Sp=0), r(C|C)": np.stack([rDC(0.0), R], 1),
 "event appraisals + r(D|C,Sp=2)": np.stack([rDC(0.0), rDC(2.0), R], 1),
 "full type (g,T,R)": np.stack([g, T, R], 1),
}
res = {}
print(f"{'message':52s} new q   new q+Sp")
for k, m in M.items():
    a, b = disagree(m, C1), disagree(m, C2); res[k] = {"new_q": round(a, 4), "new_q_and_new_Sp": round(b, 4)}
    print(f"{k:52s} {a:.4f}  {b:.4f}")
json.dump(res, open(sys.argv[1], "w"), indent=1, ensure_ascii=False)
