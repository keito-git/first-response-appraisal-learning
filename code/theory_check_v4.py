"""Theory check v4 (same game as v3).

Private part of the defect-vs-cooperate comparison in context (q, Sp):
    defect  <=>  a + b*Sp  >  -(1-q)/q,   with  a = (1-g)T - R,  b = g.
So the decision-relevant private subspace is 2-D with coordinates (a, b).

(B) Format test. Several messages carry the same information (bijections of (a, b),
    or a superset), but differ in geometry. For each evaluation context we fit a
    *linear* classifier from message to action. A message in appraisal geometry
    (affine in event appraisals) gives flat boundaries in every context; a preference/
    type code (g, T, R) or a nonlinear recoding does not.
(C) One-dimensional channel. For a 1-D message m = cos(phi) a~ + sin(phi) b~
    (standardized), the Bayes accuracy averaged over the receiver's context set;
    the best phi depends on which contexts the receiver must predict.
"""
import json, sys
import numpy as np
from sklearn.linear_model import LogisticRegression

rng = np.random.default_rng(4)
N = 60_000
g = rng.uniform(0, 2, N); T = rng.uniform(4, 8, N); R = rng.uniform(2, 4, N)


def rDC(Sp):
    return T - g * np.maximum(T - Sp, 0)


def defects(q, Sp=0.0):
    return q * rDC(Sp) + (1 - q) > q * R


coop = ~defects(0.5)
a = ((1 - g) * T - R)[coop]; b = g[coop]
qs = (0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9)
ctx_new_q = [(q, 0.0) for q in qs]
ctx_new_ev = [(q, Sp) for q in qs for Sp in (1.0, 2.0, 3.0)]


def act(q, Sp):
    return defects(q, Sp)[coop]


# ---------------- (B) linear decodability per context ----------------
R_c, T_c, g_c = R[coop], T[coop], g[coop]
msgs = {
    "relative event appraisals (rDC(0)-R, rDC(2)-R)": np.stack([a, a + 2 * b], 1),
    "event appraisals (rDC(0), rDC(2), R)": np.stack([rDC(0.0)[coop], rDC(2.0)[coop], R_c], 1),
    "nonlinear recoding (a + 3 b^2, exp(b))": np.stack([a + 3 * b ** 2, np.exp(b)], 1),
    "preference/type code (g, T, R)": np.stack([g_c, T_c, R_c], 1),
    "intent at q0 only (1-D)": a[:, None],
}


def linear_acc(X, y):
    X = (X - X.mean(0)) / X.std(0)
    if y.mean() in (0.0, 1.0):
        return 1.0
    clf = LogisticRegression(C=1e4, max_iter=2000).fit(X, y)
    return float(clf.score(X, y))


resB = {}
print("(B) linear-readout accuracy (min / mean over contexts)")
for k, X in msgs.items():
    accs = {f"q={q},Sp={Sp}": linear_acc(X, act(q, Sp)) for q, Sp in ctx_new_q + ctx_new_ev}
    v = np.array(list(accs.values()))
    resB[k] = {"min": round(float(v.min()), 4), "mean": round(float(v.mean()), 4), "per_context": accs}
    print(f"  {k:52s} {v.min():.4f} / {v.mean():.4f}")

# ---------------- (C) best 1-D projection ----------------
za = (a - a.mean()) / a.std(); zb = (b - b.mean()) / b.std()


def bayes_acc_1d(m, y, bins=200):
    edges = np.quantile(m, np.linspace(0, 1, bins + 1)); edges[-1] += 1e-9
    k = np.clip(np.searchsorted(edges, m, side="right") - 1, 0, bins - 1)
    p = np.bincount(k, y, bins) / np.maximum(np.bincount(k, minlength=bins), 1)
    return float(np.mean(np.where(p[k] >= 0.5, y, 1 - y)))


phis = np.linspace(0, np.pi, 73)
sets = {
    "new q only (Sp=0)": ctx_new_q,
    "new q + new event (Sp in 0..3)": ctx_new_q + ctx_new_ev,
    "new event only (Sp in 1..3)": ctx_new_ev,
}
resC = {}
print("(C) best 1-D projection angle (0 deg = a = intent direction, 90 deg = g)")
for name, cs in sets.items():
    accs = []
    for ph in phis:
        m = np.cos(ph) * za + np.sin(ph) * zb
        accs.append(np.mean([bayes_acc_1d(m, act(q, Sp).astype(float)) for q, Sp in cs]))
    accs = np.array(accs); i = int(accs.argmax())
    two_d = None
    resC[name] = {"best_phi_deg": round(float(np.degrees(phis[i])), 1),
                  "best_acc": round(float(accs[i]), 4),
                  "acc_intent_phi0": round(float(accs[0]), 4),
                  "acc_g_phi90": round(float(accs[36]), 4),
                  "curve": [round(float(x), 4) for x in accs]}
    print(f"  {name:34s} best phi={np.degrees(phis[i]):5.1f}  acc={accs[i]:.4f}  "
          f"intent={accs[0]:.4f}  g={accs[36]:.4f}")

json.dump({"B_linear_readout": resB, "C_one_dim_channel": resC,
           "N": N, "n_cooperators": int(coop.sum())},
          open(sys.argv[1], "w"), indent=1, ensure_ascii=False)
