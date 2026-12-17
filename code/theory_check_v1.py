"""Minimal check: which message is sufficient for a receiver that must predict
a sender's action in contexts it has not yet seen (theory memo v1).

Sender type: private guilt g ~ U[0,2] and private temptation T ~ U[4,6].
PD payoffs for the sender: R=3, S=0, P=1, temptation T (private).
Guilt feature x = own payoff - partner payoff when positive.
Context c = (q, Sp): partner cooperation prob q (public) and the partner's
payoff when exploited Sp (public). Sender defects iff Q_c(D) > Q_c(C).
"""
import numpy as np, json, sys
rng = np.random.default_rng(0)
N = 200_000
g = rng.uniform(0, 2, N); T = rng.uniform(4, 6, N)

def QD(q, Sp):   # anticipated felt reward of defection
    r_DC = T - g * np.maximum(T - Sp, 0)       # defect vs cooperator
    r_DD = 1.0                                 # mutual defection, no inequity
    return q * r_DC + (1 - q) * r_DD
def QC(q):       # cooperating: (3,3) or (0,T_partner) -> no advantageous inequity
    return 3 * q + 0.0 * (1 - q)
def defects(q, Sp): return QD(q, Sp) > QC(q)

q0 = 0.5                                     # training context
coop = ~defects(q0, 0.0)                     # behavioral class: cooperators at q0
print("cooperators at q0:", coop.mean().round(3))

def acc_given(msg, ctxs, nbins=400):
    """Bayes-optimal accuracy of predicting the sender's action in each context
    from a scalar or 2-D message (binned), among cooperators."""
    m = msg[coop]; out = []
    if m.ndim == 1:
        edges = np.unique(np.quantile(m, np.linspace(0, 1, nbins + 1)))
        b = np.zeros(len(m), int) if len(edges) < 2 else np.clip(np.searchsorted(edges, m, side="right") - 1, 0, len(edges) - 2)
    else:
        b = np.zeros(len(m), int)
        for j in range(m.shape[1]):
            e = np.unique(np.quantile(m[:, j], np.linspace(0, 1, 61)))
            b = b * 64 + (0 if len(e) < 2 else np.clip(np.searchsorted(e, m[:, j], side="right") - 1, 0, len(e) - 2))
    for (q, Sp) in ctxs:
        y = defects(q, Sp)[coop]
        p = np.bincount(b, weights=y, minlength=b.max() + 1) / np.maximum(np.bincount(b, minlength=b.max() + 1), 1)
        pred = p[b] > 0.5
        out.append((pred == y).mean())
    return float(np.mean(out))

ctx_q = [(q, 0.0) for q in (0.15, 0.2, 0.25, 0.3, 0.35)]          # new q, same Sp
ctx_qs = ctx_q + [(q, 2.0) for q in (0.15, 0.2, 0.25, 0.3, 0.35)]  # also new Sp
msgs = {
    "none (behavior only)": np.zeros(N),
    "experienced felt reward at q0 (mean)": np.full(N, 3 * q0),       # cooperators: same for all types
    "intent at q0, deterministic": defects(q0, 0.0).astype(float),
    "intent at q0, softmax logit (beta=1)": QC(q0) - QD(q0, 0.0),
    "preference g": g,
    "private temptation T": T,
    "Q_q0(D) (anticipated appraisal, avoided action)": QD(q0, 0.0),
    "event appraisal r(D|partner C, Sp=0)": T - g * T,
    "two event appraisals (Sp=0, Sp=2)": np.stack([T - g * T, T - g * (T - 2)], 1),
    "full type (g, T)": np.stack([g, T], 1),
}
res = {}
for k, m in msgs.items():
    res[k] = {"new q only": round(acc_given(m, ctx_q), 3), "new q and new Sp": round(acc_given(m, ctx_qs), 3)}
    print(f"{k:50s} {res[k]['new q only']:.3f}  {res[k]['new q and new Sp']:.3f}")

# invariance test: types with equal event appraisal but different g
s = T - g * T
sel = coop & (np.abs(s - np.median(s[coop])) < 0.01)
print("equal-appraisal slice: g range", g[sel].min().round(2), g[sel].max().round(2),
      "| defect rate at q=0.2 varies?", np.unique(defects(0.2, 0.0)[sel]))
json.dump(res, open(sys.argv[1] if len(sys.argv) > 1 else "results/theory_check_v1.json", "w"), indent=1, ensure_ascii=False)
