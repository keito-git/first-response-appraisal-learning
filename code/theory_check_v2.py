"""Theory memo v1, numerical check v2.
Sender type (private): guilt g ~ U[0,2], temptation T ~ U[4,8], mutual-cooperation reward R ~ U[2,4].
Public: sucker 0, mutual defection P=1, partner cooperation prob q, partner's payoff when exploited Sp.
Felt reward r = u - g * max(u - u_partner, 0). Sender defects in context (q,Sp) iff Q(D) > Q(C).
Receiver sees only cooperators at q0=0.5 (behavior pooled) plus one message, and must
predict the sender's action in new contexts. Accuracy of the Bayes-optimal predictor (binned).
"""
import numpy as np, json, sys
rng = np.random.default_rng(0)
N = 400_000
g = rng.uniform(0, 2, N); T = rng.uniform(4, 8, N); R = rng.uniform(2, 4, N)
def rDC(Sp): return T - g * np.maximum(T - Sp, 0)
def QD(q, Sp=0.0): return q * rDC(Sp) + (1 - q) * 1.0
def QC(q): return q * R + (1 - q) * 0.0
def defects(q, Sp=0.0): return QD(q, Sp) > QC(q)
q0 = 0.5
coop = ~defects(q0)

def bins(m, k):
    e = np.unique(np.quantile(m, np.linspace(0, 1, k + 1)))
    return np.zeros(len(m), int) if len(e) < 2 else np.clip(np.searchsorted(e, m, side="right") - 1, 0, len(e) - 2)
def acc(msg, ctxs):
    m = msg[coop]
    if m.ndim == 1: b = bins(m, 400)
    else:
        k = {2: 60, 3: 25}[m.shape[1]]; b = np.zeros(len(m), int)
        for j in range(m.shape[1]): b = b * (k + 1) + bins(m[:, j], k)
    out = []
    for q, Sp in ctxs:
        y = defects(q, Sp)[coop]
        cnt = np.bincount(b); p = np.bincount(b, weights=y) / np.maximum(cnt, 1)
        out.append(((p[b] > 0.5) == y).mean())
    return float(np.mean(out))

C1 = [(q, 0.0) for q in (0.2, 0.3, 0.7, 0.8, 0.9)]
C2 = C1 + [(q, 2.0) for q in (0.2, 0.3, 0.7, 0.8, 0.9)]
M = {
 "behavior only / experienced appraisals of cooperators": np.zeros(N),
 "intent at q0 (deterministic action)": defects(q0).astype(float),
 "intent at q0 (softmax logit Q(C)-Q(D))": QC(q0) - QD(q0),
 "preference g": g,
 "anticipated appraisal of avoided action Q_q0(D)": QD(q0),
 "anticipated appraisals of both actions (Q_q0(C), Q_q0(D))": np.stack([QC(q0), QD(q0)], 1),
 "event appraisals r(D|C,Sp=0), r(C|C)": np.stack([rDC(0.0), R], 1),
 "event appraisals r(D|C,Sp=0), r(D|C,Sp=2), r(C|C)": np.stack([rDC(0.0), rDC(2.0), R], 1),
 "full type (g, T, R)": np.stack([g, T, R], 1),
}
print(f"cooperators at q0: {coop.mean():.3f}; chance-level (majority) shown by 'behavior only'")
res = {}
for k, m in M.items():
    a1, a2 = acc(m, C1), acc(m, C2); res[k] = {"new_q": round(a1, 3), "new_q_and_new_Sp": round(a2, 3)}
    print(f"{k:58s} {a1:.3f}  {a2:.3f}")
json.dump(res, open(sys.argv[1], "w"), indent=1, ensure_ascii=False)
