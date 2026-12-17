"""Pilot v5 (experiment 1): P3 with an AMORTIZED recurrent sender.

Fix for internal review Fatal-1: there is no free per-sender latent. Each episode draws a
fresh private type theta (prior B, cooperators at q0 = 0.5). The sender sees only its own
experience history at Sp = 0 and must INFER its internal state h with a GRU:
    step input = (own act, other act, own material payoff u(e), felt reward r(e) + noise).
Material payoffs: (C,C) -> R, (C,D) -> 0, (D,C) -> T, (D,D) -> 1. Felt reward
r(e) = u(e) - g * max(T - Sp, 0) * 1[e = (D,C)], so r(D|C, Sp=0) = (1-g) T.
Information about the unexperienced appraisal r(D|C, Sp=2) = T - g (T - 2) is present in
the history only jointly (through T and r0); a sender that merely tracks its experienced
appraisals (R, r0) does not need it.

Heads: reward head (h, own, other) -> felt reward of a queried Sp=0 event (self-supervised);
message head h -> m in R^2 (tanh + N(0, 0.1^2)); receiver MLP(m, q, Sp) -> sender's action.
Conditions:
  no communication        : reward loss only
  (i) new q               : reward loss + receiver loss, Sp = 0
  (ii) new q and Sp       : reward loss + receiver loss, Sp in {0, 1, 3}
  (ii) no reward loss     : receiver loss only (control asked by internal review)
Measures on held-out episodes (MLP decoder, 5-fold CV), from h:
  experienced appraisals R, r0; and the residual of r(D|C,2) beyond (R, r0);
  incremental R^2 of the residual from [h, R, r0] over [R, r0];
  ceiling: the residual decoded from the oracle observables (T, R, r0).
"""
import json, os, sys
import numpy as np
import torch, torch.nn as nn
from sklearn.neural_network import MLPRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

torch.set_num_threads(2)
Q0, L_HIST, K, SIGMA = 0.5, 16, 2, 0.1
G, T_, R_ = (0, 2), (4, 10), (0, 10)          # prior B (decorrelated)


def sample_types(n, rng):
    out = []
    while sum(len(x) for x in out) < n:
        g = rng.uniform(*G, 4 * n); T = rng.uniform(*T_, 4 * n); R = rng.uniform(*R_, 4 * n)
        coop = ~(((1 - g) * T - R) > -(1 - Q0) / Q0)
        out.append(np.stack([g, T, R], 1)[coop])
    return np.concatenate(out)[:n]


def material(th, own, other):
    T, R = th[:, 1:2], th[:, 2:3]
    return np.where(own == 1, np.where(other == 1, R, 0.0), np.where(other == 1, T, 1.0))


def felt(th, own, other, Sp=0.0):
    g, T = th[:, 0:1], th[:, 1:2]
    guilt = g * np.maximum(T - Sp, 0) * ((own == 0) & (other == 1))
    return material(th, own, other) - guilt


def history(th, rng):
    n = len(th)
    own = rng.integers(0, 2, (n, L_HIST)); other = (rng.random((n, L_HIST)) < Q0).astype(int)
    u = material(th, own, other); r = felt(th, own, other) + 0.1 * rng.standard_normal((n, L_HIST))
    x = np.stack([own, other, u / 10.0, r / 10.0], 2).astype(np.float32)
    return torch.tensor(x)


def label(th, q, Sp):
    g, T, R = th.T
    return (((1 - g) * T - R) + g * Sp > -(1 - q) / q).astype(np.float32)


def mlp(i, o, h=64):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, o))


class Sender(nn.Module):
    def __init__(self, hdim=32):
        super().__init__()
        self.gru = nn.GRU(4, hdim, batch_first=True)
        self.rew = mlp(hdim + 2, 1); self.msg = mlp(hdim, K)

    def state(self, x):
        return self.gru(x)[1][0]


def train(cond, seed, steps=5000, bs=256):
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    snd = Sender(); rcv = mlp(K + 2, 1)
    opt = torch.optim.Adam([*snd.parameters(), *rcv.parameters()], lr=2e-3)
    bce = nn.BCEWithLogitsLoss()
    use_rew = cond != "(ii) no reward loss"
    sps = {"no communication": None, "(i) new q": (0.0,), "(ii) new q and Sp": (0.0, 1.0, 3.0),
           "(ii) no reward loss": (0.0, 1.0, 3.0)}[cond]
    for _ in range(steps):
        th = sample_types(bs, rng); h = snd.state(history(th, rng)); loss = 0.0
        if use_rew:
            own = rng.integers(0, 2, (bs, 1)); other = rng.integers(0, 2, (bs, 1))
            tgt = torch.tensor(felt(th, own, other)[:, 0] / 10.0, dtype=torch.float32)
            inp = torch.cat([h, torch.tensor(np.concatenate([own, other], 1), dtype=torch.float32)], 1)
            loss = loss + ((snd.rew(inp).squeeze(1) - tgt) ** 2).mean() * 10.0
        if sps is not None:
            q = rng.uniform(0.15, 0.95, bs); Sp = rng.choice(np.array(sps), bs)
            m = torch.tanh(snd.msg(h)); m = m + SIGMA * torch.randn_like(m)
            ctx = torch.tensor(np.stack([q, Sp / 4.0], 1), dtype=torch.float32)
            loss = loss + bce(rcv(torch.cat([m, ctx], 1)).squeeze(1), torch.tensor(label(th, q, Sp)))
        opt.zero_grad(); loss.backward(); opt.step()
    return snd


def decode(X, y):
    mdl = make_pipeline(StandardScaler(), MLPRegressor(hidden_layer_sizes=(64, 64), alpha=1e-3,
                        max_iter=800, early_stopping=True, random_state=0))
    return float(np.mean(cross_val_score(mdl, X, y, cv=5, scoring="r2")))


BIG = sample_types(200_000, np.random.default_rng(12345))
_XB = np.stack([BIG[:, 2], BIG[:, 1] * (1 - BIG[:, 0])], 1); _MU, _SD = _XB.mean(0), _XB.std(0)
_KNN = KNeighborsRegressor(50).fit((_XB - _MU) / _SD, BIG[:, 1] - BIG[:, 0] * (BIG[:, 1] - 2))


@torch.no_grad()
def measure(snd, seed, n=6000):
    rng = np.random.default_rng(10_000 + seed)
    th = sample_types(n, rng); h = snd.state(history(th, rng)).numpy()
    g, T, R = th.T; r0 = T * (1 - g); r2 = T - g * (T - 2)
    exp = np.stack([R, r0], 1)
    resid = r2 - _KNN.predict((exp - _MU) / _SD)
    return {"R_from_h": decode(h, R), "r0_from_h": decode(h, r0),
            "resid_from_h": decode(h, resid),
            "resid_from_h_and_exp": decode(np.concatenate([h, exp], 1), resid),
            "resid_from_exp_only": decode(exp, resid),
            "resid_ceiling_from_T_R_r0": decode(np.stack([T, R, r0], 1), resid),
            "resid_var_share": float(resid.var() / r2.var())}


if __name__ == "__main__":
    out = {}
    for cond in ("no communication", "(i) new q", "(ii) new q and Sp", "(ii) no reward loss"):
        runs = [measure(train(cond, s), s) for s in range(6)]
        out[cond] = runs
        print(cond, {k: (round(float(np.mean([r[k] for r in runs])), 3), round(float(np.std([r[k] for r in runs])), 3))
                     for k in runs[0]}, flush=True)
        json.dump(out, open(sys.argv[1], "w"), indent=1)
    print("DONE", flush=True)
