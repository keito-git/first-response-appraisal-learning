"""Pilot v1: does a learned sender-receiver code take the appraisal geometry?

Game (as theory_check_v3/v4): private type theta = (g, T, R). In public context (q, Sp)
the sender defects iff a + b*Sp > -(1-q)/q, with a = (1-g)T - R, b = g.
Only cooperators at the training context q0 = 0.5 are used (behaviour is pooled).

Part 1 - fixed codes, learned MLP receiver: which code generalizes to held-out Sp?
Part 2 - learned code: sender MLP(theta) -> noisy message m in R^k, trained jointly with
         an MLP receiver(m, q, Sp) that predicts the sender's action. No emotion labels.
         Regime (i): training contexts vary q only (Sp = 0).
         Regime (ii): training contexts vary q and Sp in {0, 1, 3}.
         Measured: held-out accuracy (Sp = 2 interpolation, Sp = 4 extrapolation),
         linear decodability of (a, b) and of (g, T, R) from m, the part of m not
         explained by (a, b) (invariance), and per-context linear readout accuracy.
"""
import json, sys
import numpy as np
import torch, torch.nn as nn
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsRegressor

torch.set_num_threads(2)
Q0, SP_TRAIN_II, SP_TEST = 0.5, (0.0, 1.0, 3.0), (2.0, 4.0)


# Type prior. "A" = original (Corr(a,b) = -0.94 among cooperators);
# "B" = decorrelated (Corr(a,b) = -0.69). Select with set_prior("B").
PRIORS = {"A": ((0, 2), (4, 8), (2, 4)), "B": ((0, 2), (4, 10), (0, 10))}
PRIOR = "A"


def set_prior(name):
    global PRIOR
    PRIOR = name


def sample_types(n, rng):
    (gl, gh), (tl, th_), (rl, rh) = PRIORS[PRIOR]
    out = []
    while sum(len(x) for x in out) < n:
        g = rng.uniform(gl, gh, 4 * n); T = rng.uniform(tl, th_, 4 * n); R = rng.uniform(rl, rh, 4 * n)
        a = (1 - g) * T - R
        coop = ~(a > -(1 - Q0) / Q0)
        out.append(np.stack([g, T, R], 1)[coop])
    return np.concatenate(out)[:n]


def ab(th):
    g, T, R = th[:, 0], th[:, 1], th[:, 2]
    return (1 - g) * T - R, g


def label(th, q, Sp):
    a, b = ab(th)
    return (a + b * Sp > -(1 - q) / q).astype(np.float32)


def contexts(n, rng, sps):
    return rng.uniform(0.15, 0.95, n), rng.choice(np.array(sps), n)


def mlp(i, o, h=64):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, o))


class Receiver(nn.Module):
    def __init__(self, k):
        super().__init__(); self.f = mlp(k + 2, 1)

    def forward(self, m, q, Sp):
        return self.f(torch.cat([m, q[:, None], Sp[:, None] / 4.0], 1)).squeeze(1)


def standardize_fit(x):
    mu, sd = x.mean(0), x.std(0) + 1e-8
    return lambda z: (z - mu) / sd


def train(code_fn, k, sps, seed, steps=4000, learn_sender=False, sigma=0.1):
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    thn = standardize_fit(sample_types(20000, rng))
    sender = mlp(3, k) if learn_sender else None
    recv = Receiver(k)
    params = list(recv.parameters()) + (list(sender.parameters()) if sender else [])
    opt = torch.optim.Adam(params, lr=2e-3); bce = nn.BCEWithLogitsLoss()
    def encode(th):
        if sender is None:
            return torch.tensor(code_fn(th), dtype=torch.float32)
        return torch.tanh(sender(torch.tensor(thn(th), dtype=torch.float32)))
    for _ in range(steps):
        th = sample_types(1024, rng); q, Sp = contexts(1024, rng, sps)
        m = encode(th); m = m + sigma * torch.randn_like(m)
        y = torch.tensor(label(th, q, Sp))
        loss = bce(recv(m, torch.tensor(q, dtype=torch.float32), torch.tensor(Sp, dtype=torch.float32)), y)
        opt.zero_grad(); loss.backward(); opt.step()
    return encode, recv, rng


@torch.no_grad()
def evaluate(encode, recv, rng, sps_eval):
    th = sample_types(20000, rng); m = encode(th)
    m_noisy = m + 0.1 * torch.randn_like(m)
    res = {}
    for Sp in sps_eval:
        q = rng.uniform(0.15, 0.95, len(th))
        p = recv(m_noisy, torch.tensor(q, dtype=torch.float32), torch.full((len(th),), Sp))
        res[f"acc_Sp={Sp}"] = float(((p > 0).numpy() == label(th, q, Sp).astype(bool)).mean())
    return th, m.numpy(), res


def geometry(th, m):
    a, b = ab(th); AB = np.stack([a, b], 1)
    r2 = lambda X, Y: float(LinearRegression().fit(X, Y).score(X, Y))
    out = {"linR2_m_from_ab": r2(AB, m), "linR2_m_from_gTR": r2(th, m),
           "linR2_a_from_m": r2(m, a), "linR2_b_from_m": r2(m, b),
           "linR2_g_from_m": r2(m, th[:, 0]), "linR2_T_from_m": r2(m, th[:, 1]),
           "linR2_R_from_m": r2(m, th[:, 2])}
    # invariance: share of m's variance NOT explained by (a,b) (nonparametric, kNN, held-out half)
    n = len(m) // 2; ABz = (AB - AB.mean(0)) / AB.std(0)
    knn = KNeighborsRegressor(20).fit(ABz[:n], m[:n])
    out["unexplained_by_ab_knn"] = float(1 - knn.score(ABz[n:], m[n:]))
    # per-context linear readout of the action from m (appraisal geometry => ~1 everywhere)
    accs = []
    for q in (0.2, 0.4, 0.7, 0.9):
        for Sp in (0.0, 1.0, 2.0, 3.0, 4.0):
            y = label(th, q, Sp)
            if 0.02 < y.mean() < 0.98:
                accs.append(LogisticRegression(C=1e4, max_iter=3000).fit(m, y).score(m, y))
    out["linear_readout_min"] = float(np.min(accs)); out["linear_readout_mean"] = float(np.mean(accs))
    return out


def main(outpath):
    seeds = (0, 1, 2); results = {"part1_fixed_codes": {}, "part2_learned": {}}
    sp_eval = (0.0,) + SP_TRAIN_II[1:] + SP_TEST
    fixed = {
        "appraisal (a, b)": lambda th: np.stack(ab(th), 1),
        "type code (g, T, R)": lambda th: th.copy(),
        "nonlinear recoding (a+3b^2, exp b)": lambda th: np.stack([ab(th)[0] + 3 * ab(th)[1] ** 2, np.exp(ab(th)[1])], 1),
    }
    for name, fn in fixed.items():
        rng0 = np.random.default_rng(99); sf = standardize_fit(fn(sample_types(20000, rng0)))
        code = lambda th, fn=fn, sf=sf: sf(fn(th))
        k = code(sample_types(10, rng0)).shape[1]
        runs = []
        for s in seeds:
            enc, rec, rng = train(code, k, SP_TRAIN_II, s)
            runs.append(evaluate(enc, rec, rng, sp_eval)[2])
        results["part1_fixed_codes"][name] = runs
        print("P1", name, {kk: round(np.mean([r[kk] for r in runs]), 4) for kk in runs[0]}, flush=True)
    for regime, sps in (("(i) q only", (0.0,)), ("(ii) q and Sp", SP_TRAIN_II)):
        for k in (1, 2):
            runs = []
            for s in seeds:
                enc, rec, rng = train(None, k, sps, s, learn_sender=True)
                th, m, acc = evaluate(enc, rec, rng, sp_eval)
                runs.append({**acc, **geometry(th, m)})
            key = f"{regime} k={k}"; results["part2_learned"][key] = runs
            print("P2", key, {kk: round(float(np.mean([r[kk] for r in runs])), 4) for kk in runs[0]}, flush=True)
    json.dump(results, open(outpath, "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
