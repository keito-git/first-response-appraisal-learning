"""Pilot v9: receiver goals G1/G2/G3 in a game where the decision-relevant appraisal
directions differ from any preference parameter (see theory memo v3 section 11 for the
pre-registered predictions V1-V5).
theta = (g, T, R, T*); a = (1-g)T - R (old event), a* = T* - 4g - R (new event).
Old family: defect iff a > -(1-q)/q. New family: defect iff a* > -(1-q)/q.
Sender: MLP(theta std) -> m in R^2, batch-standardized, + N(0, 0.1^2). No tanh."""
import json, sys
import numpy as np
import torch, torch.nn as nn
from scipy.spatial import cKDTree
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsRegressor
torch.set_num_threads(2)
Q0, XSTAR, SIGMA = 0.5, 4.0, 0.1


def sample(n, rng):
    out = []
    while sum(len(x) for x in out) < n:
        g = rng.uniform(0, 2, 4 * n); T = rng.uniform(4, 10, 4 * n)
        R = rng.uniform(0, 10, 4 * n); Ts = rng.uniform(4, 10, 4 * n)
        coop = ~(((1 - g) * T - R) > -(1 - Q0) / Q0)
        out.append(np.stack([g, T, R, Ts], 1)[coop])
    return np.concatenate(out)[:n]


def coords(th):
    g, T, R, Ts = th.T
    return (1 - g) * T - R, Ts - XSTAR * g - R


def mlp(i, o, h=64):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, o))


class Std(nn.Module):
    def forward(self, m):
        return (m - m.mean(0)) / (m.std(0) + 1e-6)


def train(goal, seed, steps=5000, bs=1024):
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    ref = sample(20000, rng); mu, sd = ref.mean(0), ref.std(0)
    snd = nn.Sequential(mlp(4, 2), Std())
    nin = 2 + (2 if goal != "G3" else 0)
    rcv = mlp(nin, 1 if goal != "G3" else 2)
    opt = torch.optim.Adam([*snd.parameters(), *rcv.parameters()], lr=2e-3)
    asd = np.array([coords(ref)[0].std(), coords(ref)[1].std()])
    for _ in range(steps):
        th = sample(bs, rng); a, a2 = coords(th)
        m = snd(torch.tensor((th - mu) / sd, dtype=torch.float32)); m = m + SIGMA * torch.randn_like(m)
        if goal == "G3":
            tgt = torch.tensor(np.stack([a / asd[0], a2 / asd[1]], 1), dtype=torch.float32)
            loss = (rcv(m) - tgt).pow(2).mean()
        else:
            q = rng.uniform(0.15, 0.95, bs)
            fam = np.zeros(bs) if goal == "G1" else rng.integers(0, 2, bs).astype(float)
            y = np.where(fam == 0, a, a2) > -(1 - q) / q
            ctx = torch.tensor(np.stack([q, fam], 1), dtype=torch.float32)
            loss = nn.functional.binary_cross_entropy_with_logits(
                rcv(torch.cat([m, ctx], 1)).squeeze(1), torch.tensor(y, dtype=torch.float32))
        opt.zero_grad(); loss.backward(); opt.step()
    snd.eval()
    return snd, mu, sd


def knn_r2(X, y):
    X = (X - X.mean(0)) / X.std(0); n = len(X) // 2
    return float(KNeighborsRegressor(30).fit(X[:n], y[:n]).score(X[n:], y[n:]))


def lin_r2(X, M):
    return float(np.mean([LinearRegression().fit(X, M[:, j]).score(X, M[:, j]) for j in range(M.shape[1])]))


def spread(M, a, a2):
    Mz = (M - M.mean(0)) / M.std(0); res = []
    for v in (a, a2):
        ws = []
        for q in (0.2, 0.3, 0.45, 0.6, 0.75, 0.9):
            y = v > -(1 - q) / q
            if 0.05 < y.mean() < 0.95:
                w = LogisticRegression(C=1e4, max_iter=5000).fit(Mz, y).coef_[0]; ws.append(w / np.linalg.norm(w))
        if len(ws) >= 2:
            res.append(max(np.degrees(np.arccos(np.clip(abs(ws[i] @ ws[j]), 0, 1)))
                           for i in range(len(ws)) for j in range(i + 1, len(ws))))
    return float(np.mean(res))


@torch.no_grad()
def measure(snd, mu, sd, seed):
    rng = np.random.default_rng(1000 + seed); th = sample(20000, rng); a, a2 = coords(th)
    M = snd(torch.tensor((th - mu) / sd, dtype=torch.float32)).numpy()
    A = np.stack([a, a2], 1); g = th[:, 0]
    n = len(a) // 2
    rg = g - KNeighborsRegressor(30).fit(A[:n], g[:n]).predict(A)          # g beyond (a, a*)
    ra2 = a2 - KNeighborsRegressor(30).fit(a[:n, None], a2[:n]).predict(a[:, None])  # a* beyond a
    Az = (A - A.mean(0)) / A.std(0)
    inv = float(1 - KNeighborsRegressor(20).fit(Az[:n], M[:n]).score(Az[n:], M[n:]))
    return {"unexplained_by_appraisals_knn": inv,
            "g_beyond_appraisals_knnR2": knn_r2(M[n:], rg[n:]),
            "astar_beyond_a_knnR2": knn_r2(M, ra2),
            "linR2_from_appraisals": lin_r2(A, M),
            "linR2_from_type": lin_r2(th, M),
            "parallel_spread_deg": spread(M, a, a2)}


if __name__ == "__main__":
    rng = np.random.default_rng(0); th = sample(200000, rng); a, a2 = coords(th)
    print("corr(a, a*) among cooperators", round(float(np.corrcoef(a, a2)[0, 1]), 3), flush=True)
    out = {}
    for goal in ("G1", "G2", "G3"):
        runs = []
        for s in range(5):
            snd, mu, sd = train(goal, s); runs.append(measure(snd, mu, sd, s))
        out[goal] = runs
        print(goal, {k: (round(float(np.mean([r[k] for r in runs])), 3), round(float(np.std([r[k] for r in runs])), 3)) for k in runs[0]}, flush=True)
        json.dump(out, open(sys.argv[1], "w"), indent=1)
    print("DONE", flush=True)
