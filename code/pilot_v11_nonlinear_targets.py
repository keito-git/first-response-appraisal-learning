"""Pilot v11: separate the loss shape from the target shape (pre-registered X1-X4 in
theory memo v3 section 17). Prior C, sigma 0.1, Std sender, as in v10.
N1: target q*a + (1-q)*a*, absolute-error loss.
N2: target q*max(a,a*) + (1-q)*min(a,a*), squared loss.
N3: target min(a,a*) only (no q), squared loss.
Metrics: linear R^2 = MIN over message components, fit on one half, scored on the other."""
import json, os, sys
import numpy as np
import torch, torch.nn as nn
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import pilot_v10_compensation as W  # sets V.sample = prior C
V = W.V
torch.set_num_threads(2)


def target(a, a2, q, cond):
    if cond == "N1":
        return q * a + (1 - q) * a2
    if cond == "N2":
        return q * np.maximum(a, a2) + (1 - q) * np.minimum(a, a2)
    return np.minimum(a, a2)


def train(cond, seed, steps=5000, bs=1024):
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    ref = V.sample(20000, rng); mu, sd = ref.mean(0), ref.std(0)
    a_r, a2_r = V.coords(ref)
    tsd = float(np.std(target(a_r, a2_r, np.full(len(a_r), 0.5), cond)))
    snd = nn.Sequential(V.mlp(4, 2), V.Std()); rcv = V.mlp(2 if cond == "N3" else 3, 1)
    opt = torch.optim.Adam([*snd.parameters(), *rcv.parameters()], lr=2e-3)
    for _ in range(steps):
        th = V.sample(bs, rng); a, a2 = V.coords(th); q = rng.uniform(0.0, 1.0, bs)
        E = torch.tensor(target(a, a2, q, cond) / tsd, dtype=torch.float32)
        m = snd(torch.tensor((th - mu) / sd, dtype=torch.float32)); m = m + V.SIGMA * torch.randn_like(m)
        inp = m if cond == "N3" else torch.cat([m, torch.tensor(q[:, None], dtype=torch.float32)], 1)
        err = rcv(inp).squeeze(1) - E
        loss = err.abs().mean() if cond == "N1" else err.pow(2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    snd.eval()
    return snd, mu, sd


def lin_r2_min_heldout(X, M):
    n = len(X) // 2
    return float(min(LinearRegression().fit(X[:n], M[:n, j]).score(X[n:], M[n:, j]) for j in range(M.shape[1])))


def knn_r2(X, y, tr, te):
    X = (X - X[tr].mean(0)) / X[tr].std(0)
    return float(KNeighborsRegressor(30).fit(X[tr], y[tr]).score(X[te], y[te]))


@torch.no_grad()
def measure(snd, mu, sd, seed):
    rng = np.random.default_rng(1000 + seed); th = V.sample(30000, rng); a, a2 = V.coords(th)
    M = snd(torch.tensor((th - mu) / sd, dtype=torch.float32)).numpy()
    A = np.stack([a, a2], 1); g = th[:, 0]; lo, hi = np.minimum(a, a2), np.maximum(a, a2)
    k = len(a) // 3; s0, s1, s2 = slice(0, k), slice(k, 2 * k), slice(2 * k, 3 * k)
    # residuals fitted on third 0, probe trained on third 1, scored on third 2
    rg = g - KNeighborsRegressor(30).fit(A[s0], g[s0]).predict(A)
    rhi = hi - KNeighborsRegressor(30).fit(lo[s0, None], hi[s0]).predict(lo[:, None])
    return {"linR2min_from_appraisals": lin_r2_min_heldout(A[k:], M[k:]),
            "linR2min_from_type": lin_r2_min_heldout(th[k:], M[k:]),
            "g_beyond_appraisals_knnR2": knn_r2(M, rg, s1, s2),
            "max_beyond_min_knnR2": knn_r2(M, rhi, s1, s2),
            "min_from_msg_knnR2": knn_r2(M, lo, s1, s2)}


if __name__ == "__main__":
    out = {}
    nseeds = int(sys.argv[2]) if len(sys.argv) > 2 else 10
    for cond in ("N1", "N2", "N3"):
        runs = []
        for s in range(nseeds):
            snd, mu, sd = train(cond, s); runs.append(measure(snd, mu, sd, s))
            out[cond] = runs; json.dump(out, open(sys.argv[1], "w"), indent=1)
        print(cond, {k: (round(float(np.median([r[k] for r in runs])), 3),
                         [round(r[k], 3) for r in runs]) for k in runs[0]}, flush=True)
    print("DONE", flush=True)
