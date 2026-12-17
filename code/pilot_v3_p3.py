"""Pilot v3 (prediction P3): does a social demand create an internal representation of
an UNEXPERIENCED event appraisal in the sender?

The sender does not see its type theta. Each sender i has a latent z_i (auto-decoder
embedding) that is learned from
  (1) its own experienced rewards: events (own act, other act) at Sp = 0 only,
      with reward r_theta(e) (exploration covers all four events), and
  (2) optionally, the receiver's prediction loss through a message head m = h(z_i).
Conditions:  "no communication" (reward model only),
             "(i) receiver predicts new q"         (Sp = 0 contexts),
             "(ii) receiver predicts new q and Sp" (Sp in {0, 1, 3}).
Measure: linear decodability (held-out R^2) from z_i of
  - experienced appraisals R, r(D|C, Sp=0) (always needed),
  - g, and the unexperienced appraisal r(D|C, Sp=2) beyond r(D|C, 0) (needed only in (ii)).
An L2 penalty on z_i keeps only what some loss requires.
"""
import json, sys
import numpy as np
import torch, torch.nn as nn
from sklearn.linear_model import RidgeCV
from sklearn.model_selection import cross_val_score
from sklearn.neighbors import KNeighborsRegressor

torch.set_num_threads(2)
Q0 = 0.5


def make_senders(n, rng):
    out = []
    while sum(len(x) for x in out) < n:
        g = rng.uniform(0, 2, 4 * n); T = rng.uniform(4, 8, 4 * n); R = rng.uniform(2, 4, 4 * n)
        coop = ~(((1 - g) * T - R) > -(1 - Q0) / Q0)
        out.append(np.stack([g, T, R], 1)[coop])
    return np.concatenate(out)[:n]


def rDC(th, Sp):
    g, T = th[:, 0], th[:, 1]
    return T - g * np.maximum(T - Sp, 0)


def event_reward(th, own, other):
    """own/other: 1 = cooperate, 0 = defect; Sp = 0 (the only experienced setting)."""
    R = th[:, 2]
    return np.where(own == 1, np.where(other == 1, R, 0.0), np.where(other == 1, rDC(th, 0.0), 1.0))


def label(th, q, Sp):
    g, T, R = th[:, 0], th[:, 1], th[:, 2]
    return (((1 - g) * T - R) + g * Sp > -(1 - q) / q).astype(np.float32)


def mlp(i, o, h=64):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, o))


def run(condition, seed, n_senders=4000, d=6, k=2, steps=6000, sigma=0.1, l2z=1e-3, return_latent=False):
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    th = make_senders(n_senders, rng)
    Z = nn.Parameter(0.1 * torch.randn(n_senders, d))
    rew_head = mlp(d + 2, 1); msg_head = mlp(d, k); recv = mlp(k + 2, 1)
    opt = torch.optim.Adam([Z, *rew_head.parameters(), *msg_head.parameters(), *recv.parameters()], lr=2e-3)
    bce = nn.BCEWithLogitsLoss()
    sps = {"no communication": None, "(i) new q": (0.0,), "(ii) new q and Sp": (0.0, 1.0, 3.0)}[condition]
    for _ in range(steps):
        idx = rng.integers(0, n_senders, 512); z = Z[idx]
        own = rng.integers(0, 2, 512); other = rng.integers(0, 2, 512)
        r = torch.tensor(event_reward(th[idx], own, other), dtype=torch.float32)
        x = torch.cat([z, torch.tensor(np.stack([own, other], 1), dtype=torch.float32)], 1)
        loss = ((rew_head(x).squeeze(1) - r) ** 2).mean() + l2z * (z ** 2).sum(1).mean()
        if sps is not None:
            q = rng.uniform(0.15, 0.95, 512); Sp = rng.choice(np.array(sps), 512)
            m = torch.tanh(msg_head(z)); m = m + sigma * torch.randn_like(m)
            inp = torch.cat([m, torch.tensor(np.stack([q, Sp / 4.0], 1), dtype=torch.float32)], 1)
            loss = loss + bce(recv(inp).squeeze(1), torch.tensor(label(th[idx], q, Sp)))
        opt.zero_grad(); loss.backward(); opt.step()
    Zn = Z.detach().numpy()
    if return_latent:
        return Zn, th
    g, T, R = th.T
    r0, r2 = rDC(th, 0.0), rDC(th, 2.0)
    # part of the unexperienced appraisal NOT predictable from the experienced appraisals
    # (R, r0): residual from a kNN regression fitted on a large independent sample.
    big = make_senders(200_000, np.random.default_rng(12345))
    Xb = np.stack([big[:, 2], rDC(big, 0.0)], 1); mu, sd = Xb.mean(0), Xb.std(0)
    knn = KNeighborsRegressor(50).fit((Xb - mu) / sd, rDC(big, 2.0))
    resid = r2 - knn.predict((np.stack([R, r0], 1) - mu) / sd)
    targets = {"R (experienced)": R, "r(D|C,Sp=0) (experienced)": r0,
               "r(D|C,Sp=2) (unexperienced, raw)": r2,
               "unexperienced beyond experienced (residual)": resid,
               "resid_var_share": None}
    share = float(resid.var() / r2.var())
    cv = lambda y: float(np.mean(cross_val_score(RidgeCV(alphas=np.logspace(-4, 2, 13)), Zn, y, cv=5, scoring="r2")))
    out = {name: cv(y) for name, y in targets.items() if y is not None}
    out["resid_var_share"] = share
    return out


if __name__ == "__main__":
    out = {}
    for cond in ("no communication", "(i) new q", "(ii) new q and Sp"):
        runs = [run(cond, s) for s in range(5)]
        out[cond] = runs
        print(cond, {kk: round(float(np.mean([r[kk] for r in runs])), 3) for kk in runs[0]},
              "sd(resid)", round(float(np.std([r["unexperienced beyond experienced (residual)"] for r in runs])), 3), flush=True)
    json.dump(out, open(sys.argv[1], "w"), indent=1)
    print("DONE", flush=True)
