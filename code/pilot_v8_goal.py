"""Pilot v8 (Proposition C): the receiver's goal shapes the geometry of a noisy signal.
1-D: the sender's decision-relevant appraisal x is the input; it sends m = f(x),
normalized to unit power over the batch, through AWGN (sigma = 0.3). Receivers:
  'estimate'   : estimate x (MSE)                      -> predicted affine (C1)
  'threshold1' : predict 1[x > 0] (BCE)                 -> step-like (C2)
  'threshold5' : predict 1[x > t], t in {-1,-.5,0,.5,1} -> in between (C3)
Sources: x ~ N(0,1) and x ~ U[-sqrt3, sqrt3] (C4). 5 seeds each.
Measures: linear R^2 of m on x; slope concentration = mean |f'| on |x|<0.3 divided by
mean |f'| on |x|>1."""
import json, sys
import numpy as np
import torch, torch.nn as nn
torch.set_num_threads(2)
SIGMA = 0.3
TH5 = torch.tensor([-1.0, -0.5, 0.0, 0.5, 1.0])


def mlp(i, o, h=64):
    return nn.Sequential(nn.Linear(i, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, o))


def src(n, kind):
    return torch.randn(n, 1) if kind == "gauss" else (torch.rand(n, 1) * 2 - 1) * 3 ** 0.5


def train(goal, kind, seed, steps=4000, bs=1024):
    torch.manual_seed(seed)
    f = mlp(1, 1)
    nout = {"estimate": 1, "threshold1": 1, "threshold5": 5}[goal]
    g = mlp(1, nout)
    opt = torch.optim.Adam([*f.parameters(), *g.parameters()], lr=2e-3)
    for _ in range(steps):
        x = src(bs, kind); m = f(x); m = m / m.pow(2).mean().sqrt()
        y = g(m + SIGMA * torch.randn_like(m))
        if goal == "estimate":
            loss = (y - x).pow(2).mean()
        elif goal == "threshold1":
            loss = nn.functional.binary_cross_entropy_with_logits(y, (x > 0).float())
        else:
            loss = nn.functional.binary_cross_entropy_with_logits(y, (x > TH5).float())
        opt.zero_grad(); loss.backward(); opt.step()
    return f


@torch.no_grad()
def measure(f, kind):
    x = src(20000, kind); m = f(x); m = (m / m.pow(2).mean().sqrt()).squeeze(1).numpy(); xs = x.squeeze(1).numpy()
    r2 = float(np.corrcoef(xs, m)[0, 1] ** 2)
    grid = torch.linspace(-2.5, 2.5, 501)[:, None]
    if kind == "unif":
        grid = torch.linspace(-3 ** 0.5, 3 ** 0.5, 501)[:, None]
    mg = f(grid).squeeze(1).numpy(); gx = grid.squeeze(1).numpy()
    slope = np.abs(np.gradient(mg, gx))
    near = slope[np.abs(gx) < 0.3].mean(); far = slope[np.abs(gx) > 1.0].mean()
    return {"linear_R2": r2, "slope_ratio_near_over_far": float(near / max(far, 1e-9))}


if __name__ == "__main__":
    out = {}
    for kind in ("gauss", "unif"):
        for goal in ("estimate", "threshold5", "threshold1"):
            runs = [measure(train(goal, kind, s), kind) for s in range(5)]
            out[f"{kind}/{goal}"] = runs
            print(kind, goal, "R2", [round(r["linear_R2"], 3) for r in runs],
                  "slope ratio", [round(r["slope_ratio_near_over_far"], 2) for r in runs], flush=True)
            json.dump(out, open(sys.argv[1], "w"), indent=1)
    print("DONE", flush=True)
