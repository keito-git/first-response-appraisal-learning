"""Pilot v10: compensation goal G3c (receiver sets y ~ q*a + (1-q)*a*, never asked for
a or a* directly) and the more nonlinear prior C. Pre-registered predictions W1-W3 in
theory memo v3 section 13. Reuses pilot_v9 measures; overrides the prior."""
import json, os, sys
import numpy as np
import torch, torch.nn as nn
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import pilot_v9_goals_game as V


def sample_C(n, rng):
    out = []
    while sum(len(x) for x in out) < n:
        g = rng.uniform(0, 3, 4 * n); T = rng.uniform(2, 14, 4 * n)
        R = rng.uniform(0, 12, 4 * n); Ts = rng.uniform(2, 14, 4 * n)
        coop = ~(((1 - g) * T - R) > -(1 - V.Q0) / V.Q0)
        out.append(np.stack([g, T, R, Ts], 1)[coop])
    return np.concatenate(out)[:n]


V.sample = sample_C


def train_comp(seed, steps=5000, bs=1024):
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    ref = V.sample(20000, rng); mu, sd = ref.mean(0), ref.std(0)
    a_r, a2_r = V.coords(ref); esd = float(np.std(0.5 * a_r + 0.5 * a2_r))
    snd = nn.Sequential(V.mlp(4, 2), V.Std()); rcv = V.mlp(3, 1)
    opt = torch.optim.Adam([*snd.parameters(), *rcv.parameters()], lr=2e-3)
    for _ in range(steps):
        th = V.sample(bs, rng); a, a2 = V.coords(th); q = rng.uniform(0.0, 1.0, bs)
        E = (q * a + (1 - q) * a2) / esd
        m = snd(torch.tensor((th - mu) / sd, dtype=torch.float32)); m = m + V.SIGMA * torch.randn_like(m)
        y = rcv(torch.cat([m, torch.tensor(q[:, None], dtype=torch.float32)], 1)).squeeze(1)
        loss = (y - torch.tensor(E, dtype=torch.float32)).pow(2).mean()
        opt.zero_grad(); loss.backward(); opt.step()
    snd.eval()
    return snd, mu, sd


if __name__ == "__main__":
    out = {}
    for goal in ("G2", "G3", "G3c"):
        runs = []
        for s in range(5):
            snd, mu, sd = train_comp(s) if goal == "G3c" else V.train(goal, s)
            r = V.measure(snd, mu, sd, s); r["gap_lin_appraisal_minus_type"] = r["linR2_from_appraisals"] - r["linR2_from_type"]
            runs.append(r)
        out[goal] = runs
        print(goal, {k: (round(float(np.mean([r[k] for r in runs])), 3), round(float(np.std([r[k] for r in runs])), 3)) for k in runs[0]}, flush=True)
        json.dump(out, open(sys.argv[1], "w"), indent=1)
    print("DONE", flush=True)
