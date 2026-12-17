"""v16b: strategic sender, corrected (pre-registered in theory memo v4 section 13).

v16b: sender maximises coop - (c - b) * p (shares the cost, gains b);
observer maximises coop - c * p. Separate optimisers. Otherwise as v14.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import pilot_v14_coop_trap as P

C = 0.2
BENEFITS = [0.0, 0.05, 0.3]
SENDERS = ["S_mf", "S_mb", "S_pref"]
SEEDS = range(10)


def train_strategic(kind: str, c: float, b: float, seed: int, iters: int = 400,
                    collect_every: int = 25):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    d_in = 1 if kind == "S_anx" else 2
    snd = P.Net(d_in, 2, nn.Tanh())
    obs = P.Net(2, 1, nn.Sigmoid())
    opt_s = torch.optim.Adam(snd.parameters(), lr=3e-3)
    opt_o = torch.optim.Adam(obs.parameters(), lr=3e-3)
    states = None
    for it in range(iters):
        if it % collect_every == 0:
            states = torch.from_numpy(P.simulate(kind, snd, obs, 256, rng, record=True)["states"])
        idx = torch.randint(0, states.shape[0], (1024,))
        s = states[idx]
        x, g, tense = s[:, :d_in], s[:, d_in], s[:, d_in + 1]
        vuln = (g < P.G_CUT).float()
        noise = P.SIGMA * torch.randn(len(x), 2)
        # sender step (observer frozen in this step)
        m = snd(x) + noise
        p = obs(m)[:, 0]
        coop = torch.where(tense > 0.5, p + (1 - p) * (1 - vuln), torch.ones_like(p))
        loss_s = -(coop - (c - b) * p).mean()
        opt_s.zero_grad()
        loss_s.backward()
        opt_s.step()
        # observer step (sender frozen)
        with torch.no_grad():
            m = snd(x) + noise
        p = obs(m)[:, 0]
        coop = torch.where(tense > 0.5, p + (1 - p) * (1 - vuln), torch.ones_like(p))
        loss_o = -(coop - c * p).mean()
        opt_o.zero_grad()
        loss_o.backward()
        opt_o.step()
    return snd, obs


def main() -> None:
    res = []
    for b in BENEFITS:
        for kind in SENDERS:
            for seed in SEEDS:
                snd, obs = train_strategic(kind, C, b, seed)
                lr = P.identify(kind, snd, obs, "learned", seed, 0.0)
                row = {"b": b, "sender": kind, "seed": seed, **lr}
                res.append(row)
                print(json.dumps(row), flush=True)
    path = Path(__file__).resolve().parent.parent / "results" / "pilot_v16b_strategic_sender.json"
    path.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
