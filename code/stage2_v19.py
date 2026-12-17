"""Stage 2 (v19): is cooperation without understanding fragile under environmental change? (H3)

Pre-registered in 理論メモ_v5 section 9 (2026-12-17, before running).
Phase 1: train at c=0.1 (400 iters). Change: cost rises to c=0.45; keep the same networks and
optimiser and train 400 more iters, measuring cooperation/identification every 25 iters.
Reuses simulate/identify/Net from stage1_v18.py.

Usage: python stage2_v19.py smoke | main
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import torch
import torch.nn as nn

import stage1_v18 as S

C1, C2, ITERS, EVERY = 0.1, 0.45, 400, 25
SENDERS = ("S_anx", "S_mf", "S_cnt", "S_Q")


def train_phase(kind, snd, obs, opt, c, rng, seed, trace):
    d_in = 1 if kind == "S_anx" else 2
    ts = []
    states = None
    for it in range(ITERS):
        if it % EVERY == 0:
            if trace:
                ts.append({"it": it, **S.identify(kind, snd, obs, "learned", seed, 0.0, 500, c)})
            states = torch.from_numpy(S.simulate(kind, snd, obs, 256, rng, record=True)["states"])
        idx = torch.randint(0, states.shape[0], (1024,))
        s = states[idx]
        x, g, tense = s[:, :d_in], s[:, d_in], s[:, d_in + 1]
        m = snd(x) + S.SIGMA * torch.randn(len(x), 2)
        p = obs(m)[:, 0]
        vuln = (g < S.G_CUT).float()
        coop = torch.where(tense > 0.5, p + (1 - p) * (1 - vuln), torch.ones_like(p))
        loss = -(coop - c * p).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    if trace:
        ts.append({"it": ITERS, **S.identify(kind, snd, obs, "learned", seed, 0.0, 500, c)})
    return ts


def run(kind, seed):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    d_in = 1 if kind == "S_anx" else 2
    snd = S.Net(d_in, 2, nn.Tanh())
    obs = S.Net(2, 1, nn.Sigmoid())
    opt = torch.optim.Adam(list(snd.parameters()) + list(obs.parameters()), lr=3e-3)
    train_phase(kind, snd, obs, opt, C1, rng, seed, trace=False)
    before = S.identify(kind, snd, obs, "learned", seed, 0.0, c=C1)
    ts = train_phase(kind, snd, obs, opt, C2, rng, seed, trace=True)
    coop = np.array([t["coop"] for t in ts])
    row = {"sender": kind, "seed": seed, "before": before, "trace": ts,
           "min_coop": float(coop.min()), "end_coop": float(coop[-1]),
           "cum_loss": float((1 - coop).mean()), "end_bacc": ts[-1]["bacc"],
           "sec": round(time.time() - t0, 1)}
    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()
                      if k not in ("trace", "before")} | {"before_bacc": round(before["bacc"], 3),
                                                           "before_coop": round(before["coop"], 3)}),
          flush=True)
    return row


if __name__ == "__main__":
    if sys.argv[1] == "smoke":
        for kind in SENDERS:
            run(kind, 99)
    else:
        rows = [run(k, s) for k in SENDERS for s in S.SEEDS]
        (S.RES / "stage2_v19.json").write_text(json.dumps(rows, indent=1))
