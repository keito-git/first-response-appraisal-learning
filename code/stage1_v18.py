"""Stage 1 (v18): computed appraisals, experience-count control, 2x2 with time series, outcome noise.

Pre-registered in 第1段階_事前予測_草稿_20261217.md sections 1-5 (finalised 2026-12-17 before running).
Same game and training as v14 (pilot_v14_coop_trap.py); this file adds sender inputs and logging.

Usage:
  python stage1_v18.py smoke          # seed 99, short training
  python stage1_v18.py A|B|C|D        # main runs, seeds 0-9
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

torch.set_num_threads(2)

T, R = 6.0, 3.0
G_LO, G_HI, G_CUT = 0.7, 2.0, 7.0 / 6.0
RHO, N_PER, SIGMA, ALPHA = 0.3, 40, 0.1, 0.3
SEEDS = tuple(range(10))
RES = Path(__file__).resolve().parent.parent / "results"


def extra_input(kind, g, st):
    """Second sender input (first is tension). None = tension only."""
    if kind == "S_anx":
        return None
    table = {
        "S_mf": st["qmf"],                      # model-free Q(defect) advantage (v14)
        "S_cnt": st["n_def"],                   # experience count only
        "S_r": st["last_r"],                    # felt reward of last period (= v14 S_exp)
        "S_V": st["V"],                         # TD-learned expected value
        "S_d": st["last_d"],                    # TD error of last period
        "S_Q": (1 - g) * T,                     # exact anticipated felt reward of defection
        "S_mb": (1 - g) * T - R,                # v14 model-based advantage
    }
    return table[kind] / 5.0


class Net(nn.Module):
    def __init__(self, d_in: int, d_out: int, out_act: nn.Module):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(d_in, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(),
                               nn.Linear(32, d_out), out_act)

    def forward(self, x):
        return self.f(x)


def simulate(kind, snd, obs, n_ep, rng, policy="learned", noise=0.0, record=False):
    g = rng.uniform(G_LO, G_HI, n_ep)
    vuln = g < G_CUT
    st = {"qmf": np.zeros(n_ep), "n_def": np.zeros(n_ep), "last_r": np.full(n_ep, R),
          "V": np.zeros(n_ep), "last_d": np.zeros(n_ep)}
    n_coop = np.zeros(n_ep)
    sum_m = {0: np.zeros((n_ep, 2)), 1: np.zeros((n_ep, 2))}
    cnt = {0: np.zeros(n_ep), 1: np.zeros(n_ep)}
    states, p_tense, pr_all = [], [], []
    for _ in range(N_PER):
        tense = rng.random(n_ep) < RHO
        e = extra_input(kind, g, st)
        cols = [tense.astype(np.float32)] + ([] if e is None else [e.astype(np.float32)])
        x = np.stack(cols, -1).astype(np.float32)
        if record:
            states.append(np.concatenate([x, g[:, None], tense[:, None]], 1))
        with torch.no_grad():
            m = snd(torch.from_numpy(x)).numpy()
            m = m + SIGMA * rng.standard_normal(m.shape)
            p = obs(torch.from_numpy(m.astype(np.float32))).numpy()[:, 0]
        if policy == "learned":
            pr = p
        elif policy == "fixed":
            pr = np.zeros(n_ep)
        else:
            raise ValueError(policy)
        if tense.any():
            p_tense.append(pr[tense])
        pr_all.append(pr)
        reassure = rng.random(n_ep) < pr
        defect = vuln & tense & ~reassure
        n_coop += ~defect
        for k in (0, 1):
            sel = tense == bool(k)
            sum_m[k][sel] += m[sel]
            cnt[k][sel] += 1
        eps = noise * rng.standard_normal(n_ep) if noise > 0 else 0.0
        r = np.where(defect, (1 - g) * T + eps, R)
        st["qmf"] = np.where(defect, st["qmf"] + ALPHA * ((r - R) - st["qmf"]), st["qmf"])
        st["n_def"] = st["n_def"] + defect
        d = r - st["V"]
        st["last_d"] = d
        st["V"] = st["V"] + ALPHA * d
        st["last_r"] = r
    feats = [st["n_def"][:, None]] + [sum_m[k] / np.maximum(cnt[k], 1)[:, None] for k in (0, 1)]
    out = {"X": np.concatenate(feats, 1), "y": vuln, "g": g,
           "coop": float(n_coop.mean() / N_PER),
           "p_tense": float(np.concatenate(p_tense).mean()) if p_tense else 0.0,
           "p_all": float(np.concatenate(pr_all).mean())}
    if record:
        out["states"] = np.concatenate(states, 0).astype(np.float32)
    return out


def identify(kind, snd, obs, policy, seed, noise, n=2000, c=0.0):
    rng = np.random.default_rng(10_000 + seed)
    tr = simulate(kind, snd, obs, n, rng, policy, noise)
    te = simulate(kind, snd, obs, n, rng, policy, noise)
    sc = StandardScaler().fit(tr["X"])
    clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(sc.transform(tr["X"]), tr["y"])
    bacc = balanced_accuracy_score(te["y"], clf.predict(sc.transform(te["X"])))
    # secondary (no prediction): within vulnerable types, how well do features rank g?
    vt, ve = tr["y"], te["y"]
    reg = LinearRegression().fit(sc.transform(tr["X"][vt]), tr["g"][vt])
    rho_g = spearmanr(reg.predict(sc.transform(te["X"][ve])), te["g"][ve]).statistic
    return {"bacc": float(bacc), "coop": te["coop"], "p_tense": te["p_tense"],
            "welfare": float(te["coop"] - c * te["p_all"]),
            "rho_g_vuln": float(np.nan_to_num(rho_g))}


def train(kind, c, seed, iters=400, collect_every=25, noise=0.0, obs_mode="learned", trace=False):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    d_in = 1 if kind == "S_anx" else 2
    snd = Net(d_in, 2, nn.Tanh())
    obs = Net(2, 1, nn.Sigmoid())
    policy = "learned" if obs_mode == "learned" else "fixed"
    ts = []
    if obs_mode != "learned":
        # observer never reassures: the loss does not depend on the message, so nothing is trained
        if trace:
            ts = [{"it": it, **identify(kind, snd, obs, policy, seed, noise, 500, c)}
                  for it in range(0, iters, collect_every)]
        return snd, obs, ts
    opt = torch.optim.Adam(list(snd.parameters()) + list(obs.parameters()), lr=3e-3)
    states = None
    for it in range(iters):
        if it % collect_every == 0:
            if trace:
                ts.append({"it": it, **identify(kind, snd, obs, policy, seed, noise, 500, c)})
            states = torch.from_numpy(simulate(kind, snd, obs, 256, rng, noise=noise, record=True)["states"])
        idx = torch.randint(0, states.shape[0], (1024,))
        s = states[idx]
        x, g, tense = s[:, :d_in], s[:, d_in], s[:, d_in + 1]
        m = snd(x) + SIGMA * torch.randn(len(x), 2)
        p = obs(m)[:, 0]
        vuln = (g < G_CUT).float()
        coop = torch.where(tense > 0.5, p + (1 - p) * (1 - vuln), torch.ones_like(p))
        loss = -(coop - c * p).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    if trace:
        ts.append({"it": iters, **identify(kind, snd, obs, policy, seed, noise, 500, c)})
    return snd, obs, ts


def run_cell(kind, c, seed, noise=0.0, obs_mode="learned", trace=False):
    t0 = time.time()
    snd, obs, ts = train(kind, c, seed, noise=noise, obs_mode=obs_mode, trace=trace)
    policy = "learned" if obs_mode == "learned" else "fixed"
    r = identify(kind, snd, obs, policy, seed, noise, c=c)
    row = {"sender": kind, "c": c, "seed": seed, "noise": noise, "obs_mode": obs_mode,
           **r, "escaped": r["bacc"] >= 0.9, "sec": round(time.time() - t0, 1)}
    if trace:
        row["trace"] = ts
    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v)
                      for k, v in row.items() if k != "trace"}), flush=True)
    return row


def experiment(name):
    rows = []
    if name == "A":
        for c in (0.1, 0.15, 0.2, 0.3):
            for kind in ("S_cnt", "S_mf"):
                rows += [run_cell(kind, c, s) for s in SEEDS]
    elif name == "B":
        for obs_mode in ("learned", "zero"):
            for kind in ("S_anx", "S_mb"):
                rows += [run_cell(kind, 0.2, s, obs_mode=obs_mode, trace=True) for s in SEEDS]
    elif name == "C":
        for noise in (0.5, 1.0):
            for kind in ("S_mf", "S_cnt"):
                rows += [run_cell(kind, 0.2, s, noise=noise) for s in SEEDS]
    elif name == "D":
        for c in (0.05, 0.1, 0.2):
            for kind in ("S_r", "S_V", "S_d", "S_Q"):
                rows += [run_cell(kind, c, s) for s in SEEDS]
    else:
        raise ValueError(name)
    (RES / f"stage1_v18_{name}.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "smoke":
        for kind in ("S_anx", "S_cnt", "S_V", "S_d", "S_Q"):
            run_cell(kind, 0.2, 99)
        run_cell("S_mf", 0.2, 99, noise=0.5)
        r = run_cell("S_anx", 0.2, 99, obs_mode="zero", trace=True)
        print(len(r["trace"]))
    else:
        experiment(sys.argv[1])
