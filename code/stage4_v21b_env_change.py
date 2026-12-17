"""Stage 4 (v21b, redesign: c=0.3 in both phases (inside the window 0.15-0.3 where the observer learns selective reassurance) and a small change R 3->2.5 (cut 7/6 -> 1.25); c=0.7 and c=0.5 variants collapsed to no reassurance in the seed-99 design check): value-dependent environmental change (R: 3 -> 1 shifts the vulnerable cut 7/6 -> 1.5).

Pre-registered in 理論メモ_v7_評価の固有の価値と環境変化_20261217.md section 2 (before running).
Game, nets and training follow stage3_v20.py; R and the vulnerable cut are parameters here.
Usage: python stage4_v21_env_change.py smoke | main
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import torch
import torch.nn as nn

import stage3_v20 as S

T = S.T
C, R1, R2, ITERS, EVERY, LAM_VIC = 0.3, 3.0, 2.5, 400, 25, 0.3
SENDERS = ("S_mf", "S_cnt", "S_Q", "S_vic")
OLD_CUT = 1 + (4 - R1) / T


def cut(R):
    # defect in tense iff (1-g)T - R > -4
    return 1 + (4 - R) / T


def extra(kind, g, qhat, ndef):
    if kind in ("S_mf", "S_vic"):
        return qhat / 5.0
    if kind == "S_cnt":
        return ndef / 5.0
    if kind == "S_Q":
        return (1 - g) * T / 5.0
    raise ValueError(kind)


def simulate(kind, snd, obs, n_ep, rng, R, lam, record=False):
    g = rng.uniform(S.G_LO, S.G_HI, n_ep)
    vuln = g < cut(R)
    newv = (g >= OLD_CUT) & vuln
    qhat, ndef = np.zeros(n_ep), np.zeros(n_ep)
    n_coop = np.zeros(n_ep)
    sum_m = {0: np.zeros((n_ep, 2)), 1: np.zeros((n_ep, 2))}
    cnt = {0: np.zeros(n_ep), 1: np.zeros(n_ep)}
    states, pr_all = [], []
    for _ in range(S.N_PER):
        tense = rng.random(n_ep) < S.RHO
        x = np.stack([tense.astype(np.float32), extra(kind, g, qhat, ndef).astype(np.float32)], -1)
        z = np.zeros(n_ep, dtype=np.float32)
        if record:
            states.append(np.concatenate([x, z[:, None], g[:, None], tense[:, None]], 1))
        with torch.no_grad():
            m = snd(torch.from_numpy(x)).numpy() + S.SIGMA * rng.standard_normal((n_ep, 2))
            p = obs(torch.from_numpy(np.concatenate([m, z[:, None]], 1).astype(np.float32))).numpy()[:, 0]
        pr_all.append(p)
        defect = vuln & tense & ~(rng.random(n_ep) < p)
        ndef += defect
        n_coop += ~defect
        for k in (0, 1):
            sel = tense == bool(k)
            sum_m[k][sel] += m[sel]
            cnt[k][sel] += 1
        qhat = np.where(defect, qhat + S.ALPHA * (((1 - g) * T - R) - qhat), qhat)
        if lam > 0:
            see = rng.random(n_ep) < lam
            rhat = (T + S.VIC_NOISE * rng.standard_normal(n_ep)) - g * (T + S.VIC_NOISE * rng.standard_normal(n_ep))
            qhat = np.where(see, qhat + S.ALPHA * ((rhat - R) - qhat), qhat)
    feats = [ndef[:, None]] + [sum_m[k] / np.maximum(cnt[k], 1)[:, None] for k in (0, 1)]
    out = {"X": np.concatenate(feats, 1), "y": vuln, "coop": float(n_coop.mean() / S.N_PER),
           "coop_new": float(n_coop[newv].mean() / S.N_PER) if newv.any() else float("nan"),
           "p_all": float(np.concatenate(pr_all).mean())}
    if record:
        out["states"] = np.concatenate(states, 0).astype(np.float32)
    return out


def evaluate(kind, snd, obs, seed, R, lam, n=1000):
    rng = np.random.default_rng(10_000 + seed)
    tr = simulate(kind, snd, obs, n, rng, R, lam)
    te = simulate(kind, snd, obs, n, rng, R, lam)
    return {"bacc": S._bacc(tr["X"], tr["y"], te["X"], te["y"]), "coop": te["coop"],
            "coop_new": te["coop_new"], "welfare": float(te["coop"] - C * te["p_all"])}


def train(kind, snd, obs, opt, rng, seed, R, lam, trace):
    ts, states = [], None
    vcut = cut(R)
    for it in range(ITERS):
        if it % EVERY == 0:
            if trace:
                ts.append({"it": it, **evaluate(kind, snd, obs, seed, R, lam)})
            states = torch.from_numpy(simulate(kind, snd, obs, 256, rng, R, lam, record=True)["states"])
        s = states[torch.randint(0, states.shape[0], (1024,))]
        x, z, g, tense = s[:, :2], s[:, 2:3], s[:, 3], s[:, 4]
        m = snd(x) + S.SIGMA * torch.randn(len(x), 2)
        p = obs(torch.cat([m, z], 1))[:, 0]
        vuln = (g < vcut).float()
        coop = torch.where(tense > 0.5, p + (1 - p) * (1 - vuln), torch.ones_like(p))
        loss = -(coop - C * p).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    if trace:
        ts.append({"it": ITERS, **evaluate(kind, snd, obs, seed, R, lam)})
    return ts


def run(kind, seed):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    snd, obs = S.Net(2, 2, nn.Tanh()), S.Net(3, 1, nn.Sigmoid())
    opt = torch.optim.Adam(list(snd.parameters()) + list(obs.parameters()), lr=3e-3)
    lam = LAM_VIC if kind == "S_vic" else 0.0
    train(kind, snd, obs, opt, rng, seed, R1, lam, False)
    before = evaluate(kind, snd, obs, seed, R1, lam)
    ts = train(kind, snd, obs, opt, rng, seed, R2, lam, True)
    coop = np.array([t["coop"] for t in ts])
    early_new = float(np.mean([t["coop_new"] for t in ts if t["it"] in (25, 50)]))
    row = {"sender": kind, "seed": seed, "before": before, "trace": ts,
           "cum_loss": float((1 - coop).mean()), "min_coop": float(coop.min()), "end_coop": float(coop[-1]),
           "early_new_coop": early_new, "end_bacc": ts[-1]["bacc"], "end_welfare": ts[-1]["welfare"],
           "sec": round(time.time() - t0, 1)}
    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()
                      if k not in ("trace", "before")} | {"before_bacc": round(before["bacc"], 3)}), flush=True)
    return row


if __name__ == "__main__":
    if sys.argv[1] == "smoke":
        for k in SENDERS:
            run(k, 99)
    else:
        rows = [run(k, s) for k in SENDERS for s in S.SEEDS]
        (S.RES / "stage4_v21b_env_change.json").write_text(json.dumps(rows, indent=1))
