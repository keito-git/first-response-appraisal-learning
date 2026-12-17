"""Stage 4 (v22): same behaviour, same experience count, different appraisal.

Pre-registered in 理論メモ_v7_評価の固有の価値と環境変化_20261217.md section 1 (before running).
Kinds: safe (0.5, g~U[1.3,2]), fearful F (0.25, g~U[1.3,2]), greedy G (0.25, g~U[0.7,1]).
In an unaided tense period F and G defect. Reassure fixes F only; sanction fixes G only (cost c each).
Observer chooses none/reassure/sanction by softmax from the message.
Usage: python stage4_v22_two_reasons.py smoke | main
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import torch
import torch.nn as nn

import stage3_v20 as S

T, R = S.T, S.R
SENDERS = ("S_anx", "S_cnt", "S_mf")
COSTS = (0.3, 0.15)


def sample_kinds(n, rng):
    u = rng.random(n)
    kind = np.where(u < 0.5, 0, np.where(u < 0.75, 1, 2))  # 0 safe, 1 F, 2 G
    g = np.where(kind == 2, rng.uniform(0.7, 1.0, n), rng.uniform(1.3, 2.0, n))
    return kind, g


def extra(sk, qhat, ndef):
    if sk == "S_anx":
        return None
    return (ndef if sk == "S_cnt" else qhat) / 5.0


def simulate(sk, snd, obs, n_ep, rng, c, record=False):
    kind, g = sample_kinds(n_ep, rng)
    qhat, ndef, n_coop = np.zeros(n_ep), np.zeros(n_ep), np.zeros(n_ep)
    sum_m = {0: np.zeros((n_ep, 2)), 1: np.zeros((n_ep, 2))}
    cnt = {0: np.zeros(n_ep), 1: np.zeros(n_ep)}
    act_sum, act_cnt = np.zeros((n_ep, 3)), np.zeros(n_ep)
    states, cost = [], []
    for _ in range(S.N_PER):
        tense = rng.random(n_ep) < S.RHO
        e = extra(sk, qhat, ndef)
        cols = [tense.astype(np.float32)] + ([] if e is None else [e.astype(np.float32)])
        x = np.stack(cols, -1).astype(np.float32)
        if record:
            states.append(np.concatenate([x, kind[:, None], tense[:, None]], 1).astype(np.float32))
        with torch.no_grad():
            m = snd(torch.from_numpy(x)).numpy() + S.SIGMA * rng.standard_normal((n_ep, 2))
            pa = obs(torch.from_numpy(m.astype(np.float32))).numpy()
        act = (rng.random(n_ep)[:, None] > np.cumsum(pa, 1)).sum(1).clip(0, 2)
        act_sum[tense] += pa[tense]
        act_cnt[tense] += 1
        cost.append(pa[:, 1] + pa[:, 2])
        fixed = ((kind == 1) & (act == 1)) | ((kind == 2) & (act == 2))
        defect = (kind > 0) & tense & ~fixed
        ndef += defect
        n_coop += ~defect
        for k in (0, 1):
            sel = tense == bool(k)
            sum_m[k][sel] += m[sel]
            cnt[k][sel] += 1
        qhat = np.where(defect, qhat + S.ALPHA * (((1 - g) * T - R) - qhat), qhat)
    feats = [ndef[:, None]] + [sum_m[k] / np.maximum(cnt[k], 1)[:, None] for k in (0, 1)]
    pa_t = act_sum / np.maximum(act_cnt, 1)[:, None]
    ok = act_cnt > 0
    F, G = ok & (kind == 1), ok & (kind == 2)
    delta = (pa_t[F, 1].mean() - pa_t[G, 1].mean()) + (pa_t[G, 2].mean() - pa_t[F, 2].mean())
    coop = n_coop.mean() / S.N_PER
    out = {"X": np.concatenate(feats, 1), "kind": kind, "coop": float(coop), "delta": float(delta),
           "welfare": float(coop - c * np.concatenate(cost).mean())}
    if record:
        out["states"] = np.concatenate(states, 0)
    return out


def evaluate(sk, snd, obs, seed, c, n=2000):
    rng = np.random.default_rng(10_000 + seed)
    tr = simulate(sk, snd, obs, n, rng, c)
    te = simulate(sk, snd, obs, n, rng, c)
    vt, ve = tr["kind"] > 0, te["kind"] > 0
    fg = S._bacc(tr["X"][vt], tr["kind"][vt] == 2, te["X"][ve], te["kind"][ve] == 2)
    vs = S._bacc(tr["X"], vt, te["X"], ve)
    return {"bacc_FG": fg, "bacc_vuln": vs, "delta": te["delta"], "coop": te["coop"], "welfare": te["welfare"]}


def run(sk, c, seed, iters=400, every=25):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    d_in = 1 if sk == "S_anx" else 2
    snd, obs = S.Net(d_in, 2, nn.Tanh()), S.Net(2, 3, nn.Softmax(dim=-1))
    opt = torch.optim.Adam(list(snd.parameters()) + list(obs.parameters()), lr=3e-3)
    states = None
    for it in range(iters):
        if it % every == 0:
            states = torch.from_numpy(simulate(sk, snd, obs, 256, rng, c, record=True)["states"])
        s = states[torch.randint(0, states.shape[0], (1024,))]
        x, kind, tense = s[:, :d_in], s[:, d_in], s[:, d_in + 1]
        pa = obs(snd(x) + S.SIGMA * torch.randn(len(x), 2))
        isF, isG = (kind == 1).float(), (kind == 2).float()
        defect_p = isF * (1 - pa[:, 1]) + isG * (1 - pa[:, 2])
        coop = torch.where(tense > 0.5, 1 - defect_p, torch.ones_like(defect_p))
        loss = -(coop - c * (pa[:, 1] + pa[:, 2])).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    row = {"sender": sk, "c": c, "seed": seed, **evaluate(sk, snd, obs, seed, c), "sec": round(time.time() - t0, 1)}
    print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
    return row


if __name__ == "__main__":
    if sys.argv[1] == "smoke":
        for sk in SENDERS:
            run(sk, 0.3, 99)
    else:
        rows = [run(sk, c, s) for c in COSTS for sk in SENDERS for s in S.SEEDS]
        (S.RES / "stage4_v22_two_reasons.json").write_text(json.dumps(rows, indent=1))
