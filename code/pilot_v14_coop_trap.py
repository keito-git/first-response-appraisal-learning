"""v14: cooperation trap with learning agents (pre-registered in theory memo v4 section 8).

Sender MLP emits a 2-D message from (tension, extra input); observer MLP maps the
message to a reassurance probability p (cost c). Both maximise the shared expected
reward (cooperation - c * p). After training, we run held-out episodes under several
observer policies and test whether a logistic identifier can tell the vulnerable
type (g < 7/6) from episode features.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

torch.set_num_threads(2)

T, R = 6.0, 3.0
G_LO, G_HI, G_CUT = 0.7, 2.0, 7.0 / 6.0
RHO, N_PER, SIGMA, ALPHA = 0.3, 40, 0.1, 0.3
SENDERS = ["S_anx", "S_exp", "S_mf", "S_mb", "S_pref"]
POLICIES = ["learned", "fixed", "explore", "recv_only", "blind"]


def extra_input(kind: str, g, last_appr, qmf):
    if kind == "S_anx":
        return None
    if kind == "S_exp":
        return last_appr / 5.0
    if kind == "S_mf":
        return qmf / 5.0
    if kind == "S_mb":
        return ((1 - g) * T - R) / 5.0
    if kind == "S_pref":
        return g
    raise ValueError(kind)


class Net(nn.Module):
    def __init__(self, d_in: int, d_out: int, out_act: nn.Module):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(d_in, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(),
                               nn.Linear(32, d_out), out_act)

    def forward(self, x):
        return self.f(x)


def sender_x(kind, tense, g, last_appr, qmf):
    e = extra_input(kind, g, last_appr, qmf)
    cols = [tense.astype(np.float32)]
    if e is not None:
        cols.append(e.astype(np.float32))
    return np.stack(cols, -1)


def simulate(kind, snd, obs, n_ep, rng, policy="learned", blind_rate=0.0, record=False):
    g = rng.uniform(G_LO, G_HI, n_ep)
    vuln = g < G_CUT
    last_appr = np.full(n_ep, R)
    qmf = np.zeros(n_ep)
    n_def = np.zeros(n_ep)
    n_coop = np.zeros(n_ep)
    sum_m = {0: np.zeros((n_ep, 2)), 1: np.zeros((n_ep, 2))}
    cnt = {0: np.zeros(n_ep), 1: np.zeros(n_ep)}
    states = []
    p_tense = []
    for _ in range(N_PER):
        tense = rng.random(n_ep) < RHO
        x = sender_x(kind, tense, g, last_appr, qmf)
        if record:
            states.append(np.concatenate([x, g[:, None], tense[:, None]], 1))
        with torch.no_grad():
            m = snd(torch.from_numpy(x)).numpy()
            m = m + SIGMA * rng.standard_normal(m.shape)
            p = obs(torch.from_numpy(m.astype(np.float32))).numpy()[:, 0]
        if tense.any():
            p_tense.append(p[tense])
        if policy == "learned":
            pr = p
        elif policy in ("fixed", "recv_only"):
            pr = np.zeros(n_ep)
        elif policy == "explore":
            pr = p * 0.8
        elif policy == "blind":
            pr = np.full(n_ep, blind_rate)
        else:
            raise ValueError(policy)
        reassure = rng.random(n_ep) < pr
        defect = vuln & tense & ~reassure
        n_def += defect
        n_coop += ~defect
        for k in (0, 1):
            sel = tense == bool(k)
            sum_m[k][sel] += m[sel]
            cnt[k][sel] += 1
        last_appr = np.where(defect, (1 - g) * T, R)
        qmf = np.where(defect, qmf + ALPHA * (((1 - g) * T - R) - qmf), qmf)
    feats = [n_def[:, None]]
    for k in (0, 1):
        feats.append(sum_m[k] / np.maximum(cnt[k], 1)[:, None])
    out = {"X": np.concatenate(feats, 1), "y": vuln, "coop": n_coop.mean() / N_PER,
           "p_tense": float(np.concatenate(p_tense).mean())}
    if record:
        out["states"] = np.concatenate(states, 0).astype(np.float32)
    return out


def train(kind, c, seed, iters=400, collect_every=25):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    d_in = 1 if kind == "S_anx" else 2
    snd = Net(d_in, 2, nn.Tanh())
    obs = Net(2, 1, nn.Sigmoid())
    opt = torch.optim.Adam(list(snd.parameters()) + list(obs.parameters()), lr=3e-3)
    states = None
    for it in range(iters):
        if it % collect_every == 0:
            states = torch.from_numpy(simulate(kind, snd, obs, 256, rng, record=True)["states"])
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
    return snd, obs


def identify(kind, snd, obs, policy, seed, blind_rate):
    rng = np.random.default_rng(10_000 + seed)
    tr = simulate(kind, snd, obs, 2000, rng, policy, blind_rate)
    te = simulate(kind, snd, obs, 2000, rng, policy, blind_rate)
    sc = StandardScaler().fit(tr["X"])
    clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(sc.transform(tr["X"]), tr["y"])
    bacc = balanced_accuracy_score(te["y"], clf.predict(sc.transform(te["X"])))
    return {"bacc": float(bacc), "coop": float(te["coop"]), "p_tense": te["p_tense"]}


def main(seeds=(0, 1, 2, 3, 4), costs=(0.2, 0.05)):
    res = []
    for c in costs:
        for kind in SENDERS:
            for seed in seeds:
                snd, obs = train(kind, c, seed)
                base = identify(kind, snd, obs, "learned", seed, 0.0)
                row = {"c": c, "sender": kind, "seed": seed}
                for pol in POLICIES:
                    r = base if pol == "learned" else identify(kind, snd, obs, pol, seed, base["p_tense"])
                    row[pol] = r
                res.append(row)
                print(json.dumps({"c": c, "sender": kind, "seed": seed,
                                  **{p: [round(row[p]["bacc"], 3), round(row[p]["coop"], 3)] for p in POLICIES},
                                  "p_tense": round(base["p_tense"], 3)}), flush=True)
    path = Path(__file__).resolve().parent.parent / "results" / "pilot_v14_coop_trap.json"
    path.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "smoke":
        snd, obs = train("S_anx", 0.2, 99, iters=50)
        print(identify("S_anx", snd, obs, "learned", 99, 0.0))
    else:
        main()
