"""Stage 3 (v20): the coupled double trap.

Pre-registered in 理論メモ_v6_二重の罠の結合モデル_20261217.md (2026-12-17, before running).
Same game and training as v14/v18. Additions:
  * observer extra input z: none (0) | belief (own Bayes belief b) | type (true vulnerable bit)
  * sender appraisal estimate Q-hat(D) tracked for every sender; S_vic also learns it from
    others' defection outcomes re-appraised with its own g (rate lam)
  * three levels of observer understanding: generated (external identifier), acquired
    (probe on observer hidden layer), used (delta p between types in tense periods)

Usage: python stage3_v20.py smoke | E1 | E2 | E3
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

torch.set_num_threads(2)

T, R = 6.0, 3.0
G_LO, G_HI, G_CUT = 0.7, 2.0, 7.0 / 6.0
RHO, N_PER, SIGMA, ALPHA = 0.3, 40, 0.1, 0.3
MU_L = (G_CUT - G_LO) / (G_HI - G_LO)
VIC_NOISE = 1.0
SEEDS = tuple(range(10))
RES = Path(__file__).resolve().parent.parent / "results"


class Net(nn.Module):
    def __init__(self, d_in: int, d_out: int, out_act: nn.Module):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(d_in, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(),
                               nn.Linear(32, d_out), out_act)

    def forward(self, x):
        return self.f(x)

    def hidden(self, x):
        return self.f[:4](x)


def entropy_bits(b):
    b = np.clip(b, 1e-9, 1 - 1e-9)
    return -(b * np.log2(b) + (1 - b) * np.log2(1 - b))


def sender_extra(kind, g, qhat):
    if kind == "S_anx":
        return None
    if kind in ("S_mf", "S_vic"):
        return qhat / 5.0
    if kind == "S_Q":
        return (1 - g) * T / 5.0
    raise ValueError(kind)


def simulate(kind, snd, obs, n_ep, rng, zmode="none", lam=0.0, record=False, probe=False):
    g = rng.uniform(G_LO, G_HI, n_ep)
    vuln = g < G_CUT
    a_true = (1 - g) * T - R
    qhat = np.zeros(n_ep)
    b = np.full(n_ep, MU_L)
    n_def = np.zeros(n_ep)
    n_coop = np.zeros(n_ep)
    sum_m = {0: np.zeros((n_ep, 2)), 1: np.zeros((n_ep, 2))}
    cnt = {0: np.zeros(n_ep), 1: np.zeros(n_ep)}
    hid_sum, hid_cnt = np.zeros((n_ep, 32)), np.zeros(n_ep)
    p_sum, p_cnt = np.zeros(n_ep), np.zeros(n_ep)
    states, pr_all = [], []
    for _ in range(N_PER):
        tense = rng.random(n_ep) < RHO
        e = sender_extra(kind, g, qhat)
        cols = [tense.astype(np.float32)] + ([] if e is None else [e.astype(np.float32)])
        x = np.stack(cols, -1).astype(np.float32)
        z = {"none": np.zeros(n_ep), "belief": b, "type": vuln.astype(float)}[zmode].astype(np.float32)
        if record:
            states.append(np.concatenate([x, z[:, None], g[:, None], tense[:, None]], 1))
        with torch.no_grad():
            m = snd(torch.from_numpy(x)).numpy() + SIGMA * rng.standard_normal((n_ep, 2))
            oin = torch.from_numpy(np.concatenate([m, z[:, None]], 1).astype(np.float32))
            p = obs(oin).numpy()[:, 0]
            if probe:
                h = obs.hidden(oin).numpy()
                hid_sum[tense] += h[tense]
                hid_cnt[tense] += 1
        p_sum[tense] += p[tense]
        p_cnt[tense] += 1
        pr_all.append(p)
        reassure = rng.random(n_ep) < p
        defect = vuln & tense & ~reassure
        unre_tense = tense & ~reassure
        b = np.where(unre_tense & (b > 0) & (b < 1), defect.astype(float), b)
        n_def += defect
        n_coop += ~defect
        for k in (0, 1):
            sel = tense == bool(k)
            sum_m[k][sel] += m[sel]
            cnt[k][sel] += 1
        r = (1 - g) * T
        qhat = np.where(defect, qhat + ALPHA * ((r - R) - qhat), qhat)
        if lam > 0:
            see = rng.random(n_ep) < lam
            u = T + VIC_NOISE * rng.standard_normal(n_ep)
            xg = T + VIC_NOISE * rng.standard_normal(n_ep)
            rhat = u - g * xg
            qhat = np.where(see, qhat + ALPHA * ((rhat - R) - qhat), qhat)
    feats = [n_def[:, None]] + [sum_m[k] / np.maximum(cnt[k], 1)[:, None] for k in (0, 1)]
    pt = p_sum / np.maximum(p_cnt, 1)
    has_t = p_cnt > 0
    out = {"X": np.concatenate(feats, 1), "y": vuln,
           "coop": float(n_coop.mean() / N_PER),
           "p_tense": float(p_sum.sum() / max(p_cnt.sum(), 1)),
           "dp": float(pt[has_t & vuln].mean() - pt[has_t & ~vuln].mean()),
           "exp_frac": float((n_def[vuln] > 0).mean()),
           "app_err": float(np.mean(np.abs(qhat[vuln] - a_true[vuln]) / np.abs(a_true[vuln]))),
           "b_ent": float(entropy_bits(b).mean()),
           "p_all": float(np.concatenate(pr_all).mean())}
    if probe:
        out["H"] = hid_sum / np.maximum(hid_cnt, 1)[:, None]
        out["has_t"] = has_t
    if record:
        out["states"] = np.concatenate(states, 0).astype(np.float32)
    return out


def _bacc(Xtr, ytr, Xte, yte):
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced").fit(sc.transform(Xtr), ytr)
    return float(balanced_accuracy_score(yte, clf.predict(sc.transform(Xte))))


def evaluate(kind, snd, obs, seed, zmode, lam, c, n=2000):
    rng = np.random.default_rng(10_000 + seed)
    tr = simulate(kind, snd, obs, n, rng, zmode, lam, probe=True)
    te = simulate(kind, snd, obs, n, rng, zmode, lam, probe=True)
    gen = _bacc(tr["X"], tr["y"], te["X"], te["y"])
    mt, me = tr["has_t"], te["has_t"]
    if np.allclose(tr["H"][mt].std(0), 0):
        acq = 0.5
    else:
        acq = _bacc(tr["H"][mt], tr["y"][mt], te["H"][me], te["y"][me])
    return {"bacc": gen, "probe": acq, "dp": te["dp"], "coop": te["coop"], "p_tense": te["p_tense"],
            "exp_frac": te["exp_frac"], "app_err": te["app_err"], "b_ent": te["b_ent"],
            "welfare": float(te["coop"] - c * te["p_all"])}


def make(kind, seed):
    torch.manual_seed(seed)
    d_in = 1 if kind == "S_anx" else 2
    return Net(d_in, 2, nn.Tanh()), Net(3, 1, nn.Sigmoid())


def train(kind, snd, obs, opt, c, rng, seed, zmode="none", lam=0.0, iters=400, every=25, trace=False):
    d_in = 1 if kind == "S_anx" else 2
    ts, states = [], None
    for it in range(iters):
        if it % every == 0:
            if trace:
                ts.append({"it": it, **evaluate(kind, snd, obs, seed, zmode, lam, c, 500)})
            states = torch.from_numpy(simulate(kind, snd, obs, 256, rng, zmode, lam, record=True)["states"])
        s = states[torch.randint(0, states.shape[0], (1024,))]
        x, z, g, tense = s[:, :d_in], s[:, d_in:d_in + 1], s[:, d_in + 1], s[:, d_in + 2]
        m = snd(x) + SIGMA * torch.randn(len(x), 2)
        p = obs(torch.cat([m, z], 1))[:, 0]
        vuln = (g < G_CUT).float()
        coop = torch.where(tense > 0.5, p + (1 - p) * (1 - vuln), torch.ones_like(p))
        loss = -(coop - c * p).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    if trace:
        ts.append({"it": iters, **evaluate(kind, snd, obs, seed, zmode, lam, c, 500)})
    return ts


def fmt(row):
    return json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items()
                       if k not in ("trace", "before")}, ensure_ascii=False)


def run_e1(kind, zmode, c, seed):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    snd, obs = make(kind, seed)
    opt = torch.optim.Adam(list(snd.parameters()) + list(obs.parameters()), lr=3e-3)
    ts = train(kind, snd, obs, opt, c, rng, seed, zmode, trace=True)
    row = {"exp": "E1", "sender": kind, "z": zmode, "c": c, "seed": seed,
           **evaluate(kind, snd, obs, seed, zmode, 0.0, c), "trace": ts, "sec": round(time.time() - t0, 1)}
    print(fmt(row), flush=True)
    return row


def run_e2(kind, cond, seed, c1=0.1, c2=0.45):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    snd, obs = make(kind, seed)
    opt = torch.optim.Adam(list(snd.parameters()) + list(obs.parameters()), lr=3e-3)
    train(kind, snd, obs, opt, c1, rng, seed, "none")
    before = evaluate(kind, snd, obs, seed, "none", 0.0, c1)
    zmode = {"a": "none", "b": "type", "c": "type", "d": "belief"}[cond]
    if cond == "c":
        torch.manual_seed(1000 + seed)
        obs = Net(3, 1, nn.Sigmoid())
        opt = torch.optim.Adam(list(snd.parameters()) + list(obs.parameters()), lr=3e-3)
    ts = train(kind, snd, obs, opt, c2, rng, seed, zmode, trace=True)
    coop = np.array([t["coop"] for t in ts])
    row = {"exp": "E2", "sender": kind, "cond": cond, "seed": seed, "before": before,
           "min_coop": float(coop.min()), "end_coop": float(coop[-1]), "cum_loss": float((1 - coop).mean()),
           **{f"end_{k}": ts[-1][k] for k in ("bacc", "probe", "dp", "p_tense")},
           "trace": ts, "sec": round(time.time() - t0, 1)}
    print(fmt(row), flush=True)
    return row


def run_e3(lam, seed, c=0.1):
    t0 = time.time()
    rng = np.random.default_rng(seed)
    snd, obs = make("S_vic", seed)
    opt = torch.optim.Adam(list(snd.parameters()) + list(obs.parameters()), lr=3e-3)
    ts = train("S_vic", snd, obs, opt, c, rng, seed, "none", lam, trace=True)
    row = {"exp": "E3", "sender": "S_vic", "lam": lam, "c": c, "seed": seed,
           **evaluate("S_vic", snd, obs, seed, "none", lam, c), "trace": ts, "sec": round(time.time() - t0, 1)}
    print(fmt(row), flush=True)
    return row


def main(name):
    rows = []
    if name == "E1":
        for c in (0.1, 0.2):
            rows += [run_e1("S_mf", "none", c, s) for s in SEEDS]
        for kind, z in (("S_mf", "belief"), ("S_anx", "belief"), ("S_mf", "type"), ("S_Q", "none")):
            rows += [run_e1(kind, z, 0.2, s) for s in SEEDS]
    elif name == "E2":
        for kind in ("S_anx", "S_mf"):
            for cond in "abcd":
                rows += [run_e2(kind, cond, s) for s in SEEDS]
    elif name == "E3":
        for lam in (0.0, 0.02, 0.05, 0.1, 0.3):
            rows += [run_e3(lam, s) for s in SEEDS]
    else:
        raise ValueError(name)
    (RES / f"stage3_v20_{name}.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    if sys.argv[1] == "smoke":
        run_e1("S_mf", "none", 0.1, 99)
        run_e1("S_mf", "type", 0.2, 99)
        run_e1("S_anx", "belief", 0.2, 99)
        run_e2("S_mf", "c", 99)
        run_e3(0.1, 99)
    else:
        main(sys.argv[1])
