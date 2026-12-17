"""Stage 5 (v25): do the main results survive other learners?

Pre-registered in 理論メモ_v10_異なる学習者_20261217.md (2026-12-17, before running).
Part A: the v20 networks trained with other optimisers / learning rates.
Part B: a non-gradient, count-based observer (Bayesian readout per message bin) with a
        fixed sender code (message = binned appraisal); initial reassurance p0 varies.

Usage: python stage5_v25_learners.py smoke | A | B | C
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import torch

import stage3_v20 as s3

C = 0.1
OPTS = {"sgd": (torch.optim.SGD, 5.0), "adam_lo": (torch.optim.Adam, 1e-3), "adam_hi": (torch.optim.Adam, 1e-2)}
SENDERS_A = (("S_mf", 0.0), ("S_Q", 0.0), ("S_vic", 0.3))


def run_a(opt_name: str, kind: str, lam: float, seed: int) -> dict:
    t0 = time.time()
    rng = np.random.default_rng(seed)
    snd, obs = s3.make(kind, seed)
    cls, lr = OPTS[opt_name]
    opt = cls(list(snd.parameters()) + list(obs.parameters()), lr=lr)
    s3.train(kind, snd, obs, opt, C, rng, seed, "none", lam)
    row = {"part": "A", "opt": opt_name, "sender": kind, "lam": lam, "seed": seed,
           **s3.evaluate(kind, snd, obs, seed, "none", lam, C), "sec": round(time.time() - t0, 1)}
    row["used"] = bool(row["dp"] >= 0.1)
    print(s3.fmt(row), flush=True)
    return row


# ---------------- Part B: count-based observer ----------------
BIN_W, TAU, DECAY, ITERS_B, EP_B = 0.5, 0.02, 0.8, 100, 256


def bins_of(q: np.ndarray) -> np.ndarray:
    """Default bin (exactly zero appraisal) is -1; others are rounded appraisal bins."""
    b = np.floor(q / BIN_W).astype(int) + 1000
    return np.where(q == 0.0, -1, b)


def sim_b(kind, lam, pol, p0, n_ep, rng, collect):
    g = rng.uniform(s3.G_LO, s3.G_HI, n_ep)
    vuln = g < s3.G_CUT
    a_true = (1 - g) * s3.T - s3.R
    qhat = a_true.copy() if kind == "S_Q" else np.zeros(n_ep)
    rec_b, rec_v = [], []
    p_sum, p_cnt, n_coop = np.zeros(n_ep), np.zeros(n_ep), np.zeros(n_ep)
    for _ in range(s3.N_PER):
        tense = rng.random(n_ep) < s3.RHO
        b = bins_of(qhat)
        p = np.array([pol.get(int(k), p0) for k in b])
        p_sum[tense] += p[tense]
        p_cnt[tense] += 1
        if collect:
            rec_b.append(b[tense])
            rec_v.append(vuln[tense])
        reassure = rng.random(n_ep) < p
        defect = vuln & tense & ~reassure
        n_coop += ~defect
        if kind != "S_Q":
            qhat = np.where(defect, qhat + s3.ALPHA * (a_true - qhat), qhat)
            if lam > 0:
                see = rng.random(n_ep) < lam
                u = s3.T + s3.VIC_NOISE * rng.standard_normal(n_ep)
                xg = s3.T + s3.VIC_NOISE * rng.standard_normal(n_ep)
                qhat = np.where(see, qhat + s3.ALPHA * ((u - g * xg - s3.R) - qhat), qhat)
    pt = p_sum / np.maximum(p_cnt, 1)
    has_t = p_cnt > 0
    out = {"coop": float(n_coop.mean() / s3.N_PER), "p_tense": float(p_sum.sum() / max(p_cnt.sum(), 1)),
           "dp": float(pt[has_t & vuln].mean() - pt[has_t & ~vuln].mean()),
           "default_share": float(np.mean(bins_of(qhat) == -1))}
    if collect:
        out["b"], out["v"] = np.concatenate(rec_b), np.concatenate(rec_v)
    return out


def run_b(kind: str, lam: float, p0: float, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    pol: dict[int, float] = {}
    n_cnt: dict[int, float] = {}
    v_cnt: dict[int, float] = {}
    for _ in range(ITERS_B):
        d = sim_b(kind, lam, pol, p0, EP_B, rng, collect=True)
        for k in list(n_cnt):
            n_cnt[k] *= DECAY
            v_cnt[k] *= DECAY
        ks, inv = np.unique(d["b"], return_inverse=True)
        nn_ = np.bincount(inv)
        vv = np.bincount(inv, weights=d["v"].astype(float))
        for k, n1, v1 in zip(ks, nn_, vv):
            n_cnt[int(k)] = n_cnt.get(int(k), 0.0) + n1
            v_cnt[int(k)] = v_cnt.get(int(k), 0.0) + v1
        pol = {k: float(1 / (1 + np.exp(-((v_cnt[k] / n_cnt[k]) - C) / TAU))) for k in n_cnt if n_cnt[k] > 1}
    ev = sim_b(kind, lam, pol, p0, 2000, np.random.default_rng(10_000 + seed), collect=False)
    row = {"part": "B", "sender": kind, "lam": lam, "p0": p0, "seed": seed, **ev,
           "p_default": pol.get(-1, p0), "used": bool(ev["dp"] >= 0.1)}
    print(s3.fmt(row), flush=True)
    return row


def main(mode: str) -> None:
    if mode == "smoke":
        for o in OPTS:
            run_a(o, "S_Q", 0.0, 99)
            run_a(o, "S_mf", 0.0, 99)
        for p0 in (0.5, 0.9):
            run_b("S_mf", 0.0, p0, 99)
        return
    rows = []
    if mode == "A":
        for o in OPTS:
            for kind, lam in SENDERS_A:
                rows += [run_a(o, kind, lam, sd) for sd in s3.SEEDS]
    elif mode == "B":
        for p0 in (0.3, 0.5, 0.6, 0.7, 0.9):
            rows += [run_b("S_mf", 0.0, p0, sd) for sd in s3.SEEDS]
        rows += [run_b("S_Q", 0.0, 0.9, sd) for sd in s3.SEEDS]
        rows += [run_b("S_vic", 0.3, 0.9, sd) for sd in s3.SEEDS]
    (s3.RES / f"stage5_v25_learners_{mode}.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__" and sys.argv[1] != "C":
    main(sys.argv[1])


def run_c() -> None:
    """Part C: v24 branches B2_e40 and B6 with plain SGD (no optimiser state)."""
    import stage5_v24_causal_branch as v24
    sgd = lambda params, lr=None: torch.optim.SGD(params, lr=OPTS["sgd"][1])  # noqa: E731
    v24.torch.optim.Adam = sgd  # all optimisers inside v24 become SGD for this process
    br = {"B0": {}, "B2_e40": {"eps_def": 0.4}, "B6": {"true_q": True, "only": "vuln"},
          "B3": {"true_q": True}}
    rows = [r for sd in s3.SEEDS for r in v24.run_seed(sd, br)]
    (s3.RES / "stage5_v25_learners_C.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "C":
    run_c()
