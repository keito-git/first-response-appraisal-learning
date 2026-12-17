"""Stage 5 (v31b): count-based observer (no gradient, no saturation) under abrupt or gradual
withdrawal of vicarious experience, with and without withholding reassurance at the default.
Recorded before running in 理論メモ_v16_他者の経験の漸減_20261217.md (v31b section).
Usage: python stage5_v31b_count_taper.py smoke | main
"""
from __future__ import annotations

import json
import sys

import numpy as np

import stage3_v20 as s3
import stage5_v25_learners as v25

C, LAM, P0 = 0.1, 0.3, 0.5
TAPER = [LAM * (1 - k / 8) for k in range(1, 9)]


def sim(lam, pol, n_ep, rng, collect, withhold=False):
    """Copy of v25.sim_b for the vicarious sender, plus an environment that can withhold
    reassurance from senders at the default (the observer's policy is unchanged)."""
    g = rng.uniform(s3.G_LO, s3.G_HI, n_ep)
    vuln = g < s3.G_CUT
    a_true = (1 - g) * s3.T - s3.R
    qhat = np.zeros(n_ep)
    rec_b, rec_v = [], []
    p_sum, p_cnt, n_coop = np.zeros(n_ep), np.zeros(n_ep), np.zeros(n_ep)
    for _ in range(s3.N_PER):
        tense = rng.random(n_ep) < s3.RHO
        b = v25.bins_of(qhat)
        p = np.array([pol.get(int(k), P0) for k in b])
        p_sum[tense] += p[tense]
        p_cnt[tense] += 1
        if collect:
            rec_b.append(b[tense])
            rec_v.append(vuln[tense])
        p_env = np.where(b == -1, 0.0, p) if withhold else p
        reassure = rng.random(n_ep) < p_env
        defect = vuln & tense & ~reassure
        n_coop += ~defect
        qhat = np.where(defect, qhat + s3.ALPHA * (a_true - qhat), qhat)
        if lam > 0:
            see = rng.random(n_ep) < lam
            u = s3.T + s3.VIC_NOISE * rng.standard_normal(n_ep)
            xg = s3.T + s3.VIC_NOISE * rng.standard_normal(n_ep)
            qhat = np.where(see, qhat + s3.ALPHA * ((u - g * xg - s3.R) - qhat), qhat)
    pt = p_sum / np.maximum(p_cnt, 1)
    has_t = p_cnt > 0
    out = {"coop": float(n_coop.mean() / s3.N_PER), "p_tense": float(p_sum.sum() / max(p_cnt.sum(), 1)),
           "dp": float(pt[has_t & vuln].mean() - pt[has_t & ~vuln].mean())}
    if collect:
        out["b"], out["v"] = np.concatenate(rec_b), np.concatenate(rec_v)
    return out


class Observer:
    def __init__(self):
        self.pol, self.n, self.v = {}, {}, {}

    def update(self, d):
        for k in list(self.n):
            self.n[k] *= v25.DECAY
            self.v[k] *= v25.DECAY
        ks, inv = np.unique(d["b"], return_inverse=True)
        for k, n1, v1 in zip(ks, np.bincount(inv), np.bincount(inv, weights=d["v"].astype(float))):
            self.n[int(k)] = self.n.get(int(k), 0.0) + n1
            self.v[int(k)] = self.v.get(int(k), 0.0) + v1
        self.pol = {k: float(1 / (1 + np.exp(-((self.v[k] / self.n[k]) - C) / v25.TAU)))
                    for k in self.n if self.n[k] > 1}


def run(seed: int, cond: str) -> dict:
    rng = np.random.default_rng(seed)
    ob = Observer()
    sched = [(LAM, False)] * 50
    if cond == "H1":
        sched += [(l, False) for l in TAPER for _ in range(5)]
    elif cond == "H2":
        sched += [(l, True) for l in TAPER for _ in range(5)]
    elif cond == "H3":
        sched += [(0.0, True)] * 40
    for lam, wh in sched:
        ob.update(sim(lam, ob.pol, v25.EP_B, rng, True, wh))
    end = sim(0.0, ob.pol, 2000, np.random.default_rng(10_000 + seed), False)
    end_default = ob.pol.get(-1, P0)
    for _ in range(50):
        ob.update(sim(0.0, ob.pol, v25.EP_B, rng, True))
    post = sim(0.0, ob.pol, 2000, np.random.default_rng(20_000 + seed), False)
    row = {"cond": cond, "seed": seed, "end_p_default": end_default, "post_p_default": ob.pol.get(-1, P0),
           **{f"end_{k}": v for k, v in end.items()}, **{f"post_{k}": v for k, v in post.items()}}
    print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in row.items()}), flush=True)
    return row


if __name__ == "__main__":
    conds = ["H0", "H1", "H2", "H3"]
    if sys.argv[1] == "smoke":
        for c in conds:
            run(99, c)
    else:
        rows = [run(sd, c) for c in conds for sd in s3.SEEDS]
        (s3.RES / "stage5_v31b_count_taper.json").write_text(json.dumps(rows, indent=1))
        for c in conds:
            rs = [r for r in rows if r["cond"] == c]
            print(c, "used_post", sum(r["post_dp"] >= 0.1 for r in rs),
                  "p_default_end", round(float(np.median([r["end_p_default"] for r in rs])), 3),
                  "p_default_post", round(float(np.median([r["post_p_default"] for r in rs])), 3),
                  "coop_post", round(float(np.median([r["post_coop"] for r in rs])), 3),
                  "dp_post", round(float(np.median([r["post_dp"] for r in rs])), 3))
