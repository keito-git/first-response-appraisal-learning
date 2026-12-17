"""Stage 6 (v28): overlapping appraisal distributions and an independent replication of v22 c=0.15.

Pre-registered in 理論メモ_v13_評価の重なりと独立再現_20261217.md (2026-12-17, before running).
Reuses stage4_v22_two_reasons with a replaced kind sampler.

Usage: python stage6_v28_overlap.py smoke | main
"""
from __future__ import annotations

import json
import sys

import numpy as np

import stage3_v20 as S
import stage4_v22_two_reasons as v22

CONDS = {  # name: (c, (p_safe, p_F, p_G), F g-range, G g-range)
    "R1": (0.15, (0.5, 0.15, 0.35), (1.3, 2.0), (0.7, 1.0)),
    "R2": (0.10, (0.5, 0.25, 0.25), (1.3, 2.0), (0.7, 1.0)),
    "O1": (0.15, (0.5, 0.25, 0.25), (1.0, 2.0), (0.7, 1.3)),
    "O2": (0.15, (0.5, 0.25, 0.25), (0.7, 2.0), (0.7, 2.0)),
}


def make_sampler(props, f_rng, g_rng):
    def sample_kinds(n, rng):
        u = rng.random(n)
        kind = np.where(u < props[0], 0, np.where(u < props[0] + props[1], 1, 2))
        g = np.where(kind == 0, rng.uniform(1.3, 2.0, n),
                     np.where(kind == 1, rng.uniform(*f_rng, n), rng.uniform(*g_rng, n)))
        return kind, g
    return sample_kinds


def run(name, sk, seed):
    c, props, f_rng, g_rng = CONDS[name]
    v22.sample_kinds = make_sampler(props, f_rng, g_rng)
    row = v22.run(sk, c, seed)
    row["cond"] = name
    return row


def main(mode):
    if mode == "smoke":
        for name in CONDS:
            run(name, "S_mf", 99)
        return
    rows = [run(n, sk, sd) for n in CONDS for sk in ("S_mf", "S_cnt") for sd in S.SEEDS]
    (S.RES / "stage6_v28_overlap.json").write_text(json.dumps(rows, indent=1))
    for n in CONDS:
        a = sorted([r for r in rows if r["cond"] == n and r["sender"] == "S_mf"], key=lambda r: r["seed"])
        b = sorted([r for r in rows if r["cond"] == n and r["sender"] == "S_cnt"], key=lambda r: r["seed"])
        print(n, "S_mf delta", round(float(np.median([r["delta"] for r in a])), 2),
              "S_cnt delta", round(float(np.median([r["delta"] for r in b])), 2),
              "welf", round(float(np.median([r["welfare"] for r in a])), 3), round(float(np.median([r["welfare"] for r in b])), 3),
              "pairs", sum(x["welfare"] > y["welfare"] for x, y in zip(a, b)))


if __name__ == "__main__":
    main(sys.argv[1])
