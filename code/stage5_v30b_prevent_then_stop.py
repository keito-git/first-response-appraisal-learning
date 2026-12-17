"""Stage 5 (v30b): vicarious appraisal from the start (prevention), then stopped.

Pre-registered in 理論メモ_v15_罠の後の他者の経験_20261217.md section 6 (before running).
Usage: python stage5_v30b_prevent_then_stop.py smoke | main
"""
from __future__ import annotations

import json
import sys

import numpy as np
import torch

import stage3_v20 as s3
import stage5_v24_causal_branch as v24

LAM, C = 0.3, 0.1


def run(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    snd, obs = s3.make("S_vic", seed)
    opt = torch.optim.Adam(list(snd.parameters()) + list(obs.parameters()), lr=3e-3)
    s3.train("S_vic", snd, obs, opt, C, rng, seed, "none", LAM)
    before = v24.evaluate(snd, obs, seed, {"vic": LAM, "vic_who": "all"})
    v24.train(snd, obs, opt, rng, {}, v24.AFTER)
    after = v24.evaluate(snd, obs, seed, {})
    row = {"seed": seed, **{f"before_{k}": v for k, v in before.items()}, **{f"after_{k}": v for k, v in after.items()}}
    print(s3.fmt(row), flush=True)
    return row


if __name__ == "__main__":
    if sys.argv[1] == "smoke":
        run(99)
    else:
        rows = [run(sd) for sd in s3.SEEDS]
        (s3.RES / "stage5_v30b_prevent_then_stop.json").write_text(json.dumps(rows, indent=1))
        print("before used", sum(r["before_dp"] >= 0.1 for r in rows), "after used", sum(r["after_dp"] >= 0.1 for r in rows),
              "after coop", round(float(np.median([r["after_coop"] for r in rows])), 3))
