"""Stage 5 (v31): gradual withdrawal of vicarious experience, with and without a change of the
default response. Recorded before running in 理論メモ_v16_他者の経験の漸減_20261217.md.
Usage: python stage5_v31_vicarious_taper.py smoke | main
"""
from __future__ import annotations

import json
import sys

import numpy as np
import torch

import stage3_v20 as s3
import stage5_v24_causal_branch as v24

LAM, C, CH = 0.3, 0.1, 25
TAPER = [LAM * (1 - k / 8) for k in range(1, 9)]  # 8 chunks of 25 updates: 0.2625 ... 0


def run(seed: int, cond: str) -> dict:
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    snd, obs = s3.make("S_vic", seed)
    opt = torch.optim.Adam(list(snd.parameters()) + list(obs.parameters()), lr=3e-3)
    if cond == "G0":
        v24.train(snd, obs, opt, rng, {"vic": LAM}, 400)
    elif cond in ("G1", "G2", "G4"):
        v24.train(snd, obs, opt, rng, {"vic": LAM}, 200)
        if cond == "G4":  # added after the seed-99 smoke run (理論メモ_v16): reset the optimizer state
            opt = torch.optim.Adam(list(snd.parameters()) + list(obs.parameters()), lr=3e-3)
        for lam in TAPER:
            iv = {"vic": lam} if lam > 0 else {}
            if cond in ("G2", "G4"):
                iv["withhold_default"] = True
            v24.train(snd, obs, opt, rng, iv, CH)
    elif cond == "G3":
        v24.train(snd, obs, opt, rng, {"vic": LAM}, 400)
        v24.train(snd, obs, opt, rng, {"withhold_default": True}, 200)
    end = v24.evaluate(snd, obs, seed, {})
    v24.train(snd, obs, opt, rng, {}, 300)
    post = v24.evaluate(snd, obs, seed, {})
    row = {"cond": cond, "seed": seed, **{f"end_{k}": v for k, v in end.items()},
           **{f"post_{k}": v for k, v in post.items()}}
    print(s3.fmt(row), flush=True)
    return row


if __name__ == "__main__":
    conds = ["G0", "G1", "G2", "G3", "G4"]
    if sys.argv[1] == "smoke":
        for c in conds:
            run(99, c)
    else:
        rows = [run(sd, c) for c in conds for sd in s3.SEEDS]
        (s3.RES / "stage5_v31_vicarious_taper.json").write_text(json.dumps(rows, indent=1))
        for c in conds:
            rs = [r for r in rows if r["cond"] == c]
            print(c, "used_end", sum(r["end_dp"] >= 0.1 for r in rs), "used_post", sum(r["post_dp"] >= 0.1 for r in rs),
                  "dp_post", round(float(np.median([r["post_dp"] for r in rs])), 3),
                  "coop_post", round(float(np.median([r["post_coop"] for r in rs])), 3),
                  "p_tense_post", round(float(np.median([r["post_p_tense"] for r in rs])), 3))
