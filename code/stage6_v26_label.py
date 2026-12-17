"""Stage 6 (v26): a non-appraisal label with matched information.

Pre-registered in 理論メモ_v11_感情でない信号との比較_20261217.md (2026-12-17, before running).
The sender's extra input is (1-g)T - R + sd * N(0,1), drawn once per interaction and never
updated; trained from scratch at c = 0.1 with the v24 simulator.

Usage: python stage6_v26_label.py smoke | main
"""
from __future__ import annotations

import json
import sys

import numpy as np
import torch

import stage3_v20 as s3
import stage5_v24_causal_branch as v24

SDS = {"L1": 1.0, "L2": 2.0, "L3": 3.0, "L4": 4.0, "L5": 5.0}


def run(name: str, seed: int) -> dict:
    iv = {"label_sd": SDS[name]}
    rng = np.random.default_rng(seed)
    snd, obs = s3.make("S_mf", seed)
    opt = torch.optim.Adam(list(snd.parameters()) + list(obs.parameters()), lr=3e-3)
    v24.train(snd, obs, opt, rng, iv, 400)
    row = {"cond": name, "sd": SDS[name], "seed": seed, **v24.evaluate(snd, obs, seed, iv)}
    row["used"] = bool(row["dp"] >= 0.1)
    print(s3.fmt(row), flush=True)
    return row


def main(mode: str) -> None:
    if mode == "smoke":
        run("L2", 99)
        run("L4", 99)
        return
    rows = [run(n, sd) for n in SDS for sd in s3.SEEDS]
    (s3.RES / "stage6_v26_label.json").write_text(json.dumps(rows, indent=1))
    for n in SDS:
        rs = [r for r in rows if r["cond"] == n]
        print(n, "dp_med", round(float(np.median([r["dp"] for r in rs])), 3), "used", sum(r["used"] for r in rs),
              "coop_min", round(min(r["coop"] for r in rs), 3))


if __name__ == "__main__":
    main(sys.argv[1])
