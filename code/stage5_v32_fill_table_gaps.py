"""Stage 5 (v32): fill the cells of the vicarious table that were not measured in v30b and v31.

Reruns the v30b and v31 conditions with the same seeds and adds evaluations at the missing time
points. Each added evaluation saves and restores the torch RNG state, so the training trajectory
is identical to the original runs; the script checks this by reproducing the recorded values.
  v30b (from the start, all senders): adds "right after" the stop.
  v31  G0-G4: adds "while given" (end of the phase with lambda = 0.3, before any stop or taper).
Usage: python stage5_v32_fill_table_gaps.py
"""
from __future__ import annotations

import json

import numpy as np
import torch

import stage3_v20 as s3
import stage5_v24_causal_branch as v24
import stage5_v31_vicarious_taper as v31

LAM, C = 0.3, 0.1
VIC = {"vic": LAM, "vic_who": "all"}


def ev(snd, obs, seed, iv):
    st = torch.get_rng_state()
    out = v24.evaluate(snd, obs, seed, iv)
    torch.set_rng_state(st)
    return out


def run_v30b(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    snd, obs = s3.make("S_vic", seed)
    opt = torch.optim.Adam(list(snd.parameters()) + list(obs.parameters()), lr=3e-3)
    s3.train("S_vic", snd, obs, opt, C, rng, seed, "none", LAM)
    before = ev(snd, obs, seed, VIC)
    right = ev(snd, obs, seed, {})
    v24.train(snd, obs, opt, rng, {}, v24.AFTER)
    after = ev(snd, obs, seed, {})
    return {"seed": seed, "before_dp": before["dp"], "right_dp": right["dp"], "after_dp": after["dp"]}


def run_v31(seed: int, cond: str) -> dict:
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    snd, obs = s3.make("S_vic", seed)
    opt = torch.optim.Adam(list(snd.parameters()) + list(obs.parameters()), lr=3e-3)
    if cond in ("G0", "G3"):
        v24.train(snd, obs, opt, rng, {"vic": LAM}, 400)
        given = ev(snd, obs, seed, VIC)
        if cond == "G3":
            v24.train(snd, obs, opt, rng, {"withhold_default": True}, 200)
    else:
        v24.train(snd, obs, opt, rng, {"vic": LAM}, 200)
        given = ev(snd, obs, seed, VIC)
        if cond == "G4":
            opt = torch.optim.Adam(list(snd.parameters()) + list(obs.parameters()), lr=3e-3)
        for lam in v31.TAPER:
            iv = {"vic": lam} if lam > 0 else {}
            if cond in ("G2", "G4"):
                iv["withhold_default"] = True
            v24.train(snd, obs, opt, rng, iv, v31.CH)
    end = ev(snd, obs, seed, {})
    v24.train(snd, obs, opt, rng, {}, 300)
    post = ev(snd, obs, seed, {})
    return {"cond": cond, "seed": seed, "given_dp": given["dp"], "end_dp": end["dp"], "post_dp": post["dp"]}


if __name__ == "__main__":
    old30 = {r["seed"]: r for r in json.loads((s3.RES / "stage5_v30b_prevent_then_stop.json").read_text())}
    old31 = {(r["cond"], r["seed"]): r for r in json.loads((s3.RES / "stage5_v31_vicarious_taper.json").read_text())}
    rows30 = [run_v30b(sd) for sd in s3.SEEDS]
    rows31 = [run_v31(sd, c) for c in ["G0", "G1", "G2", "G3", "G4"] for sd in s3.SEEDS]
    rep30 = max(max(abs(r["before_dp"] - old30[r["seed"]]["before_dp"]), abs(r["after_dp"] - old30[r["seed"]]["after_dp"]))
                for r in rows30)
    rep31 = max(max(abs(r["end_dp"] - old31[(r["cond"], r["seed"])]["end_dp"]),
                    abs(r["post_dp"] - old31[(r["cond"], r["seed"])]["post_dp"])) for r in rows31)
    out = {"v30b": rows30, "v31": rows31, "max_abs_diff_v30b": rep30, "max_abs_diff_v31": rep31}
    (s3.RES / "stage5_v32_fill_table_gaps.json").write_text(json.dumps(out, indent=1))
    print("reproduction max |diff|: v30b", rep30, "v31", rep31)
    print("v30b used: given", sum(r["before_dp"] >= 0.1 for r in rows30), "right after",
          sum(r["right_dp"] >= 0.1 for r in rows30), "300 later", sum(r["after_dp"] >= 0.1 for r in rows30))
    for c in ["G0", "G1", "G2", "G3", "G4"]:
        rs = [r for r in rows31 if r["cond"] == c]
        print(c, "used: given", sum(r["given_dp"] >= 0.1 for r in rs), "end", sum(r["end_dp"] >= 0.1 for r in rs),
              "post", sum(r["post_dp"] >= 0.1 for r in rs), "median given dp", round(float(np.median([r["given_dp"] for r in rs])), 3))
