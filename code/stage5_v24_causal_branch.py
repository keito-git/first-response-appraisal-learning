"""Stage 5 (v24): causal branching interventions on the double-trap cycle.

Pre-registered in 理論メモ_v9_循環の因果的介入_20261217.md (2026-12-17, before running).
S_mf sender, observer without extra input, c = 0.1. Train 100 iterations (the trap has
formed by then in v20), save the full state, then branch into five continuations of
300 iterations that differ in one link of the cycle only:
  B0  no intervention
  B1  p_fix   : the environment reassures with probability 0.5 (observer's own p ignored
                for the draw; its training loss is unchanged)
  B2  eps_def : vulnerable senders get extra own-defection experience with prob 0.1 per
                period (no effect on cooperation or on the observer)
  B3  true_q  : the sender's appraisal Q-hat is set to the exact Q(D) - R
  B4  true_q + block : as B3, but the message is produced with the appraisal input zeroed
Each branch is evaluated with its intervention on (eval_on) and off (eval_off).

Usage: python stage5_v24_causal_branch.py smoke | main | b
"""
from __future__ import annotations

import copy
import json
import sys
import time

import numpy as np
import torch

import stage3_v20 as s3

C, BRANCH_AT, AFTER = 0.1, 100, 300
BRANCHES = {"B0": {}, "B1_p70": {"p_fix": 0.7}, "B1_p50": {"p_fix": 0.5}, "B1_p20": {"p_fix": 0.2},
            "B1_p00": {"p_fix": 0.0}, "B2_e05": {"eps_def": 0.05}, "B2_e10": {"eps_def": 0.1},
            "B2_e20": {"eps_def": 0.2}, "B2_e40": {"eps_def": 0.4},
            "B3": {"true_q": True}, "B4": {"true_q": True, "block": True}}
# dose levels of B1/B2 added after the seed-99 smoke run (disclosed in 理論メモ_v9 §4)
BRANCHES_B = {  # v24b, pre-registered after v24 (理論メモ_v9 §6)
    "B5": {"true_q": True, "only": "safe"}, "B6": {"true_q": True, "only": "vuln"},
    "B6r": {"true_q": True, "only": "vuln", "reinit_obs": True, "reset_opt": True},
    "B6o": {"true_q": True, "only": "vuln", "reset_opt": True},
    "B3r": {"true_q": True, "reinit_obs": True, "reset_opt": True}}
BRANCHES_V = {  # v30, pre-registered in 理論メモ_v15 (after external review 7)
    "V0": {"persist": True},
    "Vvuln": {"vic": 0.3, "vic_who": "vuln", "persist": True},
    "Vsafe": {"vic": 0.3, "vic_who": "safe", "persist": True},
    "Vall": {"vic": 0.3, "vic_who": "all", "persist": True},
    "Vvuln_r": {"vic": 0.3, "vic_who": "vuln", "reinit_obs": True, "reset_opt": True, "persist": True}}


def simulate(snd, obs, n_ep, rng, iv, record=False, probe=False):
    g = rng.uniform(s3.G_LO, s3.G_HI, n_ep)
    vuln = g < s3.G_CUT
    a_true = (1 - g) * s3.T - s3.R
    qhat = a_true.copy() if iv.get("true_q") else np.zeros(n_ep)
    if "label_sd" in iv:  # v26: non-appraisal label drawn once per interaction, never updated
        qhat = a_true + iv["label_sd"] * rng.standard_normal(n_ep)
    if iv.get("only") == "safe":
        qhat = np.where(vuln, 0.0, qhat)
    elif iv.get("only") == "vuln":
        qhat = np.where(vuln, qhat, 0.0)
    n_def = np.zeros(n_ep)
    n_coop = np.zeros(n_ep)
    sum_m = {0: np.zeros((n_ep, 2)), 1: np.zeros((n_ep, 2))}
    cnt = {0: np.zeros(n_ep), 1: np.zeros(n_ep)}
    hid_sum, hid_cnt = np.zeros((n_ep, 32)), np.zeros(n_ep)
    p_sum, p_cnt = np.zeros(n_ep), np.zeros(n_ep)
    states = []
    for _ in range(s3.N_PER):
        tense = rng.random(n_ep) < s3.RHO
        e = qhat / 5.0
        x = np.stack([tense.astype(np.float32), e.astype(np.float32)], -1)
        x_msg = x.copy()
        if iv.get("block"):
            x_msg[:, 1] = 0.0
        z = np.zeros(n_ep, dtype=np.float32)
        if record:
            states.append(np.concatenate([x_msg, z[:, None], g[:, None], tense[:, None]], 1))
        with torch.no_grad():
            m = snd(torch.from_numpy(x_msg)).numpy() + s3.SIGMA * rng.standard_normal((n_ep, 2))
            oin = torch.from_numpy(np.concatenate([m, z[:, None]], 1).astype(np.float32))
            p = obs(oin).numpy()[:, 0]
            if probe:
                h = obs.hidden(oin).numpy()
                hid_sum[tense] += h[tense]
                hid_cnt[tense] += 1
        p_sum[tense] += p[tense]
        p_cnt[tense] += 1
        p_env = np.full(n_ep, iv["p_fix"]) if "p_fix" in iv else p
        if iv.get("withhold_default"):  # v31: environment withholds reassurance from senders at the default
            p_env = np.where(qhat == 0.0, 0.0, p_env)
        reassure = rng.random(n_ep) < p_env
        defect = vuln & tense & ~reassure
        n_def += defect
        n_coop += ~defect
        for k in (0, 1):
            sel = tense == bool(k)
            sum_m[k][sel] += m[sel]
            cnt[k][sel] += 1
        if not iv.get("true_q") and "label_sd" not in iv:
            learn = defect.copy()
            if iv.get("eps_def", 0) > 0:
                learn |= vuln & (rng.random(n_ep) < iv["eps_def"])
            qhat = np.where(learn, qhat + s3.ALPHA * (a_true - qhat), qhat)
            if iv.get("vic", 0) > 0:  # v30: vicarious re-appraisal for the selected types
                who = {"all": np.ones(n_ep, bool), "vuln": vuln, "safe": ~vuln}[iv.get("vic_who", "all")]
                see = who & (rng.random(n_ep) < iv["vic"])
                u = s3.T + s3.VIC_NOISE * rng.standard_normal(n_ep)
                xg = s3.T + s3.VIC_NOISE * rng.standard_normal(n_ep)
                qhat = np.where(see, qhat + s3.ALPHA * ((u - g * xg - s3.R) - qhat), qhat)
    feats = [n_def[:, None]] + [sum_m[k] / np.maximum(cnt[k], 1)[:, None] for k in (0, 1)]
    pt = p_sum / np.maximum(p_cnt, 1)
    has_t = p_cnt > 0
    out = {"X": np.concatenate(feats, 1), "y": vuln, "coop": float(n_coop.mean() / s3.N_PER),
           "p_tense": float(p_sum.sum() / max(p_cnt.sum(), 1)),
           "dp": float(pt[has_t & vuln].mean() - pt[has_t & ~vuln].mean()),
           "app_err": float(np.mean(np.abs(qhat[vuln] - a_true[vuln]) / np.abs(a_true[vuln]))),
           "H": hid_sum / np.maximum(hid_cnt, 1)[:, None], "has_t": has_t}
    if record:
        out["states"] = np.concatenate(states, 0).astype(np.float32)
    return out


def evaluate(snd, obs, seed, iv, n=2000):
    rng = np.random.default_rng(10_000 + seed)
    tr = simulate(snd, obs, n, rng, iv, probe=True)
    te = simulate(snd, obs, n, rng, iv, probe=True)
    gen = s3._bacc(tr["X"], tr["y"], te["X"], te["y"])
    mt, me = tr["has_t"], te["has_t"]
    acq = 0.5 if np.allclose(tr["H"][mt].std(0), 0) else s3._bacc(tr["H"][mt], tr["y"][mt], te["H"][me], te["y"][me])
    return {"bacc": gen, "probe": acq, "dp": te["dp"], "coop": te["coop"], "p_tense": te["p_tense"],
            "app_err": te["app_err"]}


def train(snd, obs, opt, rng, iv, iters):
    states = None
    for it in range(iters):
        if it % 25 == 0:
            states = torch.from_numpy(simulate(snd, obs, 256, rng, iv, record=True)["states"])
        s = states[torch.randint(0, states.shape[0], (1024,))]
        x, z, g, tense = s[:, :2], s[:, 2:3], s[:, 3], s[:, 4]
        m = snd(x) + s3.SIGMA * torch.randn(len(x), 2)
        p = obs(torch.cat([m, z], 1))[:, 0]
        vuln = (g < s3.G_CUT).float()
        coop = torch.where(tense > 0.5, p + (1 - p) * (1 - vuln), torch.ones_like(p))
        loss = -(coop - C * p).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()


def run_seed(seed: int, branches: dict | None = None) -> list[dict]:
    branches = BRANCHES if branches is None else branches
    t0 = time.time()
    rng = np.random.default_rng(seed)
    snd, obs = s3.make("S_mf", seed)
    opt = torch.optim.Adam(list(snd.parameters()) + list(obs.parameters()), lr=3e-3)
    train(snd, obs, opt, rng, {}, BRANCH_AT)
    at_branch = evaluate(snd, obs, seed, {})
    saved = (copy.deepcopy(snd), copy.deepcopy(obs), copy.deepcopy(opt.state_dict()), rng.bit_generator.state)
    rows = []
    for name, iv in branches.items():
        sd, ob = copy.deepcopy(saved[0]), copy.deepcopy(saved[1])
        if iv.get("reinit_obs"):
            torch.manual_seed(1000 + seed)
            ob = s3.Net(3, 1, torch.nn.Sigmoid())
        op = torch.optim.Adam(list(sd.parameters()) + list(ob.parameters()), lr=3e-3)
        if not iv.get("reset_opt"):
            op.load_state_dict(copy.deepcopy(saved[2]))
        r = np.random.default_rng()
        r.bit_generator.state = saved[3]
        torch.manual_seed(5000 + seed)
        train(sd, ob, op, r, iv, AFTER)
        row = {"seed": seed, "branch": name, "at_branch": at_branch,
               **{f"on_{k}": v for k, v in evaluate(sd, ob, seed, iv).items()},
               **{f"off_{k}": v for k, v in evaluate(sd, ob, seed, {}).items()},
               "sec": round(time.time() - t0, 1)}
        if iv.get("persist"):  # v30: keep training with the intervention removed, then evaluate
            train(sd, ob, op, r, {}, AFTER)
            row.update({f"post_{k}": v for k, v in evaluate(sd, ob, seed, {}).items()})
        print(s3.fmt(row), flush=True)
        rows.append(row)
    return rows


def main(mode: str) -> None:
    if mode == "smoke":
        run_seed(99)
        return
    if mode == "smoke_vic":
        run_seed(99, BRANCHES_V)
        return
    if mode == "vic":  # v30 (理論メモ_v15)
        branches, out = BRANCHES_V, "stage5_v30_vicarious_after_trap.json"
    elif mode == "b":
        branches, out = BRANCHES_B, "stage5_v24b_default.json"
    else:
        branches, out = BRANCHES, "stage5_v24_causal_branch.json"
    rows = [r for sd in s3.SEEDS for r in run_seed(sd, branches)]
    (s3.RES / out).write_text(json.dumps(rows, indent=1))
    for name in branches:
        rs = [r for r in rows if r["branch"] == name]
        print(name, "used_on", sum(r["on_dp"] >= 0.1 for r in rs), "used_off", sum(r["off_dp"] >= 0.1 for r in rs),
              "err_on", round(float(np.median([r["on_app_err"] for r in rs])), 3),
              "probe_on", round(float(np.median([r["on_probe"] for r in rs])), 3),
              "used_post", sum(r.get("post_dp", 0) >= 0.1 for r in rs),
              "coop_post", round(float(np.median([r.get("post_coop", np.nan) for r in rs])), 3))


if __name__ == "__main__":
    main(sys.argv[1])
