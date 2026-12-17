"""Stage 6 (v27): why does a belief-holding observer end in the trap? Input geometry test.

Pre-registered in 理論メモ_v12_記憶で罠が強まる原因_20261217.md (2026-12-17, before running).
S_mf sender, c = 0.2, the observer gets its exact Bayes belief b in one of four encodings.

Usage: python stage6_v27_belief_code.py smoke | main
"""
from __future__ import annotations

import json
import sys

import numpy as np
import torch
import torch.nn as nn

import stage3_v20 as s3

C = 0.2
CODES = ("M0", "M1", "M2", "M3")


def encode(b: np.ndarray, code: str) -> np.ndarray:
    unin = (b > 0) & (b < 1)
    if code == "M0":
        return b[:, None]
    if code == "M1":
        return np.where(unin, -1.0, b)[:, None]
    if code == "M2":
        return np.where(unin, 2.0, b)[:, None]
    if code == "M3":
        return np.stack([unin, (~unin) & (b == 0), (~unin) & (b == 1)], 1).astype(float)
    raise ValueError(code)


def dz(code: str) -> int:
    return 3 if code == "M3" else 1


def simulate(snd, obs, code, n_ep, rng, record=False, probe=False):
    g = rng.uniform(s3.G_LO, s3.G_HI, n_ep)
    vuln = g < s3.G_CUT
    a_true = (1 - g) * s3.T - s3.R
    qhat = np.zeros(n_ep)
    b = np.full(n_ep, s3.MU_L)
    p_sum, p_cnt, n_coop = np.zeros(n_ep), np.zeros(n_ep), np.zeros(n_ep)
    hid_sum, hid_cnt = np.zeros((n_ep, 32)), np.zeros(n_ep)
    states = []
    for _ in range(s3.N_PER):
        tense = rng.random(n_ep) < s3.RHO
        x = np.stack([tense, qhat / 5.0], -1).astype(np.float32)
        z = encode(b, code).astype(np.float32)
        if record:
            states.append(np.concatenate([x, z, g[:, None], tense[:, None]], 1))
        with torch.no_grad():
            m = snd(torch.from_numpy(x)).numpy() + s3.SIGMA * rng.standard_normal((n_ep, 2))
            oin = torch.from_numpy(np.concatenate([m, z], 1).astype(np.float32))
            p = obs(oin).numpy()[:, 0]
            if probe:
                hid_sum[tense] += obs.hidden(oin).numpy()[tense]
                hid_cnt[tense] += 1
        p_sum[tense] += p[tense]
        p_cnt[tense] += 1
        reassure = rng.random(n_ep) < p
        defect = vuln & tense & ~reassure
        b = np.where(tense & ~reassure & (b > 0) & (b < 1), defect.astype(float), b)
        n_coop += ~defect
        qhat = np.where(defect, qhat + s3.ALPHA * (a_true - qhat), qhat)
    pt = p_sum / np.maximum(p_cnt, 1)
    has_t = p_cnt > 0
    out = {"coop": float(n_coop.mean() / s3.N_PER), "p_tense": float(p_sum.sum() / max(p_cnt.sum(), 1)),
           "dp": float(pt[has_t & vuln].mean() - pt[has_t & ~vuln].mean()),
           "unin_share": float(((b > 0) & (b < 1)).mean()), "y": vuln,
           "H": hid_sum / np.maximum(hid_cnt, 1)[:, None], "has_t": has_t}
    if record:
        out["states"] = np.concatenate(states, 0).astype(np.float32)
    return out


def evaluate(snd, obs, code, seed, n=2000):
    rng = np.random.default_rng(10_000 + seed)
    tr = simulate(snd, obs, code, n, rng, probe=True)
    te = simulate(snd, obs, code, n, rng, probe=True)
    mt, me = tr["has_t"], te["has_t"]
    acq = 0.5 if np.allclose(tr["H"][mt].std(0), 0) else s3._bacc(tr["H"][mt], tr["y"][mt], te["H"][me], te["y"][me])
    return {"dp": te["dp"], "coop": te["coop"], "p_tense": te["p_tense"], "unin_share": te["unin_share"], "probe": acq}


def run(code: str, seed: int, c: float | None = None, unin_w: float = 1.0) -> dict:
    global C
    if c is not None:
        C = c
    torch.manual_seed(seed)
    snd, obs = s3.Net(2, 2, nn.Tanh()), s3.Net(2 + dz(code), 1, nn.Sigmoid())
    opt = torch.optim.Adam(list(snd.parameters()) + list(obs.parameters()), lr=3e-3)
    rng = np.random.default_rng(seed)
    k = dz(code)
    trace = []
    for it in range(400):
        if it % 25 == 0:
            if it % 100 == 0:
                trace.append({"it": it, **{kk: round(v, 3) for kk, v in evaluate(snd, obs, code, seed, 500).items()}})
            states = torch.from_numpy(simulate(snd, obs, code, 256, rng, record=True)["states"])
        s = states[torch.randint(0, states.shape[0], (1024,))]
        x, z, g, tense = s[:, :2], s[:, 2:2 + k], s[:, 2 + k], s[:, 3 + k]
        m = snd(x) + s3.SIGMA * torch.randn(len(x), 2)
        p = obs(torch.cat([m, z], 1))[:, 0]
        vuln = (g < s3.G_CUT).float()
        coop = torch.where(tense > 0.5, p + (1 - p) * (1 - vuln), torch.ones_like(p))
        if code == "M3":
            unin = z[:, 0] > 0.5
        elif code == "M0":
            unin = (z[:, 0] > 0) & (z[:, 0] < 1)
        elif code == "M1":
            unin = z[:, 0] < -0.5
        else:
            unin = z[:, 0] > 1.5
        w = torch.where(unin & (tense > 0.5), torch.full_like(p, unin_w), torch.ones_like(p))
        loss = -(w * (coop - C * p)).sum() / w.sum().clamp_min(1.0)
        opt.zero_grad()
        loss.backward()
        opt.step()
    row = {"code": code, "c": C, "unin_w": unin_w, "seed": seed, **evaluate(snd, obs, code, seed), "trace": trace}
    row["used"] = bool(row["dp"] >= 0.1)
    print(s3.fmt(row), json.dumps(trace), flush=True)
    return row


def main(mode: str) -> None:
    if mode == "c":  # v27c (理論メモ_v12 §9)
        conds = [("M0", 0.0), ("M3", 0.0), ("M1", 5.0)]
        rows = [run(code, sd, 0.2, w) for code, w in conds for sd in s3.SEEDS]
        (s3.RES / "stage6_v27c_unin_grad.json").write_text(json.dumps(rows, indent=1))
        for code, w in conds:
            rs = [r for r in rows if r["code"] == code and r["unin_w"] == w]
            print(code, w, "used", sum(r["used"] for r in rs), "dp_med", round(float(np.median([r["dp"] for r in rs])), 3),
                  "pt", [round(r["p_tense"], 2) for r in rs])
        return
    if mode == "b":  # v27b (理論メモ_v12 §7)
        conds = [("M0", 0.3), ("M3", 0.3), ("M1", 0.3), ("M0", 0.4), ("M3", 0.4)]
        rows = [run(code, sd, c) for code, c in conds for sd in s3.SEEDS]
        (s3.RES / "stage6_v27b_belief_cost.json").write_text(json.dumps(rows, indent=1))
        for code, c in conds:
            rs = [r for r in rows if r["code"] == code and r["c"] == c]
            print(code, c, "used", sum(r["used"] for r in rs), "dp_med", round(float(np.median([r["dp"] for r in rs])), 3))
        return
    if mode == "smoke":
        for code in CODES:
            run(code, 99)
        return
    rows = [run(code, sd) for code in CODES for sd in s3.SEEDS]
    (s3.RES / "stage6_v27_belief_code.json").write_text(json.dumps(rows, indent=1))
    for code in CODES:
        rs = [r for r in rows if r["code"] == code]
        print(code, "used", sum(r["used"] for r in rs), "dp_med", round(float(np.median([r["dp"] for r in rs])), 3))


if __name__ == "__main__":
    main(sys.argv[1])
