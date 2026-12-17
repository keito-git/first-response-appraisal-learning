"""Post hoc checks requested by external review 8 (2026-12-17).

1. Per-class reassurance and value-of-information share of learned observers vs the
   Bayes-optimal observer (24 conditions of analysis_v29).
2. Expected payoff of blanket vs selective reassurance (closed form) and the payoff of
   trapped vs selective runs of the count-based observer (stage5_v25_learners_B).
3. Boundary in p0 of the deterministic expected update of the count-based observer.
Writes results/analysis_v31_review_checks.json (new file).
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
MU = (7 / 6 - 0.7) / 1.3
RHO, N = 0.3, 40


def load(name: str) -> list[dict]:
    return [json.loads(l) for l in open(RES / name) if l.startswith("{")]


def per_class() -> dict:
    v20 = load("stage3_v20_E3.log")
    v23 = load("stage5_v23_vicarious_theory.log")
    v23b = load("stage5_v23b_share_test.log")
    v26 = load("stage6_v26_label.log")
    blocks = {f"v20 lam{l}": [r for r in v20 if r["lam"] == l] for l in (0.02, 0.05, 0.1, 0.3)}
    blocks.update({n: v23[10 * i:10 * i + 10] for i, n in enumerate(["T1", "T2", "T3", "T4", "T5", "T6", "T7", "T8"])})
    blocks.update({n: v23b[10 * i:10 * i + 10] for i, n in enumerate(["U1", "U2", "U3", "U4", "U5", "U6", "U7"])})
    blocks.update({n: [r for r in v26 if r["cond"] == n] for n in ["L1", "L2", "L3", "L4", "L5"]})
    rows = []
    for r in json.load(open(RES / "analysis_v29_share_vs_bayes.json")):
        k = r["cond"].split("(")[0].split(" label")[0]
        runs = blocks[k]
        c = runs[0].get("c", 0.1)
        assert abs(np.median([x["dp"] for x in runs]) - r["dp_learned"]) < 1e-3
        # class-wise reassurance from mean reassurance and dp (vulnerable share of tense periods = MU)
        pv = float(np.median([x["p_tense"] + (1 - MU) * x["dp"] for x in runs]))
        ps = float(np.median([x["p_tense"] - MU * x["dp"] for x in runs]))
        u = lambda a, b: 1 - MU * (1 - a) - c * (MU * a + (1 - MU) * b)
        blank, full = u(1, 1), u(1, 0)
        rows.append({"cond": r["cond"], "c": c, "dp_opt": r["dp_opt"], "dp_learned": r["dp_learned"],
                     "pv_learned": pv, "pv_opt": 1 - r["b"], "ps_learned": ps, "ps_opt": 1 - r["a"],
                     "voi_share_learned": (u(pv, ps) - blank) / (full - blank),
                     "voi_share_opt": (u(1 - r["b"], 1 - r["a"]) - blank) / (full - blank)})
    used = np.array([x["dp_learned"] >= 0.1 for x in rows])
    f = lambda k: np.array([x[k] for x in rows])
    summ = {"mae_dp_all": float(np.mean(abs(f("dp_opt") - f("dp_learned")))),
            "mae_dp_used": float(np.mean(abs(f("dp_opt") - f("dp_learned"))[used])),
            "mae_pv_used": float(np.mean(abs(f("pv_learned") - f("pv_opt"))[used])),
            "mae_ps_used": float(np.mean(abs(f("ps_learned") - f("ps_opt"))[used])),
            "mae_voi_used": float(np.mean(abs(f("voi_share_learned") - f("voi_share_opt"))[used])),
            "median_voi_learned_used": float(np.median(f("voi_share_learned")[used])),
            "median_voi_opt_used": float(np.median(f("voi_share_opt")[used]))}
    return {"rows": rows, "summary": summ}


def payoff() -> dict:
    d = 1 - (1 - RHO) ** N
    out = {"pi_u00": MU * d / (MU * d + (1 - MU) * N * RHO)}
    for c in (0.05, 0.1, 0.2, 0.3):
        out[f"c{c}"] = {"blanket": 1 - RHO * c, "selective": 1 - MU * d / N - c * MU * (N * RHO - d) / N}
    runs = load("stage5_v25_learners_B.log")
    for used in (True, False):
        s = [r for r in runs if r["sender"] == "S_mf" and r["lam"] == 0 and r["used"] == used]
        out[f"count_obs_{'selective' if used else 'trap'}"] = {
            "n": len(s), "payoff": float(np.mean([r["coop"] - 0.1 * RHO * r["p_tense"] for r in s]))}
    return out


def count_boundary(c: float = 0.1, tau: float = 0.02, decay: float = 0.8, iters: int = 100) -> float:
    S = lambda s: N if s >= 1 else (1 - s ** N) / (1 - s)
    sig = lambda x: 1 / (1 + np.exp(-x))

    def final_p(p0: float) -> float:
        p, nv, nt = p0, 0.0, 0.0
        for _ in range(iters):
            mv = MU * S(1 - RHO * (1 - p))
            nv, nt = decay * nv + mv, decay * nt + mv + (1 - MU) * N
            p = sig((nv / nt - c) / tau)
        return p

    lo, hi = 0.0, 1.0
    for _ in range(50):
        m = (lo + hi) / 2
        lo, hi = (lo, m) if final_p(m) > 0.5 else (m, hi)
    return hi


if __name__ == "__main__":
    out = {"per_class": per_class(), "payoff": payoff(), "count_boundary_p0": count_boundary()}
    json.dump(out, open(RES / "analysis_v31_review_checks.json", "w"), indent=1)
    print(json.dumps(out["per_class"]["summary"], indent=1))
    print(json.dumps(out["payoff"], indent=1))
    print("count boundary", round(out["count_boundary_p0"], 3))
