"""Minimal two-type model for the new question (theory memo v4).

Game (same form as the IJCAI project): sender S defects in the old event iff
    a = (1 - g) T - R  >  -(1 - q) / q,
where q is S's belief that the observer O cooperates.
Types: g_L = 0.8 (defects at low q), g_H = 1.6 (never defects at q >= 0.2).
T = 6, R = 3. Each period the situation is "tense" (q = 0.2) with prob rho,
otherwise calm (q = 0.5). An emotion-responsive O reads S's anxiety (which
depends on q only, not on g) and reassures with prob r, turning a tense
period into a calm one.

Signals O can receive from S each period (all with Gaussian noise sigma):
  exp  : appraisal of the realised outcome (type-invariant on the cooperative path)
  int  : intention (cooperate / defect); equals the action
  cf_mf: model-free counterfactual appraisal of defecting = Q(defect),
         learned only from S's own defections (init Q0, step alpha)
  cf_mb: model-based counterfactual appraisal = (1 - g) T - R (always correct)
  pref : g itself
O is an exact Bayesian observer over the two types (prior 0.5).
We check: (P1) frozen posterior under r = 1 for exp/int, (P2) the
cooperation/identification frontier, (P3) cf_mb breaks the trap, cf_mf does not.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

T, R = 6.0, 3.0
G = {"L": 0.8, "H": 1.6}
Q_TENSE, Q_CALM = 0.2, 0.5


def defects(g: float, q: float) -> bool:
    return (1 - g) * T - R > -(1 - q) / q


def run(policy_r: float, rho: float, signal: str, n_periods: int, sigma: float,
        rng: np.random.Generator, n_runs: int = 4000, alpha: float = 0.3,
        q0: float = 0.0, explore: float = 0.0, receive: bool = True,
        respond_blind: bool = False) -> dict:
    """Return mean cooperation rate and mean posterior on the true type."""
    coop = np.zeros(n_runs)
    post_true = np.zeros((n_runs, n_periods))
    for k in range(n_runs):
        typ = "L" if k % 2 == 0 else "H"
        g = G[typ]
        logodds = 0.0  # log P(H)/P(L)
        q_mf = {"L": q0, "H": q0}  # O's model of each type's Q(defect) path
        q_true = q0
        n_coop = 0
        for t in range(n_periods):
            tense = rng.random() < rho
            if tense:
                # reassurance: emotion-based (needs receiving) or blind
                if respond_blind:
                    reassure = rng.random() < policy_r
                else:
                    reassure = receive and rng.random() < policy_r
                if explore > 0 and rng.random() < explore:
                    reassure = False
                q = Q_CALM if reassure else Q_TENSE
            else:
                q = Q_CALM
            act_def = defects(g, q)
            n_coop += 0 if act_def else 1
            # action is always observed: likelihood under each type
            ll = {}
            for ty, gg in G.items():
                ll[ty] = 1.0 if defects(gg, q) == act_def else 1e-12
            logodds += math.log(ll["H"]) - math.log(ll["L"])
            # signal
            if receive and signal != "none":
                if signal == "exp":
                    # realised-outcome appraisal: payoff of the outcome actually
                    # experienced; on cooperative outcomes it is R for both types
                    mean = {ty: (R if not defects(gg, q) else (1 - gg) * T)
                            for ty, gg in G.items()}
                elif signal == "int":
                    mean = {ty: float(defects(gg, q)) for ty, gg in G.items()}
                elif signal == "cf_mb":
                    mean = {ty: (1 - gg) * T - R for ty, gg in G.items()}
                elif signal == "pref":
                    mean = {ty: gg for ty, gg in G.items()}
                elif signal == "cf_mf":
                    mean = dict(q_mf)
                else:
                    raise ValueError(signal)
                x = mean[typ] + sigma * rng.standard_normal()
                logodds += (-(x - mean["H"]) ** 2 + (x - mean["L"]) ** 2) / (2 * sigma ** 2)
            # model-free update after the period (S updates Q(defect) only if it defected)
            if act_def:
                q_true += alpha * (((1 - g) * T - R) - q_true)
            for ty, gg in G.items():
                if defects(gg, q) and ty == typ:
                    q_mf[ty] = q_true
            # O knows each type's update rule; for the other type, Q stays
            # where its own defection history would put it (here: it did not defect
            # on this path, consistent with the observed action)
            p_h = 1 / (1 + math.exp(-max(min(logodds, 50), -50)))
            post_true[k, t] = p_h if typ == "H" else 1 - p_h
        coop[k] = n_coop / n_periods
    return {"coop": float(coop.mean()),
            "post_true_final": float(post_true[:, -1].mean()),
            "unidentified_final": float((post_true[:, -1] < 0.9).mean()),
            "post_curve": post_true.mean(0)[[0, 4, 9, 19, n_periods - 1]].tolist()}


def main() -> None:
    rng = np.random.default_rng(0)
    rho, n, sigma = 0.3, 40, 1.0
    out = {"setup": {"rho": rho, "n_periods": n, "sigma": sigma,
                     "check_types": {ty: {"q=0.5": defects(g, 0.5), "q=0.2": defects(g, 0.2)}
                                     for ty, g in G.items()}}}
    # P2 frontier: identification by action only (no signal) vs r
    out["frontier"] = []
    for r in [0.0, 0.25, 0.5, 0.75, 0.9, 1.0]:
        res = run(r, rho, "none", n, sigma, rng)
        pred_unid = (1 - rho * (1 - r)) ** n  # analytic Pr(no tense-unreassured period)
        res.update({"r": r, "pred_coop": 1 - 0.5 * rho * (1 - r),
                    "pred_unidentified": pred_unid})
        out["frontier"].append(res)
    # P1 / P3 signals at r = 1 (full emotion-based reassurance)
    out["signals_r1"] = {s: run(1.0, rho, s, n, sigma, rng)
                         for s in ["none", "exp", "int", "cf_mf", "cf_mb", "pref"]}
    # Exp-2 style: receive but do not respond / respond blindly
    out["receive_no_respond"] = run(0.0, rho, "exp", n, sigma, rng)
    out["respond_blind"] = run(1.0, rho, "none", n, sigma, rng, respond_blind=True)
    # Exp-1 style: responsive + occasional exploration
    out["respond_explore_0.2"] = run(1.0, rho, "none", n, sigma, rng, explore=0.2)
    # double trap: cf_mf with partial reassurance
    out["cf_mf_by_r"] = {str(r): run(r, rho, "cf_mf", n, sigma, rng)
                         for r in [0.0, 0.5, 0.9, 1.0]}
    path = Path(__file__).resolve().parent.parent / "results" / "theory_v4_minimal_model.json"
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
