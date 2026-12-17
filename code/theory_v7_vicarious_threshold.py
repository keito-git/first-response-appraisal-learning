"""Theory v7: when does vicarious appraisal become usable by the observer?

Model-free of the networks. In the trap state the observer reassures every tense
sender (p = 1), so the sender learns only from vicarious outcomes: each period with
probability lam it sees (u, x) = T + sigma_v * N(0, 1) and moves Q-hat toward
u - g x - R at rate alpha. The observer sees only Q-hat (through the message), never
the period index. The value of information of Q-hat, per tense period, is
    VoI = E_q[ max(0, c - P(vuln | q)) ]
i.e. the expected saving of withholding reassurance where the posterior vulnerability
is below the cost c, relative to blanket reassurance. We report it as a share of the
full-information value (1 - mu_L) c.

Usage: python theory_v7_vicarious_threshold.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

T, R = 6.0, 3.0
G_LO, G_HI, G_CUT = 0.7, 2.0, 7.0 / 6.0
ALPHA = 0.3
MU_L = (G_CUT - G_LO) / (G_HI - G_LO)
RES = Path(__file__).resolve().parent.parent / "results"


def qhat_paths(lam: float, n_per: int, sig_v: float, n_ep: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """Q-hat at the start of every period (before that period's update), p = 1."""
    g = rng.uniform(G_LO, G_HI, n_ep)
    q = np.zeros(n_ep)
    out = np.empty((n_per, n_ep))
    for t in range(n_per):
        out[t] = q
        see = rng.random(n_ep) < lam
        u = T + sig_v * rng.standard_normal(n_ep)
        x = T + sig_v * rng.standard_normal(n_ep)
        q = np.where(see, q + ALPHA * ((u - g * x - R) - q), q)
    return out, g < G_CUT


def voi(lam: float, c: float, n_per: int = 40, sig_v: float = 1.0, n_ep: int = 40000,
        n_bins: int = 40, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    q, v = qhat_paths(lam, n_per, sig_v, n_ep, rng)
    vv = np.broadcast_to(v, q.shape).ravel()
    qq = q.ravel()
    unin = qq == 0.0
    gain = 0.0
    # uninformed point mass
    if unin.any():
        gain += unin.mean() * max(0.0, c - vv[unin].mean())
    inf = ~unin
    if inf.any():
        edges = np.quantile(qq[inf], np.linspace(0, 1, n_bins + 1))
        idx = np.clip(np.searchsorted(edges, qq[inf], side="right") - 1, 0, n_bins - 1)
        for b in range(n_bins):
            sel = idx == b
            if sel.any():
                gain += (sel.sum() / qq.size) * max(0.0, c - vv[inf][sel].mean())
    full = (1 - MU_L) * c
    # linear signal: squared correlation between Q-hat and vulnerability, pooled over periods
    r2 = float(np.corrcoef(qq, vv)[0, 1] ** 2) if qq.std() > 0 else 0.0
    return {"lam": lam, "c": c, "N": n_per, "sig_v": sig_v, "voi": gain, "voi_share": gain / full,
            "inf_share": float(inf.mean()), "r2": r2, "lamN": lam * n_per}


def main() -> None:
    rows = []
    # calibration grid (already run in v20 E3, c = 0.1, N = 40, sig_v = 1)
    for lam in (0.0, 0.02, 0.05, 0.1, 0.3):
        rows.append({"set": "calib", **voi(lam, 0.1)})
    # new conditions (to be pre-registered)
    for lam in (0.03, 0.07, 0.15, 0.2):
        rows.append({"set": "new_lam", **voi(lam, 0.1)})
    for lam, n in ((0.05, 80), (0.1, 20), (0.025, 80), (0.2, 20)):
        rows.append({"set": "new_N", **voi(lam, 0.1, n_per=n)})
    for lam, s in ((0.05, 0.3), (0.1, 3.0), (0.3, 3.0), (0.07, 0.3)):
        rows.append({"set": "new_noise", **voi(lam, 0.1, sig_v=s)})
    for lam, c in ((0.05, 0.2), (0.1, 0.05), (0.05, 0.05), (0.1, 0.2)):
        rows.append({"set": "new_c", **voi(lam, c)})
    for r in rows:
        print(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}))
    (RES / "theory_v7_vicarious_threshold.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()


def voi_label(sd: float, c: float, n_ep: int = 40000, n_bins: int = 40, seed: int = 0) -> dict:
    """VoI share of a non-appraisal label: exact (1-g)T - R plus Gaussian noise, available from period 0."""
    rng = np.random.default_rng(seed)
    g = rng.uniform(G_LO, G_HI, n_ep)
    v = g < G_CUT
    q = (1 - g) * T - R + sd * rng.standard_normal(n_ep)
    edges = np.quantile(q, np.linspace(0, 1, n_bins + 1))
    idx = np.clip(np.searchsorted(edges, q, side="right") - 1, 0, n_bins - 1)
    gain = sum((idx == b).mean() * max(0.0, c - v[idx == b].mean()) for b in range(n_bins) if (idx == b).any())
    return {"sd": sd, "c": c, "voi": gain, "voi_share": gain / ((1 - MU_L) * c),
            "r2": float(np.corrcoef(q, v)[0, 1] ** 2)}


def bayes_dp(q: np.ndarray, v: np.ndarray, c: float, n_bins: int = 40) -> dict:
    """Optimal observer: withhold iff P(vuln|bin) < c. Returns a, b, dp_opt and VoI share."""
    unin = q == 0.0
    withhold = np.zeros(q.size, bool)
    groups = [unin] if unin.any() else []
    inf = ~unin
    if inf.any():
        edges = np.quantile(q[inf], np.linspace(0, 1, n_bins + 1))
        idx = np.clip(np.searchsorted(edges, q[inf], side="right") - 1, 0, n_bins - 1)
        full_idx = np.full(q.size, -1)
        full_idx[inf] = idx
        groups += [full_idx == b_ for b_ in range(n_bins)]
    for gsel in groups:
        if gsel.any() and v[gsel].mean() < c:
            withhold |= gsel
    a = withhold[~v].mean()
    b = withhold[v].mean()
    mu = v.mean()
    return {"a": float(a), "b": float(b), "dp_opt": float(a - b),
            "share_formula": float(a - mu * (1 - c) / ((1 - mu) * c) * b)}


def compare(lam=None, c=0.1, n_per=40, sig_v=1.0, label_sd=None, n_ep=40000, seed=0) -> dict:
    rng = np.random.default_rng(seed)
    if label_sd is None:
        q, v = qhat_paths(lam, n_per, sig_v, n_ep, rng)
        vv = np.broadcast_to(v, q.shape).ravel()
        qq = q.ravel()
    else:
        g = rng.uniform(G_LO, G_HI, n_ep)
        vv = g < G_CUT
        qq = (1 - g) * T - R + label_sd * rng.standard_normal(n_ep)
    return bayes_dp(qq, vv, c)
