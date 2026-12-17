"""v17: mimicry boundary (pre-registered in theory memo v4 section 15).
Uses the v16b strategic training (sender: coop - (c - b) p; observer: coop - c p)."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score

import pilot_v14_coop_trap as P
import pilot_v16b_strategic_sender as S

COSTS = [0.05, 0.08, 0.15, 0.2]
SENDERS = ["S_mb", "S_pref"]
SEEDS = range(10)


def tension_decodability(kind, snd, seed):
    rng = np.random.default_rng(20_000 + seed)
    out = []
    for _ in range(2):
        n = 4000
        g = rng.uniform(P.G_LO, P.G_HI, n)
        tense = rng.random(n) < 0.5
        x = P.sender_x(kind, tense, g, np.full(n, P.R), np.zeros(n))
        with torch.no_grad():
            m = snd(torch.from_numpy(x)).numpy() + P.SIGMA * rng.standard_normal((n, 2))
        out.append((m, tense))
    clf = LogisticRegression(max_iter=2000).fit(*out[0])
    return float(balanced_accuracy_score(out[1][1], clf.predict(out[1][0])))


def main() -> None:
    res = []
    for c in COSTS:
        for b in (0.0, round(c + 0.1, 3)):
            for kind in SENDERS:
                for seed in SEEDS:
                    snd, obs = S.train_strategic(kind, c, b, seed)
                    lr = P.identify(kind, snd, obs, "learned", seed, 0.0)
                    row = {"c": c, "b": b, "sender": kind, "seed": seed, **lr,
                           "tension_bacc": tension_decodability(kind, snd, seed)}
                    res.append(row)
                    print(json.dumps(row), flush=True)
    path = Path(__file__).resolve().parent.parent / "results" / "pilot_v17_mimicry_boundary.json"
    path.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
