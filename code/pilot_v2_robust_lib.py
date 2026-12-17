"""Shared helpers (run one learned-code condition and measure it; seed-bootstrap CI).
Same procedure as pilot_v2_robust.py, plus the E2 invariance measure."""
import os, sys
import numpy as np
from sklearn.neighbors import KNeighborsRegressor
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import pilot_v1 as P
import pilot_v1c_sufficiency as S


def run(sps, seed, sigma, steps):
    enc, rec, rng = P.train(None, 2, sps, seed, learn_sender=True, sigma=sigma, steps=steps)
    th, m, acc = P.evaluate(enc, rec, rng, (2.0, 4.0))
    a, b = P.ab(th); AB = np.stack([a, b], 1); ABz = (AB - AB.mean(0)) / AB.std(0); n = len(m) // 2
    inv = float(1 - KNeighborsRegressor(20).fit(ABz[:n], m[:n]).score(ABz[n:], m[n:]))
    return {**acc, **S.measures(th, m), "unexplained_by_ab_knn": inv}


def ci(x, y, B=5000, rng=None):
    rng = rng or np.random.default_rng(0)
    x, y = np.array(x), np.array(y)
    d = [rng.choice(y, len(y)).mean() - rng.choice(x, len(x)).mean() for _ in range(B)]
    return [round(float(y.mean() - x.mean()), 4), round(float(np.percentile(d, 2.5)), 4),
            round(float(np.percentile(d, 97.5)), 4)]
