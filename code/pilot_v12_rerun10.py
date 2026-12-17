"""Pilot v12: re-run v9/v10 goals (G1, G2, G3 under prior C; G3c) with 10 seeds and the
unified metrics of v11 (min-over-components linear R^2 on held-out data, 3-way split).
Also reports parallel spread per seed (median/IQR). Addresses internal review 4."""
import json, os, sys
import numpy as np
import torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import pilot_v11_nonlinear_targets as X
W, V = X.W, X.V
torch.set_num_threads(2)


@torch.no_grad()
def measure(snd, mu, sd, seed):
    r = X.measure(snd, mu, sd, seed)
    rng = np.random.default_rng(1000 + seed); th = V.sample(20000, rng); a, a2 = V.coords(th)
    M = snd(torch.tensor((th - mu) / sd, dtype=torch.float32)).numpy()
    r["parallel_spread_deg"] = V.spread(M, a, a2)
    return r


if __name__ == "__main__":
    out = {}
    for goal in ("G1", "G2", "G3", "G3c"):
        runs = []
        for s in range(10):
            snd, mu, sd = W.train_comp(s) if goal == "G3c" else V.train(goal, s)
            runs.append(measure(snd, mu, sd, s))
            out[goal] = runs; json.dump(out, open(sys.argv[1], "w"), indent=1)
        print(goal, {k: (round(float(np.median([r[k] for r in runs])), 3),
                         round(float(np.percentile([r[k] for r in runs], 25)), 3),
                         round(float(np.percentile([r[k] for r in runs], 75)), 3)) for k in runs[0]}, flush=True)
    print("DONE", flush=True)
