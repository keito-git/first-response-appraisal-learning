"""Pilot v2: robustness of the regime switch (E1).
Main: k=2, sigma=0.1, Sp_train=(0,1,3), 4000 steps, 10 seeds, regimes (i) vs (ii).
One-factor variations (3 seeds each, both regimes): sigma 0.05 / 0.2, dense Sp_train,
12000 steps. Measures as pilot_v1c (nearest-neighbour disagreement, kNN info of b beyond a)
plus held-out accuracy. Reports seed-bootstrap 95% CIs of the (ii)-(i) difference."""
import json, sys
import numpy as np
sys.path.insert(0, "code")
import pilot_v1 as P
import pilot_v1c_sufficiency as S

def run(sps, seed, sigma, steps):
    enc, rec, rng = P.train(None, 2, sps, seed, learn_sender=True, sigma=sigma, steps=steps)
    th, m, acc = P.evaluate(enc, rec, rng, (2.0, 4.0))
    return {**acc, **S.measures(th, m)}

def ci(x, y, B=5000, rng=np.random.default_rng(0)):
    x, y = np.array(x), np.array(y)
    d = [rng.choice(y, len(y)).mean() - rng.choice(x, len(x)).mean() for _ in range(B)]
    return [round(float(y.mean() - x.mean()), 4), round(float(np.percentile(d, 2.5)), 4), round(float(np.percentile(d, 97.5)), 4)]

configs = {"main": dict(sigma=0.1, steps=4000, sp2=(0.0, 1.0, 3.0), seeds=range(10)),
           "sigma=0.05": dict(sigma=0.05, steps=4000, sp2=(0.0, 1.0, 3.0), seeds=range(3)),
           "sigma=0.2": dict(sigma=0.2, steps=4000, sp2=(0.0, 1.0, 3.0), seeds=range(3)),
           "dense Sp_train": dict(sigma=0.1, steps=4000, sp2=(0.0, 0.5, 1.0, 1.5, 2.5, 3.0, 3.5), seeds=range(3)),
           "12000 steps": dict(sigma=0.1, steps=12000, sp2=(0.0, 1.0, 3.0), seeds=range(3))}
keys = ["disagree_new_q", "disagree_new_q_and_heldout_Sp", "knnR2_b_beyond_a", "acc_Sp=2.0", "acc_Sp=4.0"]
out = {}
for name, c in configs.items():
    r1 = [run((0.0,), s, c["sigma"], c["steps"]) for s in c["seeds"]]
    r2 = [run(c["sp2"], s, c["sigma"], c["steps"]) for s in c["seeds"]]
    summ = {k: {"(i)": round(float(np.mean([r[k] for r in r1])), 4), "(ii)": round(float(np.mean([r[k] for r in r2])), 4),
                "diff_CI95": ci([r[k] for r in r1], [r[k] for r in r2])} for k in keys}
    out[name] = {"summary": summ, "runs_i": r1, "runs_ii": r2}
    print(name, json.dumps(summ), flush=True)
    json.dump(out, open(sys.argv[1], "w"), indent=1)
print("DONE", flush=True)
