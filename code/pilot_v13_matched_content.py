"""Pilot v13: content-matched contrast (theory memo v3 section 21, predictions S3/S4).
G2w: two-direction action prediction, but the context is the threshold t itself, drawn
uniformly over the 1-99th percentile of the chosen appraisal, so that action prediction
needs the whole range of (a, a*). Prior C, sigma 0.1, Std sender, 5000 steps, 10 seeds."""
import json, os, sys
import numpy as np
import torch, torch.nn as nn
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import pilot_v12_rerun10 as P
X, W, V = P.X, P.W, P.V
torch.set_num_threads(2)


def train_g2w(seed, steps=5000, bs=1024):
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    ref = V.sample(20000, rng); mu, sd = ref.mean(0), ref.std(0)
    ca = V.coords(ref); lo = [np.percentile(c, 1) for c in ca]; hi = [np.percentile(c, 99) for c in ca]
    csd = [c.std() for c in ca]; cmu = [c.mean() for c in ca]
    snd = nn.Sequential(V.mlp(4, 2), V.Std()); rcv = V.mlp(4, 1)
    opt = torch.optim.Adam([*snd.parameters(), *rcv.parameters()], lr=2e-3)
    for _ in range(steps):
        th = V.sample(bs, rng); a, a2 = V.coords(th)
        fam = rng.integers(0, 2, bs)
        t = np.where(fam == 0, rng.uniform(lo[0], hi[0], bs), rng.uniform(lo[1], hi[1], bs))
        v = np.where(fam == 0, a, a2); y = v > t
        tz = np.where(fam == 0, (t - cmu[0]) / csd[0], (t - cmu[1]) / csd[1])
        m = snd(torch.tensor((th - mu) / sd, dtype=torch.float32)); m = m + V.SIGMA * torch.randn_like(m)
        ctx = torch.tensor(np.stack([tz, fam.astype(float)], 1), dtype=torch.float32)
        loss = nn.functional.binary_cross_entropy_with_logits(
            rcv(torch.cat([m, ctx], 1)).squeeze(1), torch.tensor(y, dtype=torch.float32))
        opt.zero_grad(); loss.backward(); opt.step()
    snd.eval()
    return snd, mu, sd


if __name__ == "__main__":
    runs = []
    for s in range(10):
        snd, mu, sd = train_g2w(s); runs.append(P.measure(snd, mu, sd, s))
        json.dump({"G2w": runs}, open(sys.argv[1], "w"), indent=1)
    print("G2w", {k: (round(float(np.median([r[k] for r in runs])), 3), [round(r[k], 3) for r in runs]) for k in runs[0]}, flush=True)
    print("DONE", flush=True)
