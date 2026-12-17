"""v15: boundary of the cooperation trap over the reassurance cost c
(pre-registered in theory memo v4 section 10). Reuses the v14 game and training."""
from __future__ import annotations

import json
from pathlib import Path

import pilot_v14_coop_trap as P

COSTS = [0.02, 0.03, 0.04, 0.06, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]
SEEDS = range(10)


def main() -> None:
    res = []
    for kind in ["S_anx", "S_mf"]:
        for c in COSTS:
            for seed in SEEDS:
                snd, obs = P.train(kind, c, seed)
                lr = P.identify(kind, snd, obs, "learned", seed, 0.0)
                row = {"sender": kind, "c": c, "seed": seed, **lr, "escaped": lr["bacc"] >= 0.9}
                res.append(row)
                print(json.dumps(row), flush=True)
    path = Path(__file__).resolve().parent.parent / "results" / "pilot_v15_trap_boundary.json"
    path.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
