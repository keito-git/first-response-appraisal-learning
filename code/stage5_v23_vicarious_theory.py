"""Stage 5 (v23): test the value-of-information theory of vicarious appraisal use.

Pre-registered in 理論メモ_v8_他者の経験が使われる条件_20261217.md (2026-12-17, before running).
Reuses the v20 game and training; only N (periods), vicarious noise and c change per condition.

Usage: python stage5_v23_vicarious_theory.py smoke | main | b
"""
from __future__ import annotations

import json
import sys
import time

import stage3_v20 as s3

CONDS = {  # name: (lam, N, sig_v, c)
    "T1": (0.07, 40, 1.0, 0.1), "T2": (0.15, 40, 1.0, 0.1),
    "T3": (0.05, 80, 1.0, 0.1), "T4": (0.1, 20, 1.0, 0.1),
    "T5": (0.1, 40, 3.0, 0.1), "T6": (0.3, 40, 3.0, 0.1),
    "T7": (0.1, 40, 1.0, 0.05), "T8": (0.3, 40, 1.0, 0.05),
    "T0": (0.0, 40, 1.0, 0.05),
}
CONDS_B = {  # v23b, pre-registered after v23 (理論メモ_v8 §6)
    "U1": (0.3, 40, 1.0, 0.03), "U2": (0.2, 40, 2.0, 0.1), "U3": (0.05, 60, 1.0, 0.1),
    "U4": (0.05, 40, 0.5, 0.1), "U5": (0.5, 40, 1.0, 0.1), "U6": (0.15, 40, 1.0, 0.03),
    "U7": (0.4, 20, 1.0, 0.1),
}


def run(name: str, seed: int) -> dict:
    lam, n_per, sig_v, c = {**CONDS, **CONDS_B}[name]
    s3.N_PER, s3.VIC_NOISE = n_per, sig_v
    t0 = time.time()
    row = s3.run_e3(lam, seed, c)
    row.pop("trace", None)
    row.update({"cond": name, "N": n_per, "sig_v": sig_v, "used": bool(row["dp"] >= 0.1),
                "sec_total": round(time.time() - t0, 1)})
    return row


def main(mode: str) -> None:
    if mode == "smoke":
        for name in ("T3", "T7"):
            print(json.dumps({k: row[k] for k in ("cond", "dp", "probe", "app_err", "coop", "used")})
                  if (row := run(name, 99)) else "", flush=True)
        return
    conds, out = (CONDS_B, "stage5_v23b_share_test.json") if mode == "b" else (CONDS, "stage5_v23_vicarious_theory.json")
    rows = [run(name, sd) for name in conds for sd in s3.SEEDS]
    (s3.RES / out).write_text(json.dumps(rows, indent=1))
    for name in conds:
        rs = [r for r in rows if r["cond"] == name]
        print(name, conds[name], "used", sum(r["used"] for r in rs), "/10")


if __name__ == "__main__":
    main(sys.argv[1])
