"""Result figures for the JAAMAS draft (style follows figures4papers: no top/right spines, house palette).

Reads only existing result logs/JSON; writes PDFs to paper/latex/figures/.
"""
import json
import collections
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)

PALETTE = {"blue_main": "#0F4D92", "blue_secondary": "#3775BA", "green_3": "#8BCF8B",
           "red_2": "#E9A6A1", "red_strong": "#B64342", "neutral": "#CFCECE", "teal": "#42949E"}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix", "font.size": 9, "axes.spines.right": False,
    "axes.spines.top": False, "axes.linewidth": 0.8, "pdf.fonttype": 42,
})


def read_log(path):
    rows = []
    for line in open(path):
        line = line.strip()
        if line.startswith("{"):
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return rows


def jitter(n, rng, w=0.12):
    return rng.uniform(-w, w, n)


def fig_branches():
    """Per-seed delta p with the intervention in place and after removal, per branch."""
    rows = read_log(RES / "stage5_v24_causal_branch.log") + read_log(RES / "stage5_v24b_default.log")
    by = collections.defaultdict(list)
    for r in rows:
        by[r["branch"]].append(r)
    order = [("B0", "No intervention"), ("B1_p00", "Fixed $p = 0$"), ("B2_e40", "Added defections"),
             ("B3", "Exact appraisal"), ("B4", "Exact appraisal,\nblocked message"),
             ("B5", "Safe senders only"), ("B6", "Vulnerable senders only"),
             ("B3r", "Exact appraisal,\nreinitialized observer"),
             ("B6o", "Vulnerable only,\nreset optimizer"),
             ("B6r", "Vulnerable only,\nreinitialized observer")]
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(6.8, 2.6))
    for i, (key, _) in enumerate(order):
        on = np.array([r["on_dp"] for r in by[key]])
        off = np.array([r["off_dp"] for r in by[key]])
        ax.scatter(i - 0.18 + jitter(len(on), rng, 0.07), on, s=10, color=PALETTE["blue_secondary"],
                   label="With intervention" if i == 0 else None, zorder=3)
        ax.scatter(i + 0.18 + jitter(len(off), rng, 0.07), off, s=10, color=PALETTE["red_strong"],
                   marker="s", label="After removal" if i == 0 else None, zorder=3)
        ax.hlines(np.median(on), i - 0.3, i - 0.06, color=PALETTE["blue_main"], lw=1.2)
        ax.hlines(np.median(off), i + 0.06, i + 0.3, color=PALETTE["red_strong"], lw=1.2)
    ax.axhline(0.1, color=PALETTE["neutral"], lw=0.8, ls="--", zorder=1)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([lab for _, lab in order], rotation=35, ha="right", fontsize=7)
    ax.set_ylabel(r"Difference in reassurance $\Delta p$")
    ax.set_ylim(-0.05, 1.05)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=7, ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "fig_branches.pdf")
    plt.close(fig)


def fig_vicarious():
    """Per-seed delta p against the rate of vicarious experience (trained from the start)."""
    rows = read_log(RES / "stage3_v20_E3.log")
    lams = sorted({r["lam"] for r in rows})
    rng = np.random.default_rng(1)
    fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.3))
    for j, (metric, lab) in enumerate([("bacc", "Generated (balanced accuracy)"),
                                       ("dp", r"Used ($\Delta p$)")]):
        ax = axes[j]
        for i, lam in enumerate(lams):
            v = np.array([r[metric] for r in rows if r["lam"] == lam])
            ax.scatter(i + jitter(len(v), rng), v, s=10, color=PALETTE["teal"], zorder=3)
            ax.hlines(np.median(v), i - 0.25, i + 0.25, color=PALETTE["blue_main"], lw=1.4)
        ax.set_xticks(range(len(lams)))
        ax.set_xticklabels([f"{l:g}" for l in lams])
        ax.set_xlabel(r"Rate of vicarious experience $\lambda$")
        ax.set_ylabel(lab)
        if metric == "dp":
            ax.axhline(0.1, color=PALETTE["neutral"], lw=0.8, ls="--", zorder=1)
        ax.set_title(f"({'ab'[j]})", loc="left", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "fig_vicarious.pdf")
    plt.close(fig)


def fig_bayes():
    """Learned delta p against the Bayes-optimal delta p over the 24 conditions."""
    d = json.load(open(RES / "analysis_v29_share_vs_bayes.json"))
    x = np.array([r["dp_opt"] for r in d])
    y = np.array([r["dp_learned"] for r in d])
    used = y >= 0.1
    fig, ax = plt.subplots(figsize=(3.3, 3.0))
    ax.plot([0, 1], [0, 1], color=PALETTE["neutral"], lw=0.8, ls="--", zorder=1)
    ax.scatter(x[used], y[used], s=18, color=PALETTE["blue_main"], label="Used", zorder=3)
    ax.scatter(x[~used], y[~used], s=18, facecolor="white", edgecolor=PALETTE["red_strong"],
               label="Not used", zorder=3)
    ax.set_xlabel(r"Bayes-optimal $\Delta p_{\mathrm{opt}}$")
    ax.set_ylabel(r"Learned $\Delta p$ (median over seeds)")
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.legend(frameon=False, loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "fig_bayes.pdf")
    plt.close(fig)
    mae = np.mean(np.abs(x[used] - y[used]))
    print(f"bayes: n={len(d)} used={used.sum()} MAE_used={mae:.3f} bias={np.mean(y[used]-x[used]):.3f}")


if __name__ == "__main__":
    fig_branches()
    fig_vicarious()
    fig_bayes()
