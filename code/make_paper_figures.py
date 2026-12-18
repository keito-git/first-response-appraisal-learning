"""Result figures (style follows figures4papers: no top/right spines, edged markers, house palette,
legends below the axes) in Times New Roman, drawn at the printed width (6.5 in text width).

Reads only existing result logs/JSON; writes PDFs to figures/.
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

PALETTE = {"blue_main": "#0F4D92", "blue_secondary": "#3775BA", "blue_light": "#BCD3EA",
           "red_strong": "#B64342", "red_light": "#F6CFCB", "neutral": "#CFCECE", "ink": "#1A1A1A"}

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Times New Roman"],
    "mathtext.fontset": "custom", "mathtext.rm": "Times New Roman",
    "mathtext.it": "Times New Roman:italic", "mathtext.bf": "Times New Roman:bold",
    "font.size": 8.5, "axes.labelsize": 8.5, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.spines.right": False, "axes.spines.top": False, "axes.linewidth": 1.0,
    "xtick.major.width": 1.0, "ytick.major.width": 1.0, "xtick.major.size": 3.5, "ytick.major.size": 3.5,
    "legend.frameon": False, "legend.fontsize": 8, "pdf.fonttype": 42,
})
EDGE = dict(edgecolors=PALETTE["ink"], linewidths=0.5)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")


def panel_label(ax, letter):
    ax.text(-0.03, 1.03, f"({letter})", transform=ax.transAxes, ha="right", va="bottom",
            fontsize=9, fontweight="bold")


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
    # labels follow the branch names of Table 3
    order = [("B0", "No\nintervention"), ("B1_p00", "Fixed\nreassurance,\n$p = 0$"),
             ("B2_e40", "Added\ndefection\nexperience"),
             ("B3", "Exact\nappraisal"), ("B4", "Exact\nappraisal,\nblocked\nmessage"),
             ("B5", "Exact\nappraisal,\nsafe senders\nonly"), ("B6", "Exact\nappraisal,\nvulnerable\nsenders only"),
             ("B3r", "Exact\nappraisal,\nreinitialized\nobserver"),
             ("B6o", "Vulnerable\nsenders only,\nreset\noptimizer\nstate"),
             ("B6r", "Vulnerable\nsenders only,\nreinitialized\nobserver\nand optimizer")]
    fig, ax = plt.subplots(figsize=(6.5, 2.45))
    ax.axhspan(-0.06, 0.1, color="#F2F2F2", lw=0, zorder=0)
    ax.axhline(0.1, color="#8C8C8C", lw=0.8, ls=(0, (4, 2)), zorder=1)
    rng = np.random.default_rng(0)
    for i, (key, _) in enumerate(order):
        on = np.array([r["on_dp"] for r in by[key]])
        off = np.array([r["off_dp"] for r in by[key]])
        dx = rng.uniform(-0.04, 0.04, len(on))
        x0, x1 = i - 0.2 + dx, i + 0.2 + dx
        for a, b, u, v in zip(on, off, x0, x1):   # one line per seed
            ax.plot([u, v], [a, b], color="#A8A8A8", lw=0.6, zorder=2)
        ax.scatter(x0, on, s=16, color=PALETTE["blue_secondary"], marker="o", zorder=3,
                   label="With the intervention" if i == 0 else None, **EDGE)
        ax.scatter(x1, off, s=15, color=PALETTE["red_strong"], marker="s", zorder=3,
                   label="After its removal" if i == 0 else None, **EDGE)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([lab for _, lab in order], fontsize=7.6, linespacing=1.0)
    ax.tick_params(axis="x", length=0, pad=4)
    ax.set_xlim(-0.55, len(order) - 0.45)
    ax.set_ylabel(r"Difference in reassurance $\Delta p$")
    ax.set_ylim(-0.06, 1.06)
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 0.80), ncol=1, handletextpad=0.3)
    fig.tight_layout(pad=0.3)
    save(fig, "fig_branches")
    plt.close(fig)


def strip_with_summary(ax, i, v, color, rng):
    """Seeds as edged dots, with the interquartile range as a bar and the median as a tick."""
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    ax.plot([i + 0.22, i + 0.22], [q1, q3], color=PALETTE["ink"], lw=2.2, solid_capstyle="butt", zorder=2)
    ax.plot([i + 0.16, i + 0.28], [med, med], color=PALETTE["ink"], lw=1.2, solid_capstyle="butt", zorder=3)
    ax.scatter(i - 0.06 + rng.uniform(-0.09, 0.09, len(v)), v, s=16, color=color, zorder=4, **EDGE)


def fig_vicarious():
    """Per-seed generated and used levels against the rate of vicarious experience (from the start)."""
    rows = read_log(RES / "stage3_v20_E3.log")
    lams = sorted({r["lam"] for r in rows})
    rng = np.random.default_rng(1)
    fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.25))
    for j, (metric, lab, col) in enumerate([("bacc", "Generated level (balanced accuracy)", PALETTE["blue_light"]),
                                            ("dp", r"Used level $\Delta p$", PALETTE["blue_secondary"])]):
        ax = axes[j]
        if metric == "dp":
            ax.axhspan(-0.03, 0.1, color="#F2F2F2", lw=0, zorder=0)
            ax.axhline(0.1, color="#8C8C8C", lw=0.8, ls=(0, (4, 2)), zorder=1)
        else:
            ax.axhline(0.5, color="#8C8C8C", lw=0.8, ls=(0, (4, 2)), zorder=1)
        for i, lam in enumerate(lams):
            v = np.array([r[metric] for r in rows if r["lam"] == lam])
            strip_with_summary(ax, i, v, col, rng)
        ax.set_xticks(range(len(lams)))
        ax.set_xticklabels([f"{l:g}" for l in lams])
        ax.set_xlim(-0.5, len(lams) - 0.5)
        ax.set_xlabel(r"Rate of vicarious experience $\lambda$")
        ax.set_ylabel(lab)
        if metric == "dp":
            ax.set_ylim(-0.03, 0.70)
        else:
            ax.set_ylim(0.42, 1.02)
        panel_label(ax, "ab"[j])
    fig.tight_layout(pad=0.3, w_pad=2.0)
    save(fig, "fig_vicarious")
    plt.close(fig)


def fig_bayes():
    """Learned delta p against the Bayes-optimal delta p over the 24 conditions."""
    d = json.load(open(RES / "analysis_v29_share_vs_bayes.json"))
    x = np.array([r["dp_opt"] for r in d])
    y = np.array([r["dp_learned"] for r in d])
    used = y >= 0.1
    fig, ax = plt.subplots(figsize=(3.1, 2.75))
    ax.plot([0, 1], [0, 1], color="#8C8C8C", lw=0.8, ls=(0, (4, 2)), zorder=1)
    ax.scatter(x[used], y[used], s=22, color=PALETTE["blue_secondary"], label="Used", zorder=3, **EDGE)
    ax.scatter(x[~used], y[~used], s=22, facecolor="white", edgecolor=PALETTE["red_strong"], linewidths=0.9,
               label="Not used", zorder=3)
    ax.set_xlabel(r"Bayes-optimal $\Delta p_{\mathrm{opt}}$")
    ax.set_ylabel(r"Learned $\Delta p$ (median over seeds)")
    ax.set_xlim(-0.03, 1.0)
    ax.set_ylim(-0.03, 1.0)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.set_aspect("equal")
    ax.legend(loc="upper left", handletextpad=0.2)
    fig.tight_layout(pad=0.3)
    save(fig, "fig_bayes")
    plt.close(fig)
    mae = np.mean(np.abs(x[used] - y[used]))
    print(f"bayes: n={len(d)} used={used.sum()} MAE_used={mae:.3f} bias={np.mean(y[used]-x[used]):.3f}")


if __name__ == "__main__":
    fig_branches()
    fig_vicarious()
    fig_bayes()
