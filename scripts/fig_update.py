"""Figures 13-14 for the README, drawn from the saved result files of the 2026-11-30 update (no models are run).

fig13  the map at 3B: in-domain and out-of-domain fit, trained L against L's input embeddings (robustness_results.json)
fig14  loop edits on 1,259 problems: dense port for two pairs, and the direction test
       (lp_port_dense_controls_bign.json, lp_port_dense_controls_360m_q1.5b_bign.json, direction_transfer.json)

Styling follows fig_readme.py.
"""
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

HERE = Path(__file__).parent
FIG = HERE.parent / "docs" / "figures"
SURFACE, INK, INK2, GRID, NEUTRAL, LIGHT = "#ffffff", "#2b2a28", "#52514e", "#e4e3df", "#a3a29c", "#d6d5d0"
BLUE, ORANGE = "#2a78d6", "#eb6834"
mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                     "font.size": 8, "axes.titlesize": 8.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "grid.color": GRID,
                     "grid.linewidth": 0.6, "pdf.fonttype": 42, "hatch.linewidth": 0.6, "legend.frameon": False,
                     "legend.fontsize": 7})


def load(name):
    return json.loads((HERE.parent / "results" / name).read_text())


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(FIG / f"{name}.{ext}", dpi=300, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("wrote", name)


def wilson(p, n, z=1.96):
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / (1 + z * z / n)
    return c - h, c + h


# ---- fig13: trained L against L's embeddings, on the fitting domain and on arXiv abstracts ----------
R = load("robustness_results.json")
labels = [f"{r['pair'].replace('->', ' to ')}\nS layer {r['S_idx'] - 1}" for r in R["ood"]]
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.4), sharey=True, gridspec_kw=dict(wspace=0.08))
for ax, key, title in ((axes[0], "in_domain_test", "(a) held-out answer texts (fitting domain)"),
                       (axes[1], "ood_test_in_domain_map", "(b) arXiv abstracts, same maps")):
    for i, r in enumerate(R["ood"]):
        for dx, tag, col, hatch, name in ((-0.19, "trained", BLUE, None, "trained L"),
                                          (0.19, "embedding", NEUTRAL, "///", "L's input embeddings only")):
            v = r[tag][key]
            ax.bar(i + dx, v, 0.36, color=col, hatch=hatch, edgecolor=SURFACE, linewidth=1.0, label=name if i == 0 else None)
            ax.text(i + dx, max(v, 0) + 0.012, f"{v:.3f}" if abs(v) < 0.01 else f"{v:.2f}", ha="center", fontsize=6, color=INK2)
    ax.set_title(title, loc="left")
    ax.set_xticks(range(len(labels)), labels)
    ax.yaxis.grid(True); ax.set_axisbelow(True); ax.tick_params(axis="x", length=0)
    ax.axhline(0, color=INK2, linewidth=0.6)
    ax.spines["bottom"].set_visible(False)
axes[0].set_ylabel("held-out R²")
axes[0].set_ylim(-0.05, 0.75)
fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.99))
save(fig, "fig13_scale_and_domain")

# ---- fig14: loop edits on 1,259 problems ------------------------------------------------------------
A, B, D = load("lp_port_dense_controls_bign.json"), load("lp_port_dense_controls_360m_q1.5b_bign.json"), load("direction_transfer.json")
NAMES = {"base": "no edit", "ported_all_neurons (real)": "L's trigger, ported",
         "port_program_on_shuffled_targets": "control: shuffled targets", "real_weights_shuffled_over_same_neurons": "control: weights shuffled",
         "real_weights_shuffled_over_same_neurons_seed20": "control: weights shuffled, seed 2", "real_weights_random_signs": "control: random signs",
         "real_weights_random_signs_seed30": "control: random signs, seed 2", "A_own": "S's own direction", "B_mapped": "L's direction, mapped",
         "C_relabelled": "control: L's, labels shuffled", "D_random": "control: random direction"}
REAL = {"ported_all_neurons (real)", "B_mapped"}
fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.6), sharey=True, gridspec_kw=dict(wspace=0.06, width_ratios=[7, 7, 5]))
for ax, T, title in ((axes[0], A["test"], "(a) dense edit, SmolLM2-135M"), (axes[1], B["test"], "(b) dense edit, SmolLM2-360M"),
                     (axes[2], D["test"], "(c) direction of the edit, 135M")):
    n = 1259
    for i, (k, r) in enumerate(T.items()):
        p = round(r["loop_rate"] * n) / n          # stored rates are rounded to 4 places
        lo, hi = wilson(p, n)
        col, hatch = (NEUTRAL, None) if k == "base" else (BLUE, None) if k in REAL else (LIGHT, None) if k == "A_own" else (ORANGE, "///")
        ax.bar(i, 100 * p, 0.7, color=col, hatch=hatch, edgecolor=SURFACE, linewidth=1.0)
        ax.errorbar(i, 100 * p, yerr=[[100 * (p - lo)], [100 * (hi - p)]], color=INK, linewidth=0.7, capsize=1.5)
        ax.text(i, 100 * hi + 1.0, f"{100 * p:.1f}", ha="center", fontsize=6, color=INK2)
    ax.axhline(100 * T["base"]["loop_rate"], color=INK2, linewidth=0.7, linestyle=(0, (4, 3)))
    ax.set_title(title, loc="left")
    ax.set_xticks(range(len(T)), [NAMES[k] for k in T], fontsize=6, rotation=38, ha="right", rotation_mode="anchor")
    ax.yaxis.grid(True); ax.set_axisbelow(True); ax.tick_params(axis="x", length=0)
    ax.spines["bottom"].set_visible(False)
axes[0].set_ylabel("answers that loop, % of 1,259")
axes[0].set_ylim(0, 48)
save(fig, "fig14_loop_edits_1259")
