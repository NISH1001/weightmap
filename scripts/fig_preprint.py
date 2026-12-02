"""Figures for the preprint (docs/preprint), drawn from the saved result files. No models are run.

p_alignment     token alignment of two sample texts under three tokenizers (from alignment_stats.py)
p_tokenid       token-identity split for all ten (L, S, layer) rows, ridge and rotation
p_factswap      fact swap, all ten pairs, raw rates with Wilson intervals
p_atlas_chain   capability against small-to-large R^2 for both large models; direct against composed maps
p_overlap       share of a smaller model's solved problems that a larger model also solves
p_unlock        fact unlock: all misses, dark misses, absent misses
p_block         block transplant: recovery of deletion damage
p_width         gap between the two map directions at matched width (appendix)
p_donor3b       change in accuracy with Qwen2.5-3B as the donor (appendix)
p_strength      loop rate against steering strength (appendix)

Styling follows fig_readme.py and fig_update.py.
"""
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
RES = HERE.parent / "results"
FIG = HERE.parent / "docs" / "preprint" / "figures"
INK, INK2, GRID, NEUTRAL, LIGHT = "#2b2a28", "#52514e", "#e4e3df", "#a3a29c", "#d6d5d0"
BLUE, ORANGE, GREEN, RED = "#2a78d6", "#eb6834", "#2f9e77", "#c8372d"
mpl.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
                     "font.size": 8, "axes.titlesize": 8.5, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "grid.color": GRID,
                     "grid.linewidth": 0.6, "pdf.fonttype": 42, "hatch.linewidth": 0.6, "legend.frameon": False,
                     "legend.fontsize": 7, "axes.axisbelow": True})
COL, WIDE = 3.4, 7.0  # column and page widths in inches
A = "$\\to$"  # arrow through mathtext; the text font has no arrow glyph


def load(name):
    return json.loads((RES / name).read_text())


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf", bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print("wrote", name)


def wilson(p, n, z=1.96):
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / (1 + z * z / n)
    return c - h, c + h


def err(ps, ns):
    """Asymmetric Wilson error bars, in percent, for rates ps (0-1) with sample sizes ns."""
    lo, hi = zip(*[wilson(p, n) for p, n in zip(ps, ns)])
    ps = np.array(ps)
    return np.array([np.clip(ps - lo, 0, None), np.clip(np.array(hi) - ps, 0, None)]) * 100


SHORT = {"Qwen/Qwen2.5-3B-Instruct": "Qwen-3B", "Qwen/Qwen2.5-1.5B-Instruct": "Qwen-1.5B",
         "Qwen/Qwen2.5-0.5B-Instruct": "Qwen-0.5B", "HuggingFaceTB/SmolLM2-360M": "SmolLM2-360M",
         "HuggingFaceTB/SmolLM2-135M": "SmolLM2-135M", "google/gemma-3-270m": "Gemma-3-270M",
         "EleutherAI/pythia-160m": "Pythia-160M"}
TINY = {"Qwen-3B": "3B", "Qwen-1.5B": "1.5B", "Qwen-0.5B": "0.5B", "SmolLM2-360M": "360M",
        "SmolLM2-135M": "135M", "Gemma-3-270M": "Gemma", "Pythia-160M": "Pythia"}
KEY = {"qwen3b": "3B", "qwen1.5b": "1.5B", "qwen0.5b": "0.5B", "smol360m": "360M", "smol135m": "135M",
       "gemma270m": "Gemma"}


# ---------------------------------------------------------------- token alignment
def fig_alignment():
    d = load("alignment_stats.json")
    order = ["SmolLM2", "Qwen2.5", "Gemma-3"]  # Qwen in the middle: both pairs used in the paper are adjacent
    fig, axes = plt.subplots(1, 2, figsize=(WIDE, 1.55))
    for ax, smp, tag in zip(axes, d["samples"], "ab"):
        text, n = smp["text"], len(smp["text"])
        for r, name in enumerate(order):
            y = 2 - r
            for a, b in smp["spans"][name]:
                ax.add_patch(plt.Rectangle((a + 0.06, y - 0.2), b - a - 0.12, 0.4, facecolor="#f3f2ee",
                                           edgecolor=INK2, linewidth=0.5))
                ax.text((a + b) / 2, y, text[a:b].replace(" ", "␣"), ha="center", va="center",
                        fontsize=6.2, family="monospace", color=INK)
            ax.text(-0.6, y, name, ha="right", va="center", fontsize=6.5, color=INK2)
        for r in range(2):
            ea = {e for _, e in smp["spans"][order[r]][1:]}
            eb = {e for _, e in smp["spans"][order[r + 1]][1:]}
            for e in sorted(ea | eb):
                both = e in ea and e in eb
                ax.plot(e, 1.5 - r, marker="o" if both else "x", markersize=3.2 if both else 3.6,
                        color=GREEN if both else RED, markeredgewidth=1.0, linestyle="none")
        ax.set_xlim(-0.2, n + 0.2)
        ax.set_ylim(-0.35, 2.35)
        ax.set_title(f"({tag}) “{text}”", loc="left", fontsize=7.5)
        ax.axis("off")
    hs = [plt.Line2D([], [], marker="o", color=GREEN, linestyle="none", markersize=3.5,
                     label="both tokenizers end a token here: position kept"),
          plt.Line2D([], [], marker="x", color=RED, linestyle="none", markersize=4,
                     label="only one ends a token here: position skipped")]
    fig.legend(handles=hs, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.12))
    fig.subplots_adjust(wspace=0.3)
    save(fig, "p_alignment")

# ---------------------------------------------------------------- token identity
def fig_tokenid():
    rows = []

    def add(large, small, layers):
        for la in layers:
            rows.append((f"{large}{A}{small}\nlayer {la['small_layer']}", la))

    for p in load("rotation_vs_ridge_results.json")["pairs"]:
        add("1.5B", TINY[SHORT[p["small"]]], p["layers"])
    for p in load("qwen_ladder_results.json")["pairs"]:
        if p["large"] == "3B":
            add("3B", p["small"], p["layers"])
    for p in load("rotation_vs_ridge_results_3b_smol135.json")["pairs"]:
        add("3B", TINY[SHORT[p["small"]]], p["layers"])

    fig, axes = plt.subplots(2, 1, figsize=(WIDE, 3.7), sharex=True)
    x = np.arange(len(rows))
    for ax, kind, title in zip(axes, ("ridge", "rotation"), ("(a) ridge map", "(b) rotation map")):
        emb = np.array([r["L_embedding"][kind] for _, r in rows])
        tot = np.array([r["trained_best"][kind] for _, r in rows])
        rnd = np.array([r["random_best"][kind] for _, r in rows])
        ax.bar(x, emb, 0.62, color=NEUTRAL, hatch="///", edgecolor="white", linewidth=0,
               label="input embeddings of $L$ only")
        ax.bar(x, tot - emb, 0.62, bottom=emb, color=BLUE, label="added by the trained $L$")
        ax.hlines(rnd, x - 0.31, x + 0.31, color=RED, linewidth=1.3, label="untrained $L$")
        for xi, t, e in zip(x, tot, emb):
            ax.text(xi, t + 0.012, f"{t:.2f}", ha="center", va="bottom", fontsize=6.5, color=INK2)
            ax.text(xi, e + (t - e) / 2, f"+{t - e:.2f}", ha="center", va="center", fontsize=6.5, color="white")
            ax.text(xi, e / 2, f"{e:.2f}", ha="center", va="center", fontsize=6.5, color=INK,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.6, "alpha": 0.85})
        ax.axvline(3.5, color=GRID, linewidth=0.8)
        ax.set_xticks(x, [lab for lab, _ in rows], fontsize=6.3)
        ax.set_title(title, loc="left")
        ax.set_ylim(0, 0.84)
        ax.set_ylabel("held-out $R^2$")
        ax.grid(axis="y")
        ax.tick_params(axis="x", length=0)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.97))
    fig.subplots_adjust(hspace=0.22)
    save(fig, "p_tokenid")


# ---------------------------------------------------------------- fact swap
def fig_factswap():
    a, b = load("fact_swap_results.json")["pairs"], load("fact_swap_ladder_results.json")["pairs"]
    pairs = list(a.items()) + [(k, b[k]) for k in ("qwen3b->qwen1.5b", "qwen1.5b->qwen3b",
                                                    "qwen3b->qwen0.5b", "qwen0.5b->qwen3b")]
    methods = [("self", "own state of the recipient", LIGHT, None),
               ("ridge", "ridge map", BLUE, None),
               ("rotation", "rotation map", ORANGE, "///"),
               ("subject_bag", "control: subject tokens only", NEUTRAL, "xxx"),
               ("random_rotation", "control: random rotation", "#ebeae6", "...")]
    fig, ax = plt.subplots(figsize=(WIDE, 2.5))
    x = np.arange(len(pairs))
    w = 0.16
    for i, (m, lab, col, hatch) in enumerate(methods):
        ps = [p["test_at_best_val_depth"][m]["acc"] for _, p in pairs]
        ns = [p["n_test"] for _, p in pairs]
        ax.bar(x + (i - 2) * w, np.array(ps) * 100, w, color=col, hatch=hatch, edgecolor="white", linewidth=0,
               label=lab, yerr=err(ps, ns), error_kw={"elinewidth": 0.5, "ecolor": INK2})
    labels = []
    for k, p in pairs:
        d, r = k.split("->")
        labels.append(f"{KEY[d]}{A}{KEY[r]}\nn = {p['n_test']}")
    ax.axvline(5.5, color=GRID, linewidth=0.8)
    ax.set_xticks(x, labels, fontsize=5.7)
    ax.set_ylabel("swaps that succeed, %")
    ax.set_ylim(0, 62)
    ax.grid(axis="y")
    ax.tick_params(axis="x", length=0)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.22))
    save(fig, "p_factswap")


# ---------------------------------------------------------------- atlas and chains
def fig_atlas_chain():
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(WIDE, 2.45), gridspec_kw={"width_ratios": [0.85, 1.3]})
    for name, col, mark, lab in (("atlas_recursion_results.json", BLUE, "o", "into Qwen-1.5B"),
                                 ("atlas_3b_results.json", ORANGE, "s", "into Qwen-3B")):
        at = sorted(load(name)["atlas"], key=lambda r: r["bits_per_byte"])
        xs, ys = [r["bits_per_byte"] for r in at], [r["mean_r2_S_to_L"] for r in at]
        ax.plot(xs, ys, color=col, marker=mark, markersize=4, linewidth=0.9, label=lab)
        if col == ORANGE:
            off = {"Qwen-1.5B": (7, -2), "Qwen-0.5B": (5, 3), "SmolLM2-360M": (-4, -10),
                   "Gemma-3-270M": (-6, -10), "SmolLM2-135M": (4, 5), "Pythia-160M": (-2, 7)}
            for r, xv, yv in zip(at, xs, ys):
                n = SHORT[r["small"]]
                ax.annotate(n, (xv, yv), textcoords="offset points", xytext=off[n], fontsize=5.6, color=INK2,
                            ha="left" if off[n][0] > 0 else "right")
    ax.set_xlabel("bits per byte of the small model (lower = more capable)")
    ax.set_ylabel("held-out $R^2$, small $\\to$ large")
    ax.set_title("(a) capability and fit", loc="left")
    ax.set_ylim(0.42, 0.64)
    ax.grid(True)
    ax.legend(loc="upper right")

    ch = load("chain5_results.json")["pairs"]
    items = sorted(ch.items(), key=lambda kv: (kv[1]["hops"], kv[0]))
    x = np.arange(len(items))
    d = [v["direct"] for _, v in items]
    c = [v["composed"] for _, v in items]
    bx.bar(x - 0.19, d, 0.36, color=LIGHT, label="direct map")
    bx.bar(x + 0.19, c, 0.36, color=BLUE, label="composed step maps")
    for xi, (k, v) in zip(x, items):
        bx.text(xi + 0.19, v["composed"] + 0.008, f"{v['kept'] * 100:.0f}%", ha="center", fontsize=5.8, color=INK2)
    labs = []
    for k, v in items:
        s, t = [TINY[n.replace("Qwen2.5", "Qwen").replace("-Instruct", "")] for n in k.split(" -> ")]
        labs.append(f"{s}{A}{t}\n{v['hops']} steps")
    bx.set_xticks(x, labs, fontsize=5.7)
    bx.set_ylim(0, 0.8)
    bx.set_ylabel("held-out $R^2$")
    bx.set_title("(b) direct and composed maps", loc="left")
    bx.grid(axis="y")
    bx.tick_params(axis="x", length=0)
    bx.legend(loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0))
    fig.subplots_adjust(wspace=0.24)
    save(fig, "p_atlas_chain")


# ---------------------------------------------------------------- solved-problem overlap
def fig_overlap():
    def cover(regions, small, large):
        has = lambda k, m: m in k and k != "none"
        n_small = sum(v for k, v in regions.items() if has(k, small))
        both = sum(v for k, v in regions.items() if has(k, small) and has(k, large))
        n_large = sum(v for k, v in regions.items() if has(k, large))
        return both, n_small, n_large

    tv = load("tiny_venn_results.json")
    q = {"MATH": json.loads((RES / "exp1_3b" / "q3b_report.json").read_text())["overlap"],
         "NQ": json.loads((RES / "exp1_3b" / "q3b_nq_report.json").read_text())["overlap"]}
    tasks = {"MATH": (tv["math_lenient"]["regions"], 150), "NQ": (tv["nq"]["regions"], 400)}
    fig, axes = plt.subplots(1, 2, figsize=(WIDE, 2.2), sharey=True)
    for ax, (task, (reg, n)) in zip(axes, tasks.items()):
        qreg = q[task]["regions (S=0.5B, M=1.5B, L=3B)"]
        rows = [("135M in 1.5B",) + cover(reg, "T", "L"), ("0.5B in 1.5B",) + cover(reg, "S", "L"),
                ("0.5B in 3B",) + cover(qreg, "S", "L"), ("1.5B in 3B",) + cover(qreg, "M", "L")]
        x = np.arange(len(rows))
        share = [b / s * 100 for _, b, s, _ in rows]
        base = [l / n * 100 for *_, l in rows]
        ax.bar(x - 0.2, share, 0.38, color=BLUE, label="smaller model's solved problems that the larger model also solves")
        ax.bar(x + 0.2, base, 0.38, color=NEUTRAL, hatch="///", edgecolor="white", linewidth=0,
               label="larger model's accuracy on all problems")
        for xi, (_, b, s, _), sh, ba in zip(x, rows, share, base):
            ax.text(xi - 0.2, sh + 1.5, f"{b}/{s}", ha="center", fontsize=6, color=INK2)
            ax.text(xi + 0.2, ba + 1.5, f"{ba:.0f}%", ha="center", fontsize=6, color=INK2)
        ax.set_xticks(x, [r[0] for r in rows], fontsize=6.5)
        ax.set_title(f"({'ab'[task == 'NQ']}) {task}, {n} held-out problems", loc="left")
        ax.set_ylim(0, 100)
        ax.grid(axis="y")
        ax.tick_params(axis="x", length=0)
    axes[0].set_ylabel("%")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.1))
    fig.subplots_adjust(wspace=0.05)
    save(fig, "p_overlap")


# ---------------------------------------------------------------- unlock
def fig_unlock():
    pairs = load("dark_memory_big_results.json")["pairs"]
    methods = [("ridge", "ridge map", BLUE, None), ("rotation", "rotation map", ORANGE, "///"),
               ("subject_bag", "control: subject tokens only", NEUTRAL, "xxx"),
               ("token_id", "control: last token only", LIGHT, None),
               ("random_rotation", "control: random rotation", "#ebeae6", "...")]
    fig, axes = plt.subplots(1, 3, figsize=(WIDE, 2.2), sharey=True)
    x = np.arange(len(pairs))
    for ax, grp, title in zip(axes, ("all", "dark", "absent"), ("(a) all misses", "(b) dark misses", "(c) absent misses")):
        ns = [p["n_miss_test"] if grp == "all" else p["n_dark_test"] if grp == "dark"
              else p["n_miss_test"] - p["n_dark_test"] for p in pairs.values()]
        for i, (m, lab, col, hatch) in enumerate(methods):
            ps = [p["test_at_best_val_depth"][m][grp] for p in pairs.values()]
            ax.bar(x + (i - 2) * 0.16, np.array(ps) * 100, 0.16, color=col, hatch=hatch, edgecolor="white",
                   linewidth=0, label=lab, yerr=err(ps, ns), error_kw={"elinewidth": 0.5, "ecolor": INK2})
        labs = [f"{KEY[k.split('->')[0]]}{A}{KEY[k.split('->')[1]]}\nn = {n}" for k, n in zip(pairs, ns)]
        ax.set_xticks(x, labs, fontsize=6.3)
        ax.set_title(title, loc="left")
        ax.grid(axis="y")
        ax.tick_params(axis="x", length=0)
    axes[0].set_ylabel("misses recovered, %")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.08), fontsize=6.3, columnspacing=1.0)
    fig.subplots_adjust(wspace=0.05)
    save(fig, "p_unlock")


# ---------------------------------------------------------------- block transplant
def fig_block():
    ev = load("block_transplant_results.json")["eval"]
    conds = [("linear", "linear stand-in ($S$ only)", NEUTRAL, None), ("transplant_pure", "strict transplant", BLUE, None),
             ("transplant_fit", "output map refit", ORANGE, "///"), ("random_fit", "random block, refit", LIGHT, "xxx")]
    fig, ax = plt.subplots(figsize=(COL, 2.3))
    blocks = list(ev)
    x = np.arange(len(blocks))
    for i, (c, lab, col, hatch) in enumerate(conds):
        vals = [ev[b][c]["recovered_of_skip_damage"] * 100 for b in blocks]
        ax.bar(x + (i - 1.5) * 0.2, np.clip(vals, -100, None), 0.2, color=col, hatch=hatch, edgecolor="white",
               linewidth=0, label=lab)
        for xi, v in zip(x, vals):
            if v < -100:
                ax.text(xi + (i - 1.5) * 0.2, -97, f"-{int(abs(v) + 0.5)}%", ha="center", va="bottom", fontsize=5.8,
                        color="white", rotation=90)
    ax.axhline(0, color=INK2, linewidth=0.7)
    ax.axhline(100, color=INK2, linewidth=0.7, linestyle="--")
    ax.text(len(blocks) - 0.5, 96, "intact block", ha="right", va="top", fontsize=6, color=INK2)
    ax.set_xticks(x, [f"block {b}" for b in blocks])
    ax.set_ylim(-100, 108)
    ax.set_ylabel("deletion damage recovered, %\n(0 = deleted block)")
    ax.grid(axis="y")
    ax.tick_params(axis="x", length=0)
    ax.legend(ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.26))
    save(fig, "p_block")


# ---------------------------------------------------------------- width control
def fig_width():
    rows = load("asym_control_results.json")["rows"]
    cols = {("1.5B", "0.5B"): BLUE, ("3B", "0.5B"): ORANGE, ("3B", "1.5B"): GREEN}
    seen = {}
    ks = sorted(rows[0]["matched"], key=int)
    fig, ax = plt.subplots(figsize=(COL, 2.2))
    for r in rows:
        gap = [r["matched"][k]["L_to_S"] - r["matched"][k]["S_to_L"] for k in ks] + \
              [r["full"]["L_to_S"] - r["full"]["S_to_L"]]
        pair = (r["L"], r["S"])
        first = pair not in seen
        seen[pair] = True
        ax.plot(range(len(gap)), gap, color=cols[pair], marker="o", markersize=3, linewidth=1,
                linestyle="-" if first else "--", label=f"{r['L']} and {r['S']}" if first else None)
    ax.axhline(0, color=INK2, linewidth=0.6)
    ax.set_xticks(range(len(ks) + 1), [f"k = {k}" for k in ks] + ["full width"])
    ax.set_ylabel("$R^2(L \\to S) - R^2(S \\to L)$")
    ax.grid(axis="y")
    ax.legend(loc="upper left")
    save(fig, "p_width")


# ---------------------------------------------------------------- 3B donor
def fig_donor():
    names = [("L->S", "direction of $L$, mapped"), ("random", "random direction"),
             ("transplant", "states of $L$, half weight"), ("S-native", "own direction of $S$")]
    fig, axes = plt.subplots(1, 2, figsize=(COL, 1.9), sharey=True)
    for ax, f, title in zip(axes, ("q3b_report.json", "q3b_nq_report.json"), ("MATH, n = 110", "NQ, n = 300")):
        d = json.loads((RES / "exp1_3b" / f).read_text())["delta_vs_base_all (mean, 95% CI)"]
        for i, (k, _) in enumerate(names):
            m, lo, hi = [v * 100 for v in d[k]]
            ax.errorbar(m, i, xerr=[[m - lo], [hi - m]], fmt="o", color=BLUE, markersize=3.5, elinewidth=1, capsize=2)
        ax.axvline(0, color=INK2, linewidth=0.7, linestyle="--")
        ax.set_title(title, loc="left")
        ax.set_xlabel("change in accuracy, points")
        ax.grid(axis="x")
        ax.set_ylim(len(names) - 0.5, -0.5)
    axes[0].set_yticks(range(len(names)), [n for _, n in names])
    fig.subplots_adjust(wspace=0.08)
    save(fig, "p_donor3b")


# ---------------------------------------------------------------- steering strength
def fig_strength():
    d = load("loop_controls_results.json")
    base = d["test"]["base"]
    limit = 1.15 * base["early_nll_qwen"]
    fig, ax = plt.subplots(figsize=(COL, 2.2))
    for key, col, lab in (("S_own", BLUE, "own direction of $S$"),
                          ("L_independent_map", GREEN, "direction of $L$, independent map")):
        pts = {2: d["test"][key]} | {int(k.split("x")[1]): v for k, v in d["dose_response"].items() if k.startswith(key)}
        xs = sorted(pts)
        ps = [pts[s]["loop_rate"] for s in xs]
        ax.errorbar(xs, np.array(ps) * 100, yerr=err(ps, [200] * len(xs)), color=col, linewidth=1, elinewidth=0.6,
                    capsize=2, label=lab, zorder=2)
        for s, p in zip(xs, ps):
            ok = pts[s]["early_nll_qwen"] <= limit
            ax.plot(s, p * 100, "o", markersize=4.5, color=col, markerfacecolor=col if ok else "white", zorder=3)
    ax.axhline(base["loop_rate"] * 100, color=INK2, linewidth=0.8, linestyle="--")
    ax.text(4.05, base["loop_rate"] * 100 + 1.5, "no edit", ha="right", fontsize=6.5, color=INK2)
    ax.set_xticks([1, 2, 3, 4])
    ax.set_xlabel("steering strength $\\alpha$")
    ax.set_ylabel("answers that loop, %")
    ax.set_ylim(0, 72)
    ax.grid(axis="y")
    ax.legend(loc="upper left")
    save(fig, "p_strength")


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    for f in (fig_alignment, fig_tokenid, fig_factswap, fig_atlas_chain, fig_overlap, fig_unlock, fig_block, fig_width,
              fig_donor, fig_strength):
        f()
