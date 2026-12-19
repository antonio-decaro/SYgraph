#!/usr/bin/env python3
"""Fig. 3 (v2): BFS (s = 1) and s-BFS (s = 2) on DBLP and the four large inputs, every strategy by several frameworks, GPU and
CPU (data: run_frameworks.sh, results/v100s-sbfs/raw.csv; see README.md, section "Fig. 3 (v2)").

Per input: bars grouped by strategy, its GPU frameworks then its CPU ones (hatched). One hue per strategy (clique, star / s-line, sparse
LA, native), one shade per framework. Time to solution is stacked on a log axis: compute (solid) under conversion
(light). Peak memory below (GPU memory for GPU bars, resident set for CPU bars). OOM and timeout runs are hollow bars hatched in their own colour, labelled on top, capped at the timeout (time) and at the device memory (memory; projected sizes are in the CSV only); every panel has the same slots, a run that does not exist is a red x (n/a). Sized for a 7 in wide figure* strip (legend: a row per strategy, then the key).
Our GPU native implementation is left out (SHOW_OURS).

The setup (dataset aliases, pins, save()) follows the first cell of ../sc27_plots.ipynb; the cells below are meant to
replace the notebook's Fig. 3 section once that is agreed.

Usage: fig3_frameworks.py [raw.csv]   -> ../figures/strategies.{png,pdf,csv}
"""
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

SC27_DIR = Path(os.environ.get("SC27_DIR", Path(__file__).resolve().parent.parent))
FIGURES = SC27_DIR / "figures"
FIGURES.mkdir(exist_ok=True)
sns.set_theme(context="paper", style="whitegrid", font_scale=1.1)
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42, "savefig.bbox": "tight", "savefig.dpi": 300})
DATASETS = pd.DataFrame([("coauth-DBLP", "DBLP"), ("com-orkut", "OK-C"), ("livejournal", "LJ-G"), ("web", "WEB-T"), ("orkut-group", "OK-G")],
                        columns=["input", "alias"])
_stats = SC27_DIR / "strategies" / "results" / "v100s" / "stats"
DATASETS["pins"] = [json.load(open(_stats / f"{g}.stats.json"))["pins"] for g in DATASETS["input"]]
DATASETS = DATASETS.sort_values("pins").reset_index(drop=True)
DATASETS["pins_label"] = [f"{p / 1e6:.0f}M" for p in DATASETS["pins"]]
ALIAS = dict(zip(DATASETS["input"], DATASETS["alias"]))


def save(fig, data, name):
    fig.savefig(FIGURES / f"{name}.png")
    fig.savefig(FIGURES / f"{name}.pdf")
    data.to_csv(FIGURES / f"{name}.csv", index=False)
    print("saved", *(FIGURES / f"{name}.{ext}" for ext in ("png", "pdf", "csv")), sep="\n  ")


if len(sys.argv) > 1:
    os.environ["FIG3_RAW"] = sys.argv[1]

# --- load ---
def load(path):
    return pd.read_csv(path, keep_default_na=False, na_values=[""])  # "n/a" is a status, not a missing value


RESULTS = SC27_DIR / "strategies" / "results"
FIG3_RAW = Path(os.environ.get("FIG3_RAW", RESULTS / "v100s-sbfs" / "raw.csv"))
FIG3_INPUTS = ["coauth-DBLP", "com-orkut", "livejournal", "web", "orkut-group"]  # DBLP: the one where clique expansion fits
FIG3_TIMEOUT_MS = 30 * 60 * 1000  # run_frameworks.sh kills a run after 30 minutes
SHOW_OURS = False  # our GPU native implementation (SYgraph) is kept for the evaluation, not shown in Fig. 3
raw3 = load(FIG3_RAW)
raw3 = raw3[raw3["input"].isin(FIG3_INPUTS)]
if not SHOW_OURS:
    raw3 = raw3[~((raw3["strategy"] == "native") & (raw3["framework"] == "sygraph"))]
print(len(raw3), "rows:", raw3.groupby(["algorithm", "status"]).size().to_dict())

# --- summarize ---
# One bar per (strategy, framework, device): a hue per strategy, a shade per framework; CPU bars hatched.
STRATEGY_HUE = {"clique": "Purples", "star": "Blues", "spla": "Oranges", "native": "Greens"}
STRATEGY_NAME = {"clique": "Clique exp.", "star": "Star exp. / s-line", "spla": "Sparse LA", "native": "Native hypergraph"}
FRAMEWORK_NAME = {"-": "", "sygraph": "SYgraph", "gunrock": "Gunrock", "cugraph": "cuGraph", "cusparse": "cuSPARSE",
                  "gapbs": "GAPBS", "ligra": "Ligra", "graphblas": "GraphBLAS", "hygra": "Hygra", "nwhypergraph": "NWHypergraph"}
BARS = [  # (strategy, framework, device) in plotting order: grouped by strategy, its GPU frameworks then its CPU ones
    ("clique", "sygraph", "gpu"), ("clique", "gunrock", "gpu"), ("clique", "cugraph", "gpu"), ("clique", "gapbs", "cpu"), ("clique", "ligra", "cpu"),
    ("star", "sygraph", "gpu"), ("star", "gunrock", "gpu"), ("star", "cugraph", "gpu"), ("star", "gapbs", "cpu"), ("star", "ligra", "cpu"),
    ("spla", "cusparse", "gpu"), ("spla", "graphblas", "cpu"),
    ("native", "sygraph", "gpu"), ("native", "hygra", "cpu"), ("native", "nwhypergraph", "cpu"),
]
PANELS3 = [("bfs", "BFS (s = 1)"), ("sbfs-s2", "s-BFS (s = 2)")]
GPU_MEM_MB = 32 * 1024  # V100S
HOST_CAP_MB = 160 * 1024  # run_frameworks.sh kills a CPU run above it


def bar_color(strategy, framework):
    """Shade of the strategy's seaborn palette: frameworks of one strategy get distinct, ordered shades (darkest first)."""
    fws = list(dict.fromkeys(f for s, f, _ in BARS if s == strategy))
    shades = sns.color_palette(STRATEGY_HUE[strategy], len(fws) + 2)[::-1]
    return shades[1 + fws.index(framework)]


def summarize3(group):
    ok = group[group["status"] == "ok"]
    status = "ok" if len(ok) else group["status"].mode().iloc[0]
    out = {"status": status, "runs_ok": len(ok)}
    for col in ["conversion_ms", "compute_ms", "peak_mem_mb", "reached"]:
        out[col] = ok[col].median() if len(ok) else np.nan
    out["projected_mb"] = group["projected_mb"].max()
    out["peak_mem_at_kill_mb"] = group["peak_mem_mb"].max() if status == "timeout" else np.nan
    return pd.Series(out)


fig3 = raw3.groupby(["algorithm", "input", "strategy", "framework", "device"]).apply(summarize3, include_groups=False).reset_index()
fig3["conversion_ms"] = fig3["conversion_ms"].fillna(0).where(fig3["status"] == "ok")  # Hygra reads its own format: none
fig3["total_ms"] = fig3["conversion_ms"] + fig3["compute_ms"]
fig3["conversion_share"] = fig3["conversion_ms"] / fig3["total_ms"]
fig3 = fig3.merge(DATASETS[["input", "alias", "pins"]], on="input")
fig3["label"] = [f"{STRATEGY_NAME[s]}" + (f" ({FRAMEWORK_NAME[f]})" if f != "-" else "") + f", {d.upper()}"
                 for s, f, d in zip(fig3["strategy"], fig3["framework"], fig3["device"])]
fig3["memory"] = np.where(fig3["device"] == "gpu", "gpu", "host")
# Every run that finished must reach the same nodes as the others of its kind (checked by run_frameworks.sh too):
# s = 1 reaches vertices (native, sparse LA on the GPU) or vertices + hyperedges (graph frameworks on the star
# expansion, GraphBLAS); s = 2 reaches hyperedges.
for (algo, g), d in fig3[fig3["status"] == "ok"].groupby(["algorithm", "input"]):
    assert d["reached"].nunique() <= 2 if algo == "bfs" else d["reached"].nunique() == 1, (algo, g, d["reached"].unique())
# Time to solution relative to the fastest GPU run that finished (> 1: slower).
best = fig3[(fig3["status"] == "ok") & (fig3["device"] == "gpu")].groupby(["algorithm", "input"])["total_ms"].min()
fig3["total_vs_best_gpu"] = fig3["total_ms"].values / best.reindex(list(zip(fig3["algorithm"], fig3["input"]))).values


# --- plot ---
order = [g for g in DATASETS["input"] if g in FIG3_INPUTS and g in set(fig3["input"])]
bars = [b for b in BARS if SHOW_OURS or b != ("native", "sygraph", "gpu")]
present = set(zip(fig3["algorithm"], fig3["strategy"], fig3["framework"], fig3["device"]))


def layout(algo):
    """Bars of one panel (every panel has the same slots: one without a run, e.g. Hygra for s-BFS, shows n/a), GPU count, width."""
    pb = bars
    gaps = [sum(1 for j in range(1, i + 1) if pb[j][0] != pb[j - 1][0]) for i in range(len(pb))]  # strategy changes so far
    return pb, gaps, 0.84 / (len(pb) + STRATEGY_GAP * gaps[-1])


STRATEGY_GAP = 0.35  # slots of space between two strategies


def xpos(i_input, i_bar, gaps, slot):
    return i_input - 0.42 + slot * (i_bar + 0.5 + STRATEGY_GAP * gaps[i_bar])

import colorsys

import matplotlib
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, NullLocator

FAILED = {  # runs that did not finish: a hollow bar in the strategy colour, hatched, its label on top
    "oom": dict(hatch="xxxx", text="OOM", label="OOM: out of memory"),
    "timeout": dict(hatch="....", text="TO", label="TO: timeout"),
}
NA_MS = 1.4  # marker size (pt): narrower than a slot, so neighbouring marks stay apart
STATUS_MARK = {  # no bar: a marker at the foot of the slot
    "timeout": dict(marker="v", color="black", label="Timeout (30 min)"),
    "n/a": dict(marker="x", color="#c0392b", label="n/a: not applicable"),
    "error": dict(marker="*", color="black", label="Error"),
    "invalid": dict(marker="*", color="black", label="Invalid"),
}
TIME_TICKS = [(1, "1 ms"), (10, "10 ms"), (100, "100 ms"), (1e3, "1 s"), (1e4, "10 s"), (1e5, "100 s"), (6e5, "10 min"), (3.6e6, "1 h")]
MEM_TICKS = [(100, "100 MB"), (1024, "1 GB"), (10 * 1024, "10 GB"), (100 * 1024, "100 GB"), (1024**2, "1 TB")]


def failed_bar(ax, x, top, floor, slot, c, status, labels):
    """Hollow bar from the floor to `top`, outlined and hatched in the bar's own colour; its label is queued in `labels`."""
    f = FAILED[status]
    h, l, sat = colorsys.rgb_to_hls(*c[:3])
    hc = colorsys.hls_to_rgb(h, min(l, 0.6), max(sat, 0.35))  # pale shades: same hue, darker, so the hatch reads solid
    for patch in ax.bar(x, top - floor, bottom=floor, width=slot, facecolor="white", edgecolor=hc, lw=0.6, hatch=f["hatch"]):
        thick_hatch(patch)
    labels.append((x, top, f["text"], c))


def thick_hatch(artist, width=0.8):
    """Draw this artist's hatch thicker than the others (matplotlib takes the hatch width from rcParams at draw time)."""
    draw = artist.draw

    def draw_thick(renderer):
        with matplotlib.rc_context({"hatch.linewidth": width}):
            draw(renderer)
    artist.draw = draw_thick


def draw_labels(ax, labels, slot):
    """One label on top of each run of adjacent failed bars with the same label and height (a label per bar would overlap)."""
    runs = []
    for x, top, text, c in labels:
        if runs and text == runs[-1][2] and top == runs[-1][1] and x - runs[-1][0][-1] < slot * (1 + STRATEGY_GAP) + 1e-9:
            runs[-1][0].append(x)
            runs[-1][3].append(c)
        else:
            runs.append(([x], top, text, [c]))
    merged = []  # nearby runs of the same label at different heights: one label over the tallest (they would overlap)
    for run in runs:
        if merged and run[2] == merged[-1][2] and run[0][0] - merged[-1][0][-1] < 2.5 * slot:
            xs, top, text, cs = merged[-1]
            merged[-1] = (xs + run[0], max(top, run[1]), text, cs + run[3])
        else:
            merged.append(run)
    for xs, top, text, cs in merged:
        color = dark(cs[0]) if len(cs) == 1 else "#404040"  # a run spans several frameworks: neutral
        ax.text((xs[0] + xs[-1]) / 2, top * 1.2, text, rotation=0 if len(xs) > 3 else 90, ha="center", va="bottom",
                fontsize=5.5, color=color)


def dark(c):
    return tuple(0.55 * v for v in c[:3])


def set_ticks(ax, ticks):
    ax.yaxis.set_major_locator(FixedLocator([t for t, _ in ticks]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels([l for _, l in ticks])


# Sized for a full-width (figure*) placement in the two-column paper: 7 in wide, printed at 100 %.
sns.set_theme(context="paper", style="whitegrid", rc={"font.size": 7, "axes.titlesize": 8, "axes.labelsize": 7, "xtick.labelsize": 6,
              "ytick.labelsize": 6, "legend.fontsize": 6, "axes.linewidth": 0.6, "grid.linewidth": 0.4, "hatch.linewidth": 0.4,
              "xtick.major.pad": 2, "ytick.major.pad": 1})
fig, axes = plt.subplots(2, len(PANELS3), figsize=(7.16, 3.0), sharex=True, squeeze=False)
lw = 0.25
seen = set()
for col, (algo, title) in enumerate(PANELS3):
    data = fig3[fig3["algorithm"] == algo].set_index(["input", "strategy", "framework", "device"])
    pbars, gaps, slot = layout(algo)
    for row in range(2):
        ax = axes[row, col]
        ax.set_yscale("log")
        floor = 0.5 if row == 0 else 50
        for gi, g in enumerate(order):
            labels = []
            for bi, (s, f, d) in enumerate(pbars):
                x = xpos(gi, bi, gaps, slot)
                r = data.loc[(g, s, f, d)] if (g, s, f, d) in data.index else pd.Series({"status": "n/a"})
                c = bar_color(s, f)
                hatch = "////" if d == "cpu" else None
                if r["status"] == "ok":
                    if row == 0:
                        ax.bar(x, r["compute_ms"] - floor, bottom=floor, width=slot, color=c, edgecolor="black", lw=lw, hatch=hatch)
                        if r["conversion_ms"] > 0:
                            ax.bar(x, r["conversion_ms"], bottom=r["compute_ms"], width=slot, color=c, alpha=0.35,
                                   edgecolor="black", lw=lw, hatch=hatch)
                    else:
                        ax.bar(x, r["peak_mem_mb"] - floor, bottom=floor, width=slot, color=c, edgecolor="black", lw=lw, hatch=hatch)
                elif r["status"] in FAILED:
                    if row == 0:  # never finished: up to the timeout line
                        top = FIG3_TIMEOUT_MS
                    else:  # up to the memory it ran out of (projected sizes are in the CSV only)
                        top = GPU_MEM_MB if d == "gpu" else HOST_CAP_MB
                        if r["status"] == "timeout":  # resident set when it was killed
                            top = min(top, r["peak_mem_at_kill_mb"])
                    failed_bar(ax, x, top, floor, slot, c, r["status"], labels)
                    seen.add(r["status"])
                else:
                    m = STATUS_MARK.get(r["status"], STATUS_MARK["error"])  # one per slot (a slot is ~2.6 pt wide)
                    ax.plot([x], [floor * 1.6], ls="none", marker=m["marker"], color=m["color"], ms=NA_MS, mew=0.6,
                            clip_on=False, zorder=5)
                    seen.add(r["status"])
            draw_labels(ax, labels, slot)
            if gi < len(order) - 1:
                ax.axvline(gi + 0.5, color="#bbbbbb", lw=0.5)
        if row == 0:
            ax.set_ylim(floor, FIG3_TIMEOUT_MS * 25)
            set_ticks(ax, TIME_TICKS)
            ax.axhline(FIG3_TIMEOUT_MS, color="black", lw=0.5, ls="--")
            ax.text(-0.47, FIG3_TIMEOUT_MS * 0.75, "30 min timeout", fontsize=5, va="top", ha="left")
            ax.set_title(title)
            ax.set_ylabel("Time to solution" if col == 0 else "")
        else:
            ax.set_ylim(floor, 1.6 * 1024**2)
            set_ticks(ax, MEM_TICKS)
            ax.axhline(GPU_MEM_MB, color="black", lw=0.5, ls="--")
            ax.text(-0.47, GPU_MEM_MB * 0.8, "32 GB GPU", fontsize=5, va="top")
            ax.axhline(HOST_CAP_MB, color="black", lw=0.5, ls="-.")
            ax.text(-0.47, HOST_CAP_MB * 0.8, "160 GB host cap", fontsize=5, va="top")
            ax.set_ylabel("Peak memory" if col == 0 else "")
        ax.grid(axis="x", visible=False)
    axes[1, col].set_xticks(range(len(order)), [f"{ALIAS[g]}\n{DATASETS.set_index('input').loc[g, 'pins_label']}" for g in order])
    # Arrow under the x axis: inputs are ordered by size.
    axes[1, col].annotate("", xy=(0.98, -0.30), xytext=(0.02, -0.30), xycoords="axes fraction",
                          arrowprops=dict(arrowstyle="->", color="black", lw=0.6))
    axes[1, col].text(0.5, -0.33, "Increasing size (pins)", transform=axes[1, col].transAxes, ha="center", va="top", fontsize=6.5)

# Legend, wide and short: one row per strategy (its GPU frameworks, then its CPU ones), then a key row.
blank = Patch(visible=False)
columns = []
for strategy in STRATEGY_NAME:
    entries = [(blank, STRATEGY_NAME[strategy])]
    for s, f, d in bars:
        if s == strategy and f != "-":
            entries.append((Patch(facecolor=bar_color(s, f), edgecolor="black", lw=lw, hatch="////" if d == "cpu" else None),
                            f"{FRAMEWORK_NAME[f]} ({d.upper()})"))
    columns.append(entries)
key = [(Patch(facecolor="#808080", edgecolor="black", lw=lw), "compute"),
       (Patch(facecolor="#808080", alpha=0.35, edgecolor="black", lw=lw), "conversion (light)")]
for st, f in FAILED.items():
    if st in seen:
        key.append((Patch(facecolor="white", edgecolor="#505050", hatch=f["hatch"], lw=0.6), f["label"]))
for st, m in STATUS_MARK.items():
    if st in seen and st not in FAILED:
        key.append((Line2D([], [], ls="none", marker=m["marker"], color=m["color"], ms=3.5, mew=0.8), m["label"]))
rows = columns
ncols = max(len(r) for r in rows)
handles, labels = [], []
for j in range(ncols):  # matplotlib fills a legend column by column
    for r in rows:
        h, l = r[j] if j < len(r) else (blank, "")
        handles.append(h)
        labels.append(l)
fig.tight_layout(h_pad=0.4, w_pad=0.8)
leg_kw = dict(loc="lower center", frameon=False, fontsize=6, handlelength=1.4, handleheight=0.8, columnspacing=1.2, labelspacing=0.25)
fig.legend([h for h, _ in key], [l for _, l in key], ncol=len(key), bbox_to_anchor=(0.5, 0.975), **leg_kw)
leg = fig.legend(handles, labels, ncol=ncols, bbox_to_anchor=(0.5, 1.03), **leg_kw)
heads = {STRATEGY_NAME[s] for s in STRATEGY_NAME}
for t in leg.get_texts():
    if t.get_text() in heads:
        t.set_fontweight("bold")
plotted = fig3[["algorithm", "input", "alias", "pins", "strategy", "framework", "device", "label", "status", "runs_ok", "conversion_ms",
                "compute_ms", "total_ms", "conversion_share", "peak_mem_mb", "memory", "projected_mb", "peak_mem_at_kill_mb", "reached", "total_vs_best_gpu"]]
save(fig, plotted, "strategies")


# --- table ---
cells = [f"{c:,.0f} + {t:,.0f} ms / {m:,.0f} MB" if st == "ok" else (f"OOM ({p / 1024:,.0f} GB proj.)" if st == "oom" and pd.notna(p) else st.upper())
         for c, t, m, st, p in zip(fig3["conversion_ms"], fig3["compute_ms"], fig3["peak_mem_mb"], fig3["status"], fig3["projected_mb"])]
table = fig3.assign(cell=cells, bar=[f"{s}/{f}/{d}" for s, f, d in zip(fig3["strategy"], fig3["framework"], fig3["device"])]).pivot(
    index=["algorithm", "alias"], columns="bar", values="cell")
with pd.option_context("display.width", 250, "display.max_columns", 20):
    print(table.T)
