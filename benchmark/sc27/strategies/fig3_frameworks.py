#!/usr/bin/env python3
"""Fig. 3 (v2): BFS (s = 1) and s-BFS (s = 2) on DBLP and the four large inputs, every strategy by several frameworks, GPU and
CPU (data: run_frameworks.sh, results/v100s-sbfs/raw.csv; see README.md, section "Fig. 3 (v2)").

Per input: GPU bars, a dotted line, then the CPU bars (hatched). One hue per strategy (clique, star / s-line, sparse
LA, native), one shade per framework. Time to solution is stacked on a log axis: compute (solid) under conversion
(light). Peak memory below (GPU memory for GPU bars, resident set for CPU bars). OOM and timeout runs are hollow hatched bars labelled on top (memory: the projected size, else the device limit; for a timeout, the resident set at the kill); n/a is a marker.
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
STRATEGY_HUE = {"clique": "Greys", "star": "Blues", "spla": "Oranges", "native": "Greens"}
STRATEGY_NAME = {"clique": "Clique exp.", "star": "Star exp. / s-line", "spla": "Sparse LA", "native": "Native hypergraph"}
FRAMEWORK_NAME = {"-": "", "sygraph": "SYgraph", "gunrock": "Gunrock", "cugraph": "cuGraph", "cusparse": "cuSPARSE",
                  "gapbs": "GAPBS", "ligra": "Ligra", "graphblas": "GraphBLAS", "hygra": "Hygra", "nwhypergraph": "NWHypergraph"}
BARS = [  # (strategy, framework, device) in plotting order: GPU first, then CPU
    ("clique", "sygraph", "gpu"), ("clique", "gunrock", "gpu"), ("clique", "cugraph", "gpu"),
    ("clique", "-", "gpu"),  # s-BFS: not expressible on the clique expansion (n/a marker)
    ("star", "sygraph", "gpu"), ("star", "gunrock", "gpu"), ("star", "cugraph", "gpu"),
    ("spla", "cusparse", "gpu"), ("native", "sygraph", "gpu"),
    ("clique", "gapbs", "cpu"), ("clique", "ligra", "cpu"), ("clique", "-", "cpu"), ("star", "gapbs", "cpu"), ("star", "ligra", "cpu"), ("spla", "graphblas", "cpu"),
    ("native", "hygra", "cpu"), ("native", "nwhypergraph", "cpu"),
]
PANELS3 = [("bfs", "BFS (s = 1)"), ("sbfs-s2", "s-BFS (s = 2)")]
GPU_MEM_MB = 32 * 1024  # V100S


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
    """Bars of one panel (a framework without the algorithm, e.g. Hygra for s-BFS, gets no slot), GPU count, width."""
    pb = [b for b in bars if (algo, *b) in present]
    n_gpu = sum(1 for b in pb if b[2] == "gpu")
    return pb, n_gpu, 0.8 / (len(pb) + 0.6)  # 0.6 slot of gap between the GPU and the CPU bars


def xpos(i_input, i_bar, n_gpu, slot):
    return i_input - 0.4 + slot * (i_bar + 0.5 + (0.6 if i_bar >= n_gpu else 0))

from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, NullLocator

FAILED = {  # runs that did not finish: a hollow bar in the strategy colour, hatched, its label on top
    "oom": dict(hatch="xxxx", color="#c0392b", text="OOM", label="OOM: out of memory (memory: projected size)"),
    "timeout": dict(hatch="....", color="#c0392b", text="TO", label="TO: timeout (30 min; memory: at the kill)"),
}
STATUS_MARK = {  # no bar: a marker at the foot of the slot
    "timeout": dict(marker="v", color="black", label="Timeout (30 min)"),
    "n/a": dict(marker="o", color="#9e9e9e", mfc="white", label="n/a (not expressible)"),
    "error": dict(marker="*", color="black", label="Error"),
    "invalid": dict(marker="*", color="black", label="Invalid"),
}
TIME_TICKS = [(1, "1 ms"), (10, "10 ms"), (100, "100 ms"), (1e3, "1 s"), (1e4, "10 s"), (1e5, "100 s"), (6e5, "10 min"), (3.6e6, "1 h")]
MEM_TICKS = [(100, "100 MB"), (1024, "1 GB"), (10 * 1024, "10 GB"), (100 * 1024, "100 GB"), (1024**2, "1 TB"),
             (10 * 1024**2, "10 TB"), (100 * 1024**2, "100 TB"), (1024**3, "1 PB")]


def failed_bar(ax, x, top, floor, slot, c, status):
    """Hollow bar from the floor to `top` (light strategy colour, red hatching, strategy-colour outline), label on top."""
    f = FAILED[status]
    ax.bar(x, top - floor, bottom=floor, width=slot, facecolor=(*c[:3], 0.18), edgecolor=f["color"], lw=0, hatch=f["hatch"])
    ax.bar(x, top - floor, bottom=floor, width=slot, facecolor="none", edgecolor=c, lw=0.9)
    ax.text(x, top * 1.25, f["text"], rotation=90, ha="center", va="bottom", fontsize=6, color=f["color"], fontweight="bold")


def set_ticks(ax, ticks):
    ax.yaxis.set_major_locator(FixedLocator([t for t, _ in ticks]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.set_yticklabels([l for _, l in ticks])


sns.set_theme(context="paper", style="whitegrid", font_scale=1.1)
fig, axes = plt.subplots(2, len(PANELS3), figsize=(7.2 * len(PANELS3), 6.0), sharex=True, squeeze=False)
seen = set()
for col, (algo, title) in enumerate(PANELS3):
    data = fig3[fig3["algorithm"] == algo].set_index(["input", "strategy", "framework", "device"])
    pbars, n_gpu, slot = layout(algo)
    for row in range(2):
        ax = axes[row, col]
        ax.set_yscale("log")
        floor = 0.5 if row == 0 else 50
        for gi, g in enumerate(order):
            for bi, (s, f, d) in enumerate(pbars):
                x = xpos(gi, bi, n_gpu, slot)
                if (g, s, f, d) not in data.index:
                    continue
                r = data.loc[(g, s, f, d)]
                c = bar_color(s, f)
                hatch = "////" if d == "cpu" else None
                if r["status"] == "ok":
                    if row == 0:
                        ax.bar(x, r["compute_ms"] - floor, bottom=floor, width=slot, color=c, edgecolor="black", lw=0.4, hatch=hatch)
                        if r["conversion_ms"] > 0:
                            ax.bar(x, r["conversion_ms"], bottom=r["compute_ms"], width=slot, color=c, alpha=0.35,
                                   edgecolor="black", lw=0.4, hatch=hatch)
                    else:
                        ax.bar(x, r["peak_mem_mb"] - floor, bottom=floor, width=slot, color=c, edgecolor="black", lw=0.4, hatch=hatch)
                elif r["status"] in FAILED:
                    if row == 0:  # never finished: up to the timeout line
                        top = FIG3_TIMEOUT_MS
                    elif r["status"] == "timeout":  # resident set when it was killed
                        top = r["peak_mem_at_kill_mb"]
                    elif pd.notna(r["projected_mb"]):  # the size it would have needed
                        top = r["projected_mb"]
                    else:  # what it ran out of
                        top = GPU_MEM_MB if d == "gpu" else 160 * 1024
                    failed_bar(ax, x, top, floor, slot, c, r["status"])
                    seen.add(r["status"])
                else:
                    m = STATUS_MARK.get(r["status"], STATUS_MARK["error"])
                    ax.plot([x], [floor * 1.6], ls="none", marker=m["marker"], color=m["color"], mfc=m.get("mfc", m["color"]),
                            mec=m["color"], ms=5, clip_on=False, zorder=5)
                    seen.add(r["status"])
            if gi < len(order) - 1:
                ax.axvline(gi + 0.5, color="#bbbbbb", lw=0.6)
            ax.axvline(xpos(gi, n_gpu, n_gpu, slot) - slot * 0.8, color="black", lw=0.6, ls=":")  # GPU | CPU
        if row == 0:
            ax.set_ylim(floor, FIG3_TIMEOUT_MS * 40)
            set_ticks(ax, TIME_TICKS)
            ax.axhline(FIG3_TIMEOUT_MS, color="black", lw=0.6, ls="--")
            ax.text(-0.45, FIG3_TIMEOUT_MS * 0.8, "30 min timeout", fontsize=7, va="top", ha="left")
            ax.set_title(title)
            ax.set_ylabel("Time to solution" if col == 0 else "")
        else:
            ax.set_ylim(floor, 60 * 1024**3)
            set_ticks(ax, MEM_TICKS)
            ax.axhline(GPU_MEM_MB, color="black", lw=0.8, ls="--")
            ax.text(-0.45, GPU_MEM_MB * 1.2, "32 GB (GPU bars)", fontsize=7, va="bottom")
            ax.axhline(160 * 1024, color="black", lw=0.6, ls="-.")
            ax.text(-0.45, 160 * 1024 * 1.2, "160 GB host cap (CPU bars)", fontsize=7, va="bottom")
            ax.set_ylabel("Peak memory" if col == 0 else "")
        ax.grid(axis="x", visible=False)
    axes[1, col].set_xticks(range(len(order)), [f"{ALIAS[g]}\n{DATASETS.set_index('input').loc[g, 'pins_label']} pins" for g in order])
    # Arrow under the x axis: inputs are ordered by size.
    axes[1, col].annotate("", xy=(0.98, -0.30), xytext=(0.02, -0.30), xycoords="axes fraction",
                          arrowprops=dict(arrowstyle="->", color="black", lw=0.8))
    axes[1, col].text(0.5, -0.36, "Increasing size (pins)", transform=axes[1, col].transAxes, ha="center", va="top", fontsize=9)

# Legend: one column per strategy (its GPU frameworks, then its CPU ones), then a key column.
blank = Patch(visible=False)
columns = []
for strategy in STRATEGY_NAME:
    entries = [(blank, STRATEGY_NAME[strategy])]
    for s, f, d in bars:
        if s == strategy and f != "-":
            entries.append((Patch(facecolor=bar_color(s, f), edgecolor="black", lw=0.4, hatch="////" if d == "cpu" else None),
                            (FRAMEWORK_NAME[f] + " " if f != "-" else "") + f"({d.upper()})"))
    columns.append(entries)
key = [(blank, "Key"), (Patch(facecolor="#808080", edgecolor="black", lw=0.4), "compute"),
       (Patch(facecolor="#808080", alpha=0.35, edgecolor="black", lw=0.4), "conversion (stacked)"),
       (Patch(facecolor="white", edgecolor="black", lw=0.4, hatch="////"), "CPU (right of the dotted line)")]
for st, f in FAILED.items():
    if st in seen:
        key.append((Patch(facecolor=(0.5, 0.5, 0.5, 0.18), edgecolor=f["color"], hatch=f["hatch"], lw=0), f["label"]))
for st, m in STATUS_MARK.items():
    if st in seen and st not in FAILED:
        key.append((Line2D([], [], ls="none", marker=m["marker"], color=m["color"], mfc=m.get("mfc", m["color"]), ms=6), m["label"]))
columns.append(key)
nrows = max(len(c) for c in columns)
handles, labels = [], []
for c in columns:  # matplotlib fills a legend column by column
    c = c + [(blank, "")] * (nrows - len(c))
    handles += [h for h, _ in c]
    labels += [l for _, l in c]
leg = fig.legend(handles, labels, loc="upper center", ncol=len(columns), frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 1.19),
                 handlelength=1.6, columnspacing=1.6)
heads = {STRATEGY_NAME[s] for s in STRATEGY_NAME} | {"Key"}
for t in leg.get_texts():
    if t.get_text() in heads:
        t.set_fontweight("bold")
fig.tight_layout()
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
