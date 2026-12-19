#!/usr/bin/env python3
"""Fig. 3 (v2): BFS (s = 1) and s-BFS (s = 2) on the four large inputs, every strategy by several frameworks, GPU and
CPU (data: run_frameworks.sh, results/v100s-sbfs/raw.csv; see README.md, section "Fig. 3 (v2)").

Per input: GPU bars, a dotted line, then the CPU bars (hatched). One hue per strategy (clique, star / s-line, sparse
LA, native), one shade per framework. Time to solution is stacked on a log axis: compute (solid) under conversion
(light). Peak memory below (GPU memory for GPU bars, resident set for CPU bars). OOM / timeout / n/a are marked; an OOM
with a projected size is drawn hollow in the memory panel. Our GPU native implementation is left out (SHOW_OURS).

The setup (dataset aliases, pins, save()) follows the first cell of ../sc27_plots.ipynb; the cells below are meant to
replace the notebook's Fig. 3 section once that is agreed.

Usage: fig3_frameworks.py [raw.csv]   -> ../figures/strategies_frameworks.{png,pdf,csv}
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
DATASETS = pd.DataFrame([("com-orkut", "OK-C"), ("livejournal", "LJ-G"), ("web", "WEB-T"), ("orkut-group", "OK-G")],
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
FIG3_INPUTS = ["com-orkut", "livejournal", "web", "orkut-group"]  # the large inputs only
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
    ("clique", "-", "gpu"), ("star", "sygraph", "gpu"), ("star", "gunrock", "gpu"), ("star", "cugraph", "gpu"),
    ("spla", "cusparse", "gpu"), ("native", "sygraph", "gpu"),
    ("clique", "-", "cpu"), ("star", "gapbs", "cpu"), ("star", "ligra", "cpu"), ("spla", "graphblas", "cpu"),
    ("native", "hygra", "cpu"), ("native", "nwhypergraph", "cpu"),
]
PANELS3 = [("bfs", "BFS (s = 1)"), ("sbfs-s2", "s-BFS (s = 2)")]
GPU_MEM_MB = 32 * 1024  # V100S


def bar_color(strategy, framework):
    """Shade of the strategy's hue: frameworks of one strategy get distinct, ordered shades."""
    fws = [f for s, f, _ in BARS if s == strategy]
    fws = list(dict.fromkeys(fws))
    k = fws.index(framework)
    return plt.get_cmap(STRATEGY_HUE[strategy])(0.75 - 0.4 * k / max(len(fws) - 1, 1) if len(fws) > 1 else 0.6)


def summarize3(group):
    ok = group[group["status"] == "ok"]
    status = "ok" if len(ok) else group["status"].mode().iloc[0]
    out = {"status": status, "runs_ok": len(ok)}
    for col in ["conversion_ms", "compute_ms", "peak_mem_mb", "reached"]:
        out[col] = ok[col].median() if len(ok) else np.nan
    out["projected_mb"] = group["projected_mb"].max()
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

STATUS_TEXT = {"oom": "OOM", "timeout": "Timeout", "n/a": "n/a", "error": "Error", "invalid": "Invalid"}
fig, axes = plt.subplots(2, len(PANELS3), figsize=(7.2 * len(PANELS3), 6.0), sharex=True, squeeze=False)
for col, (algo, title) in enumerate(PANELS3):
    data = fig3[fig3["algorithm"] == algo].set_index(["input", "strategy", "framework", "device"])
    pbars, n_gpu, slot = layout(algo)
    for row in range(2):
        ax = axes[row, col]
        ax.set_yscale("log")
        floor = 1 if row == 0 else 100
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
                else:
                    text = STATUS_TEXT.get(r["status"], r["status"])
                    if row == 1 and r["status"] == "oom" and pd.notna(r["projected_mb"]):
                        ax.bar(x, r["projected_mb"] - floor, bottom=floor, width=slot, facecolor="white", edgecolor=c, lw=0.8, hatch="xx")
                    ax.text(x, floor * 1.15, text, rotation=90, ha="center", va="bottom", fontsize=6)
            if gi < len(order) - 1:
                ax.axvline(gi + 0.5, color="#bbbbbb", lw=0.6)
            ax.axvline(xpos(gi, n_gpu, n_gpu, slot) - slot * 0.8, color="black", lw=0.6, ls=":")  # GPU | CPU
        ax.set_ylim(bottom=floor)
        if row == 0:
            ax.set_ylim(top=FIG3_TIMEOUT_MS * 3)
            ax.axhline(FIG3_TIMEOUT_MS, color="black", lw=0.6, ls="--")
            ax.set_title(title)
            ax.set_ylabel("Time to solution (ms)" if col == 0 else "")
        else:
            ax.axhline(GPU_MEM_MB, color="black", lw=0.8, ls="--")
            ax.text(-0.45, GPU_MEM_MB * 1.2, "32 GB (GPU bars)", fontsize=7, va="bottom")
            ax.axhline(160 * 1024, color="black", lw=0.6, ls="-.")
            ax.text(-0.45, 160 * 1024 * 1.2, "160 GB host cap (CPU bars)", fontsize=7, va="bottom")
            ax.set_ylim(top=4e7)
            ax.set_ylabel("Peak memory (MB)" if col == 0 else "")
        ax.grid(axis="x", visible=False)
    axes[1, col].set_xticks(range(len(order)), [f"{ALIAS[g]}\n{DATASETS.set_index('input').loc[g, 'pins_label']} pins" for g in order])
    axes[0, col].text(0.01, 0.97, "GPU | CPU (hatched) per input", transform=axes[0, col].transAxes, fontsize=7, va="top")

from matplotlib.patches import Patch
handles = [Patch(facecolor=bar_color(s, f), edgecolor="black", lw=0.4, hatch="////" if d == "cpu" else None,
                 label=(STRATEGY_NAME[s] + (f": {FRAMEWORK_NAME[f]}" if f != "-" else "")) + f" ({d.upper()})")
           for s, f, d in bars]
handles += [Patch(facecolor="#808080", edgecolor="black", lw=0.4, label="compute (solid)"),
            Patch(facecolor="#808080", alpha=0.35, edgecolor="black", lw=0.4, label="conversion (light, stacked)")]
fig.legend(handles=handles, loc="upper center", ncol=4, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 1.12))
fig.tight_layout()
plotted = fig3[["algorithm", "input", "alias", "pins", "strategy", "framework", "device", "label", "status", "runs_ok", "conversion_ms",
                "compute_ms", "total_ms", "conversion_share", "peak_mem_mb", "memory", "projected_mb", "reached", "total_vs_best_gpu"]]
save(fig, plotted, "strategies_frameworks")


# --- table ---
cells = [f"{c:,.0f} + {t:,.0f} ms / {m:,.0f} MB" if st == "ok" else (f"OOM ({p / 1024:,.0f} GB proj.)" if st == "oom" and pd.notna(p) else st.upper())
         for c, t, m, st, p in zip(fig3["conversion_ms"], fig3["compute_ms"], fig3["peak_mem_mb"], fig3["status"], fig3["projected_mb"])]
table = fig3.assign(cell=cells, bar=[f"{s}/{f}/{d}" for s, f, d in zip(fig3["strategy"], fig3["framework"], fig3["device"])]).pivot(
    index=["algorithm", "alias"], columns="bar", values="cell")
with pd.option_context("display.width", 250, "display.max_columns", 20):
    print(table.T)
