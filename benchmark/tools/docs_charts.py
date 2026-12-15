#!/usr/bin/env python3
"""Draws the speedup charts of the documentation's Performance page (docs/pages/performance.md).

Reads the summary.csv written by summarize.py and, for each algorithm in SELECTION, draws SYgraph's speedup over
every other framework on the selected graphs, as one SVG per algorithm.

Usage: docs_charts.py <summary.csv> [<output dir, default docs/images/performance>]
"""

import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

BASELINE = "sygraph"

# Algorithm -> graphs shown on the Performance page, in display order.
SELECTION = {
    "bfs": ["roadNet-CA", "road_usa", "hollywood-2009", "soc-LiveJournal1", "soc-orkut", "kron_g500-logn21",
            "indochina-2004", "soc-twitter-2010"],
    "sssp": ["roadNet-CA", "road_usa", "hollywood-2009", "soc-LiveJournal1", "soc-orkut", "indochina-2004",
             "soc-twitter-2010"],
    "bc": ["soc-LiveJournal1", "soc-orkut", "kron_g500-logn21", "soc-twitter-2010"],
    "kcore": ["road_usa", "hollywood-2009", "soc-orkut", "kron_g500-logn21", "soc-twitter-2010"],
    "tc": ["roadNet-CA", "road_usa", "hollywood-2009", "soc-orkut", "kron_g500-logn21"],
}

FRAMEWORKS = {"gunrock": ("Gunrock", "#257de0"), "cugraph": ("cuGraph", "#f47230")}
TEXT = "#191919"
TEXT_SECONDARY = "#666666"
GRID = "#e5e5e5"


def chart(stats, algo, graphs, out_path):
    times = stats[stats.algorithm == algo].pivot(index="graph", columns="framework", values="median_ms").loc[graphs]
    others = [fw for fw in FRAMEWORKS if fw in times.columns]
    bar = 0.8 / len(others)

    fig, ax = plt.subplots(figsize=(7.5, 0.55 * len(graphs) + 1.0))
    for i, fw in enumerate(others):
        name, color = FRAMEWORKS[fw]
        speedup = times[fw] / times[BASELINE]
        # First framework on top within each group.
        y = [g - 0.4 + bar * (i + 0.5) for g in range(len(graphs))]
        # Bars start at 1x, so their length is the speedup.
        ax.barh(y, speedup - 1.0, left=1.0, height=bar * 0.9, color=color, label=f"vs {name}")
        for yy, s in zip(y, speedup):
            ax.text(s * 1.04, yy, f"{s:.1f}x", va="center", ha="left", fontsize=8.5, color=TEXT)

    ax.set_xscale("log")
    top = max(2.0, (times[others].max(axis=1) / times[BASELINE]).max() * 1.8)
    ax.set_xlim(left=1.0, right=top)
    ax.set_xticks([t for t in (1, 2, 5, 10, 20, 50, 100) if t <= top])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_yticks(range(len(graphs)), graphs)
    ax.invert_yaxis()
    ax.set_xlabel("SYgraph speedup (log scale, higher is better)", color=TEXT_SECONDARY)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}x"))
    ax.grid(axis="x", which="major", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(TEXT_SECONDARY)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(colors=TEXT_SECONDARY, length=0)
    ax.tick_params(axis="y", colors=TEXT)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=len(others), frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, facecolor="white")
    plt.close(fig)


def main():
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    stats = pd.read_csv(sys.argv[1])
    out_dir = sys.argv[2] if len(sys.argv) == 3 else os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "..", "docs", "images", "performance")
    os.makedirs(out_dir, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5, "svg.fonttype": "none",
                         "svg.hashsalt": "sygraph"})
    for algo, graphs in SELECTION.items():
        chart(stats, algo, graphs, os.path.join(out_dir, f"{algo}.svg"))
        print(os.path.join(out_dir, f"{algo}.svg"))


if __name__ == "__main__":
    main()
