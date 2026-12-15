#!/usr/bin/env python3
"""Summarises a benchmark run: median time per framework, algorithm and graph, and SYgraph's speedup.

Writes summary.csv, summary.md and, when matplotlib is installed, one chart per algorithm (<algo>.png)
into the results directory.

Usage: summarize.py <results_dir> [--baseline sygraph]
"""

import argparse
import os

import pandas as pd


def markdown_table(df):
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join([df.index.name or ""] + cols) + " |", "|" + "---|" * (len(cols) + 1)]
    for idx, row in df.iterrows():
        cells = ["" if pd.isna(v) else (f"{v:.3f}" if isinstance(v, float) else str(v)) for v in row]
        lines.append("| " + " | ".join([str(idx)] + cells) + " |")
    return "\n".join(lines)


def plot(df, algo, out_dir, frameworks):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = df[df.algorithm == algo].pivot(index="graph", columns="framework", values="median_ms")
    data = data[[f for f in frameworks if f in data.columns]]
    ax = data.plot.bar(figsize=(9, 4), logy=True, width=0.8, rot=30)
    ax.set_ylabel("median time (ms, log scale)")
    ax.set_xlabel("")
    ax.set_title(algo.upper())
    ax.grid(axis="y", which="major", alpha=0.3)
    ax.legend(frameon=False)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, f"{algo}.png"), dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("results")
    parser.add_argument("--baseline", default="sygraph")
    args = parser.parse_args()

    raw = pd.read_csv(os.path.join(args.results, "raw.csv"))
    ok = raw[raw.status == "ok"]
    failed = raw[raw.status != "ok"].groupby(["framework", "algorithm", "graph", "status"]).size()

    stats = (ok.groupby(["algorithm", "graph", "framework"]).time_ms
             .agg(median_ms="median", min_ms="min", max_ms="max", runs="count").reset_index())
    stats.to_csv(os.path.join(args.results, "summary.csv"), index=False)

    frameworks = [args.baseline] + sorted(set(stats.framework) - {args.baseline})
    report = [f"# Benchmark summary: {os.path.basename(os.path.normpath(args.results))}", ""]
    env = os.path.join(args.results, "env.txt")
    if os.path.exists(env):
        report += ["```", open(env).read().strip(), "```", ""]
    report += ["Median time in ms. Speedup = framework time / " + args.baseline + " time (> 1: " + args.baseline +
               " is faster).", ""]

    for algo in stats.algorithm.unique():
        table = stats[stats.algorithm == algo].pivot(index="graph", columns="framework", values="median_ms")
        table = table[[f for f in frameworks if f in table.columns]]
        if args.baseline in table.columns:
            for fw in table.columns:
                if fw != args.baseline:
                    table[f"speedup vs {fw}"] = table[fw] / table[args.baseline]
        table.index.name = "graph"
        report += [f"## {algo}", "", markdown_table(table), ""]
        try:
            plot(stats, algo, args.results, frameworks)
            report += [f"![{algo}]({algo}.png)", ""]
        except ImportError:
            pass

    if len(failed):
        report += ["## Failed runs", "", "```", failed.to_string(), "```", ""]

    with open(os.path.join(args.results, "summary.md"), "w") as f:
        f.write("\n".join(report))
    print("\n".join(report))


if __name__ == "__main__":
    main()
