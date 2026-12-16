#!/usr/bin/env python3
"""Updates the documentation's Performance page (docs/pages/performance.md) from a benchmark run.

Reads raw.csv from a results directory and, for the algorithms and graphs in SELECTION:
- writes docs/performance/perf-data.js, the per-run times drawn by the interactive charts (perf-charts.js);
- rewrites the median-time tables of the page, between the "<!-- perf-table:<algo> -->" markers.

With a datasets directory ($BENCH_DATASETS, <graph>/<graph>.bin), it also describes the graphs: size, degrees and
symmetry computed from the binary files, the BFS depth read from SYgraph's BFS logs of the run, and the kind and
origin in DATASETS. They go into perf-data.js and the table between the "<!-- perf-datasets -->" markers. Needs numpy
for this part only.

With --hybrid, the results of studies/bfs-hybrid-sweep.sh (hybrid.csv): the per-run times of every alpha/beta pair and
of push-only and pull-only BFS go into docs/performance/perf-hybrid.js for the heatmaps, and the best pair of each graph
into the table between the "<!-- perf-table:hybrid -->" markers. The two parts are independent: either can be updated
alone.

Usage: docs_perf.py [<results dir> [<datasets dir>]] [--hybrid <sweep results dir>]
"""

import argparse

import csv
import json
import math
import os
import re
import statistics
import sys

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
PAGE = os.path.join(ROOT, "docs", "pages", "performance.md")
DATA = os.path.join(ROOT, "docs", "performance", "perf-data.js")
HYBRID_DATA = os.path.join(ROOT, "docs", "performance", "perf-hybrid.js")

BASELINE = "sygraph"
FRAMEWORKS = [("sygraph", "SYgraph"), ("gunrock", "Gunrock"), ("cugraph", "cuGraph"), ("tigr", "Tigr"), ("adds", "ADDS"),
              ("gap", "GAP (CPU)")]

# Algorithm -> graphs shown on the Performance page, in display order.
SELECTION = {
    "bfs": ["roadNet-CA", "road_usa", "hollywood-2009", "soc-LiveJournal1", "soc-orkut", "kron_g500-logn21",
            "indochina-2004", "soc-twitter-2010"],
    "sssp": ["roadNet-CA", "road_usa", "hollywood-2009", "soc-LiveJournal1", "soc-orkut", "kron_g500-logn21",
             "indochina-2004", "soc-twitter-2010"],
}

# Graph -> (kind, description, origin), in the order of the datasets table.
DATASETS = {
    "roadNet-CA": ("road network", "Road network of California: intersections and road segments.", "SNAP"),
    "road_usa": ("road network", "Road network of the whole United States, from the 9th DIMACS challenge.",
                 "SuiteSparse, DIMACS10"),
    "hollywood-2009": ("collaboration", "Actors linked when they appeared in the same film.", "LAW"),
    "soc-LiveJournal1": ("social", "LiveJournal friendship links, directed.", "SNAP"),
    "soc-orkut": ("social", "Friendships of the Orkut social network.", "Network Repository"),
    "kron_g500-logn21": ("synthetic", "Kronecker graph of the Graph500 generator, scale 21.",
                         "SuiteSparse, DIMACS10"),
    "indochina-2004": ("web", "Web crawl of the country domains of Indochina, directed.", "LAW"),
    "soc-twitter-2010": ("social", "Twitter follower graph of 2010.", "Network Repository"),
}


def read_runs(results):
    """(algorithm, graph, framework) -> [(source, time_ms)] of the successful runs."""
    runs = {}
    with open(os.path.join(results, "raw.csv")) as f:
        for row in csv.DictReader(f):
            if row["status"] != "ok":
                continue
            source = int(row["source"])
            label = source if source >= 0 else int(row["run"])
            key = (row["algorithm"], row["graph"], row["framework"])
            runs.setdefault(key, []).append((label, round(float(row["time_ms"]), 3)))
    return runs


def bfs_depths(results, graph):
    """Levels of each SYgraph BFS of the run on a graph ("Iterations" in its log), or [] without the log."""
    path = os.path.join(results, "logs", "sygraph", "bfs", f"{graph}.log")
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [int(m) for m in re.findall(r"Iterations: (\d+)", f.read())]


def describe(datasets, results):
    """Statistics of every graph in DATASETS, from its binary file."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import numpy as np
    from sygraph_bin import CSRFile

    out = []
    for graph, (kind, description, origin) in DATASETS.items():
        csr = CSRFile(os.path.join(datasets, graph, f"{graph}.bin"))
        degrees = np.diff(np.asarray(csr.row_offsets, dtype=np.int64))
        depths = bfs_depths(results, graph)
        out.append({
            "name": graph, "kind": kind, "description": description, "origin": origin,
            "vertices": csr.num_vertices, "edges": csr.num_edges,
            "avg_degree": round(csr.num_edges / csr.num_vertices, 2), "max_degree": int(degrees.max()),
            "symmetric": csr.is_symmetric(),
            "bfs_depth": statistics.median_low(depths) if depths else None,
        })
        print(f"  {graph}: {csr.num_vertices} vertices, {csr.num_edges} edges", flush=True)
    return out


def millions(n):
    return f"{n / 1e6:.1f} M"


def datasets_table(datasets):
    lines = ["| Graph | Description | Vertices | Edges | Avg. degree | Max. degree | Symmetric | BFS depth | Origin |",
             "|-------|-------------|-----:|-----:|-----:|-----:|:---:|-----:|-------|"]
    for d in datasets:
        depth = "" if d["bfs_depth"] is None else f"{d['bfs_depth']:g}"
        lines.append(f"| {d['name']} | {d['description']} | {millions(d['vertices'])} | {millions(d['edges'])} | "
                     f"{d['avg_degree']:.1f} | {d['max_degree']:,} | {'yes' if d['symmetric'] else 'no'} | {depth} | "
                     f"{d['origin']} |")
    return "\n".join(lines)


def replace_between(page, marker, body):
    pattern = re.compile(re.escape(marker) + r".*?" + re.escape(marker), re.S)
    if not pattern.search(page):
        sys.exit(f"{PAGE}: missing the {marker} markers")
    return pattern.sub(lambda _: f"{marker}\n{body}\n{marker}", page)


def fmt(ms):
    return f"{ms:,.1f}" if ms < 1000 else f"{ms:,.0f}"


def table(algo, runs):
    """Median time of every framework that ran the algorithm; after each other framework, SYgraph's speedup over it."""
    fws = [(fw, name) for fw, name in FRAMEWORKS if any(runs.get((algo, g, fw)) for g in SELECTION[algo])]
    header = ["Graph"] + [f"{name} (ms)" for _, name in fws]
    lines = ["| " + " | ".join(header) + " |", "|-------|" + "-----:|" * (len(header) - 1)]
    for graph in SELECTION[algo]:
        medians = {fw: statistics.median(t for _, t in runs[(algo, graph, fw)]) if runs.get((algo, graph, fw))
                   else None for fw, _ in fws}
        cells = [graph]
        for fw, _ in fws:
            ms = medians[fw]
            if ms is None:
                cells.append("–")
            elif fw == BASELINE:
                cells.append(fmt(ms))
            else:
                # Bold where SYgraph is faster; below 1x the other framework is.
                v = ms / medians[BASELINE]
                cells.append(f"{fmt(ms)} ({f'**{v:.1f}x**' if v >= 1 else f'{v:.2f}x'})")
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def read_hybrid(path):
    """Per-run times of the hybrid BFS sweep, grouped by graph and configuration ("push", "pull" or "alpha,beta")."""
    graphs, alphas, betas = {}, set(), set()
    with open(path) as f:
        for row in csv.DictReader(f):
            if row["status"] != "ok":
                continue
            if row["mode"] == "hybrid":
                alpha, beta = float(row["alpha"]), float(row["beta"])
                alphas.add(alpha)
                betas.add(beta)
                key = f"{alpha:g},{beta:g}"
            else:
                key = row["mode"]
            run = [int(row["source"]), round(float(row["time_ms"]), 3), int(row["pull_steps"] or 0),
                   int(row["iterations"] or 0)]
            graphs.setdefault(row["graph"], {}).setdefault(key, []).append(run)
    order = [g for g in SELECTION["bfs"] if g in graphs] + sorted(g for g in graphs if g not in SELECTION["bfs"])
    hybrid = {
        # As the strings of the run keys ("alpha,beta").
        "alphas": [f"{a:g}" for a in sorted(alphas)], "betas": [f"{b:g}" for b in sorted(betas)],
        "graphs": order, "runs": {g: graphs[g] for g in order},
    }
    hybrid["overall"] = hybrid_overall(hybrid)
    return hybrid


def hybrid_median(runs, key):
    return statistics.median(r[1] for r in runs[key]) if runs.get(key) else None


def hybrid_best(runs):
    """(key, median) of the fastest alpha/beta pair of one graph."""
    medians = {k: hybrid_median(runs, k) for k in runs if k not in ("push", "pull")}
    key = min(medians, key=medians.get)
    return key, medians[key]


def hybrid_overall(hybrid):
    """The alpha/beta pair with the highest geometric-mean speedup over push across the graphs that have it."""
    scores = {}
    for a in hybrid["alphas"]:
        for b in hybrid["betas"]:
            key, logs = f"{a},{b}", []
            for g in hybrid["graphs"]:
                runs = hybrid["runs"][g]
                push, ms = hybrid_median(runs, "push"), hybrid_median(runs, key)
                if push and ms:
                    logs.append(math.log(push / ms))
            if len(logs) == len(hybrid["graphs"]):
                scores[key] = sum(logs) / len(logs)
    return max(scores, key=scores.get).split(",") if scores else None


def param(v):
    """A threshold as shown on the page: 100000 -> 100k."""
    n = float(v)
    for unit, scale in (("M", 1e6), ("k", 1e3)):
        if n >= scale:
            return f"{n / scale:g}{unit}"
    return f"{n:g}"


def hybrid_table(hybrid):
    """Per graph: push, pull (when swept), the overall best pair and the graph's own best pair, with speedups over push."""
    overall = ",".join(hybrid["overall"]) if hybrid["overall"] else None
    has_pull = any(runs.get("pull") for runs in hybrid["runs"].values())
    header = ["Graph", "Push (ms)"] + (["Pull (ms)"] if has_pull else [])
    if overall:
        header.append(f"Hybrid, α={param(hybrid['overall'][0])} β={param(hybrid['overall'][1])} (ms)")
    header += ["Best α", "Best β", "Hybrid, best (ms)", "Pull levels (best)"]
    lines = ["| " + " | ".join(header) + " |", "|-------|" + "-----:|" * (len(header) - 1)]

    def cell(ms, push):
        if ms is None:
            return "–"
        if push is None:
            return fmt(ms)
        v = push / ms
        return f"{fmt(ms)} ({f'**{v:.2f}x**' if v >= 1 else f'{v:.2f}x'})"

    for graph in hybrid["graphs"]:
        runs = hybrid["runs"][graph]
        push = hybrid_median(runs, "push")
        key, best = hybrid_best(runs)
        alpha, beta = key.split(",")
        pulls = statistics.median_low(r[2] for r in runs[key])
        iters = statistics.median_low(r[3] for r in runs[key])
        cells = [graph, cell(push, None)]
        if has_pull:
            cells.append(cell(hybrid_median(runs, "pull"), push))
        if overall:
            cells.append(cell(hybrid_median(runs, overall), push))
        if not any(r[2] for k, v in runs.items() if k not in ("push", "pull") for r in v):
            # No pair ever pulls: every cell runs push with the hybrid's bookkeeping, so no pair is "best".
            alpha = beta = "–"
        else:
            alpha, beta = param(alpha), param(beta)
        cells += [alpha, beta, cell(best, push), f"{pulls} of {iters}"]
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("results", nargs="?", help="benchmark run (raw.csv)")
    parser.add_argument("datasets", nargs="?", help="datasets directory, for the description of the graphs")
    parser.add_argument("--hybrid", metavar="DIR", help="results of studies/bfs-hybrid-sweep.sh (hybrid.csv)")
    args = parser.parse_args()
    if not args.results and not args.hybrid:
        parser.error("give a results directory, --hybrid, or both")

    with open(PAGE) as f:
        page = f.read()
    os.makedirs(os.path.dirname(DATA), exist_ok=True)

    if args.results:
        runs = read_runs(args.results)
        datasets = describe(args.datasets, args.results) if args.datasets else None
        data = {
            "frameworks": [{"id": fw, "name": name} for fw, name in FRAMEWORKS
                           if any(k[2] == fw for k in runs)],
            "algorithms": {
                algo: {
                    "graphs": graphs,
                    "runs": {fw: {g: runs.get((algo, g, fw), []) for g in graphs} for fw, _ in FRAMEWORKS},
                }
                for algo, graphs in SELECTION.items()
            },
        }
        if datasets:
            data["datasets"] = datasets
        with open(DATA, "w") as f:
            f.write("// Generated by benchmark/tools/docs_perf.py: per-run times in ms, [source, time] pairs.\n")
            f.write("window.SYGRAPH_PERF = " + json.dumps(data, separators=(",", ":")) + ";\n")
        for algo in SELECTION:
            page = replace_between(page, f"<!-- perf-table:{algo} -->", table(algo, runs))
        if datasets:
            page = replace_between(page, "<!-- perf-datasets -->", datasets_table(datasets))
        print(f"Updated {DATA}")

    if args.hybrid:
        hybrid = read_hybrid(os.path.join(args.hybrid, "hybrid.csv"))
        with open(HYBRID_DATA, "w") as f:
            f.write("// Generated by benchmark/tools/docs_perf.py --hybrid: hybrid BFS sweep, per-run\n"
                    "// [source, time in ms, pull iterations, iterations] by graph and configuration.\n")
            f.write("window.SYGRAPH_HYBRID = " + json.dumps(hybrid, separators=(",", ":")) + ";\n")
        page = replace_between(page, "<!-- perf-table:hybrid -->", hybrid_table(hybrid))
        print(f"Updated {HYBRID_DATA}")

    with open(PAGE, "w") as f:
        f.write(page)
    print(f"Updated {PAGE}")


if __name__ == "__main__":
    main()
