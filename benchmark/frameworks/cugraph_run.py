#!/usr/bin/env python3
"""Times one cuGraph algorithm on one graph and prints one CSV row per run: source,run,time_ms.

The graph is read from the SYgraph binary file and built once, directly from its CSR arrays, through pylibcugraph
(no renumbering, no dataframes). Only the algorithm call is timed, after a device synchronisation on both sides,
like the GPU timers of the other frameworks. One untimed warm-up run comes first.

Usage: cugraph_run.py <algo> <graph.bin> --sources s1 s2 ... | --runs N  [--damping D --epsilon E --max-iter I]
"""

import argparse
import os
import sys
import time

import cupy as cp
import numpy as np
import pylibcugraph as plc

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tools"))
from sygraph_bin import CSRFile  # noqa: E402

ALGOS = ("bfs", "sssp", "bc", "cc", "pr", "kcore", "tc")
# Algorithms that cuGraph runs only on symmetric graphs.
SYMMETRIC_ALGOS = ("cc", "kcore", "tc")


def build_graph(handle, g, store_transposed, symmetric):
    offsets = cp.asarray(np.asarray(g.row_offsets, dtype=np.int32))
    indices = cp.asarray(np.asarray(g.column_indices, dtype=np.int32))
    if g.weighted:
        weights = cp.asarray(np.asarray(g.values, dtype=np.float32))
    else:
        weights = cp.ones(g.num_edges, dtype=cp.float32)
    props = plc.GraphProperties(is_symmetric=symmetric, is_multigraph=False)
    graph = plc.SGGraph(
        resource_handle=handle,
        graph_properties=props,
        src_or_offset_array=offsets,
        dst_or_index_array=indices,
        weight_array=weights,
        store_transposed=store_transposed,
        renumber=False,
        do_expensive_check=False,
        input_array_format="CSR",
    )
    return graph, offsets, indices, weights


def make_call(algo, handle, graph, arrays, args):
    offsets, indices, weights = arrays
    if algo == "bfs":
        return lambda s: plc.bfs(handle, graph, cp.asarray([s], dtype=cp.int32), False, -1, True, False)
    if algo == "sssp":
        return lambda s: plc.sssp(handle, graph, s, np.inf, True, False)
    if algo == "bc":
        return lambda s: plc.betweenness_centrality(
            handle, graph, cp.asarray([s], dtype=cp.int32), None, False, False, False)
    if algo == "cc":
        return lambda _: plc.weakly_connected_components(handle, graph, None, None, None, None, False)
    if algo == "pr":
        return lambda _: plc.pagerank(
            handle, graph, None, None, None, None, args.damping, args.epsilon, args.max_iter, False)
    if algo == "kcore":
        return lambda _: plc.core_number(handle, graph, "bidirectional", False)
    if algo == "tc":
        return lambda _: plc.triangle_count(handle, graph, None, False)
    raise ValueError(algo)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("algo", choices=ALGOS)
    parser.add_argument("graph")
    parser.add_argument("--sources", type=int, nargs="+")
    parser.add_argument("--runs", type=int, default=1)
    parser.add_argument("--damping", type=float, default=0.85)
    parser.add_argument("--epsilon", type=float, default=1e-6)
    parser.add_argument("--max-iter", type=int, default=100)
    args = parser.parse_args()

    g = CSRFile(args.graph)
    # The directed flag of the file is not reliable (symmetric graphs stored as directed): check the edges.
    symmetric = g.is_symmetric() if args.algo in SYMMETRIC_ALGOS else not g.directed
    if args.algo in SYMMETRIC_ALGOS and not symmetric:
        sys.exit(f"{args.algo} needs a symmetric graph in cuGraph: {args.graph} is not symmetric")
    handle = plc.ResourceHandle()
    graph, *arrays = build_graph(handle, g, store_transposed=(args.algo == "pr"), symmetric=symmetric)
    call = make_call(args.algo, handle, graph, arrays, args)

    if args.sources:
        plan = [(s, 0) for s in args.sources]
    else:
        plan = [(-1, r) for r in range(args.runs)]

    call(plan[0][0] if plan[0][0] >= 0 else 0)  # warm-up
    cp.cuda.runtime.deviceSynchronize()

    for source, run in plan:
        cp.cuda.runtime.deviceSynchronize()
        start = time.perf_counter()
        call(source)
        cp.cuda.runtime.deviceSynchronize()
        elapsed = (time.perf_counter() - start) * 1e3
        print(f"{source},{run},{elapsed:.3f}", flush=True)


if __name__ == "__main__":
    main()
