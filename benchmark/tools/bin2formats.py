#!/usr/bin/env python3
"""Converts a SYgraph binary CSR file to the input formats of the other frameworks.

  tigr  text edge list "src dst weight", one edge per line, 0-based (Tigr's .el/.wel reader)
  gap   GAP Benchmark Suite serialized graph: .sg (unweighted) or .wsg (int32 weights), chosen by the extension
  gr    Galois binary graph, version 1, int32 edge data (ADDS, its integer-weight build)

Every stored edge is kept, in the order of the CSR, so all frameworks see the same edges. The GAP file is written as
directed, with the transpose as its in-edges, so it holds the same graph whether or not the input is symmetric.

Tigr, GAP and the integer build of ADDS take integer weights. Integral weights are written as they are. Denormal float weights (kron_g500-logn21
stores small integers as the bit patterns of denormals) are written as those bit patterns: a denormal is its bit
pattern times 2^-149, so the integer weights are proportional to the float ones and give the same shortest paths.
Other non-integral weights are refused.

Usage: bin2formats.py {tigr|gap|gr} <input.bin> <output>
"""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sygraph_bin import CSRFile  # noqa: E402

CHUNK_EDGES = 1 << 24
SMALLEST_NORMAL = np.float32(2.0 ** -126)


def integer_weights(g):
    """The edge weights as int32 (see the module documentation), or all ones for an unweighted graph."""
    values = np.asarray(g.values)
    if not g.weighted:
        return np.ones(g.num_edges, dtype=np.int32)
    if np.all(values == np.round(values)):
        return values.astype(np.int32)
    if np.all((values >= 0) & (values < SMALLEST_NORMAL)):
        return values.view(np.int32).copy()
    sys.exit("the graph has non-integral weights: this format takes integer weights only")


def write_tigr(g, out, name):
    import pandas as pd

    offsets = np.asarray(g.row_offsets, dtype=np.int64)
    weights = integer_weights(g)
    sources = np.repeat(np.arange(g.num_vertices, dtype=np.uint32), np.diff(offsets))
    with open(out, "w") as f:
        for begin in range(0, g.num_edges, CHUNK_EDGES):
            end = min(begin + CHUNK_EDGES, g.num_edges)
            pd.DataFrame({"src": sources[begin:end], "dst": np.asarray(g.column_indices[begin:end]),
                          "w": weights[begin:end]}).to_csv(f, sep=" ", header=False, index=False)


def write_gap(g, out, name):
    weighted = name.endswith(".wsg")
    n, m = g.num_vertices, g.num_edges
    offsets = np.asarray(g.row_offsets, dtype=np.int64)
    cols = np.asarray(g.column_indices, dtype=np.int32)
    weights = integer_weights(g) if weighted else None

    def neighbours(ids, w):
        if not weighted:
            return ids
        pairs = np.empty((len(ids), 2), dtype=np.int32)  # NodeWeight<int32, int32>: {v, w}
        pairs[:, 0], pairs[:, 1] = ids, w
        return pairs

    # In-edges: the transpose, sources grouped by destination.
    order = np.argsort(cols, kind="stable")
    in_offsets = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(np.bincount(cols, minlength=n), out=in_offsets[1:])
    sources = np.repeat(np.arange(n, dtype=np.int32), np.diff(offsets))[order]

    with open(out, "wb") as f:
        f.write(np.bool_(True).tobytes())  # directed
        f.write(np.int64(m).tobytes())
        f.write(np.int64(n).tobytes())
        f.write(offsets.tobytes())
        f.write(neighbours(cols, weights).tobytes())
        f.write(in_offsets.tobytes())
        f.write(neighbours(sources, weights[order] if weighted else None).tobytes())


def write_gr(g, out, name):
    n, m = g.num_vertices, g.num_edges
    with open(out, "wb") as f:
        f.write(np.array([1, 4, n, m], dtype=np.uint64).tobytes())  # version, edge data size, nodes, edges
        f.write(np.asarray(g.row_offsets[1:], dtype=np.uint64).tobytes())  # end offset of every vertex
        f.write(np.asarray(g.column_indices, dtype=np.uint32).tobytes())
        if m % 2:
            f.write(np.uint32(0).tobytes())  # the edge data is 8-byte aligned
        f.write(integer_weights(g).tobytes())


WRITERS = {"tigr": write_tigr, "gap": write_gap, "gr": write_gr}


def main():
    if len(sys.argv) != 4 or sys.argv[1] not in WRITERS:
        sys.exit(__doc__)
    fmt, src, dst = sys.argv[1:]
    tmp = dst + ".part"
    WRITERS[fmt](CSRFile(src), tmp, dst)
    os.replace(tmp, dst)


if __name__ == "__main__":
    main()
