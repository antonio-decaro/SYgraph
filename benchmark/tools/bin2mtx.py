#!/usr/bin/env python3
"""Converts a SYgraph binary CSR file to Matrix Market, for the frameworks that only read .mtx (Gunrock).

Every stored edge is written as it is ("general" matrix, no symmetrisation), so all frameworks see the same edges.
Weighted graphs are written as "real" with their weights, the others as "pattern".

With --symmetric the graph must be symmetric (checked) and only its lower triangle is written, as a "symmetric"
matrix: the reader restores the same edges. Gunrock's triangle counting accepts only symmetric matrices.

Usage: bin2mtx.py [--symmetric] <input.bin> <output.mtx>
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sygraph_bin import CSRFile  # noqa: E402

CHUNK_ROWS = 1 << 20


def blocks(g, lower_only):
    """Yields the edges as (rows, cols, values) arrays, 1-based, CHUNK_ROWS rows at a time."""
    offsets = np.asarray(g.row_offsets, dtype=np.int64)
    for first in range(0, g.num_vertices, CHUNK_ROWS):
        last = min(first + CHUNK_ROWS, g.num_vertices)
        begin, end = offsets[first], offsets[last]
        if begin == end:
            continue
        rows = np.repeat(np.arange(first + 1, last + 1, dtype=np.int64), np.diff(offsets[first:last + 1]))
        cols = np.asarray(g.column_indices[begin:end], dtype=np.int64) + 1
        values = np.asarray(g.values[begin:end])
        if lower_only:
            keep = rows >= cols
            rows, cols, values = rows[keep], cols[keep], values[keep]
        yield rows, cols, values


def main():
    args = sys.argv[1:]
    symmetric = "--symmetric" in args
    args = [a for a in args if a != "--symmetric"]
    if len(args) != 2:
        sys.exit(__doc__)
    src, dst = args
    g = CSRFile(src)
    if symmetric and not g.is_symmetric():
        sys.exit(f"{src} is not symmetric: cannot write it as a symmetric matrix")
    num_entries = sum(len(r) for r, _, _ in blocks(g, symmetric)) if symmetric else g.num_edges
    tmp = dst + ".part"
    field = "real" if g.weighted else "pattern"
    with open(tmp, "w") as out:
        out.write(f"%%MatrixMarket matrix coordinate {field} {'symmetric' if symmetric else 'general'}\n")
        out.write(f"% converted from {os.path.basename(src)} (directed={int(g.directed)})\n")
        out.write(f"{g.num_vertices} {g.num_vertices} {num_entries}\n")
        for rows, cols, values in blocks(g, symmetric):
            block = {"row": rows, "col": cols}
            if g.weighted:
                block["value"] = values
            pd.DataFrame(block).to_csv(out, sep=" ", header=False, index=False, float_format="%.9g")
    os.replace(tmp, dst)


if __name__ == "__main__":
    main()
