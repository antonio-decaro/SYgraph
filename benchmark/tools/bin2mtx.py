#!/usr/bin/env python3
"""Converts a SYgraph binary CSR file to Matrix Market, for the frameworks that only read .mtx (Gunrock).

Every stored edge is written as it is ("general" matrix, no symmetrisation), so all frameworks see the same edges.
Weighted graphs are written as "real" with their weights, the others as "pattern".

Usage: bin2mtx.py <input.bin> <output.mtx>
"""

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sygraph_bin import CSRFile  # noqa: E402

CHUNK_ROWS = 1 << 20


def main():
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    src, dst = sys.argv[1], sys.argv[2]
    g = CSRFile(src)
    tmp = dst + ".part"
    field = "real" if g.weighted else "pattern"
    with open(tmp, "w") as out:
        out.write(f"%%MatrixMarket matrix coordinate {field} general\n")
        out.write(f"% converted from {os.path.basename(src)} (directed={int(g.directed)})\n")
        out.write(f"{g.num_vertices} {g.num_vertices} {g.num_edges}\n")
        offsets = np.asarray(g.row_offsets, dtype=np.int64)
        for first in range(0, g.num_vertices, CHUNK_ROWS):
            last = min(first + CHUNK_ROWS, g.num_vertices)
            begin, end = offsets[first], offsets[last]
            if begin == end:
                continue
            rows = np.repeat(np.arange(first + 1, last + 1, dtype=np.int64), np.diff(offsets[first:last + 1]))
            block = {"row": rows, "col": np.asarray(g.column_indices[begin:end], dtype=np.int64) + 1}
            if g.weighted:
                block["value"] = np.asarray(g.values[begin:end])
            pd.DataFrame(block).to_csv(out, sep=" ", header=False, index=False, float_format="%.9g")
    os.replace(tmp, dst)


if __name__ == "__main__":
    main()
