"""Reader for the SYgraph binary CSR format (see include/sygraph/io/read_csr.hpp, toBinary/fromBinary).

Layout: optional 24-byte header (magic, version, flags), then num_rows and nnz as uint64, then the row offsets
(num_rows entries), the column indices and the values (nnz entries each). The arrays use 32-bit types, as written
by the SYgraph examples (offsets and indices uint32, values float32). Files without the header are directed and
weighted. The arrays are memory-mapped, so large graphs are not copied until they are used.

The directed flag only records how the file was written: is_symmetric() checks the edges themselves.
"""

import numpy as np

MAGIC = 0x5359475243535201
DIRECTED_MASK = 0x1
WEIGHTED_MASK = 0x2


class CSRFile:
    def __init__(self, path):
        raw = np.memmap(path, dtype=np.uint8, mode="r")
        first = int(raw[:8].view(np.uint64)[0])
        if first == MAGIC:
            flags = int(raw[9])
            self.directed = bool(flags & DIRECTED_MASK)
            self.weighted = bool(flags & WEIGHTED_MASK)
            pos = 16
        else:
            self.directed = True
            self.weighted = True
            pos = 0
        num_rows, nnz = (int(x) for x in raw[pos:pos + 16].view(np.uint64))
        pos += 16
        self.num_vertices = num_rows - 1
        self.num_edges = nnz
        self.row_offsets = raw[pos:pos + 4 * num_rows].view(np.uint32)
        pos += 4 * num_rows
        self.column_indices = raw[pos:pos + 4 * nnz].view(np.uint32)
        pos += 4 * nnz
        self.values = raw[pos:pos + 4 * nnz].view(np.float32)
        pos += 4 * nnz
        if pos != raw.size:
            raise ValueError(f"{path}: expected {pos} bytes, found {raw.size}")
        if int(self.row_offsets[-1]) != nnz:
            raise ValueError(f"{path}: last row offset {int(self.row_offsets[-1])} != nnz {nnz}")

    def is_symmetric(self):
        """True if every stored edge (u, v) has its reverse (v, u), with the same multiplicity."""
        n = self.num_vertices
        rows = np.repeat(np.arange(n, dtype=np.int64), np.diff(np.asarray(self.row_offsets, dtype=np.int64)))
        cols = np.asarray(self.column_indices, dtype=np.int64)
        forward = rows * n + cols
        forward.sort()
        backward = cols * n + rows
        backward.sort()
        return bool(np.array_equal(forward, backward))
