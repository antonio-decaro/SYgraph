"""cuGraph (RAPIDS pylibcugraph, CUDA) on a hypergraph through a graph: BFS on the star expansion (s = 1) or s-BFS on the
s-line graph (s >= 2). cuGraph has no hypergraph input, so graph_export builds the graph on the host (its time is the
first part of the conversion, printed by graph_export) and writes it to /dev/shm; this script uploads it and builds
the cuGraph graph (second part: "Upload Time"), then times pylibcugraph.bfs (median of -r runs after one untimed).

Usage: cugraph_bfs.py <prefix> --source x [-r runs]
"""
import argparse
import time

import cupy as cp
import numpy as np
import pylibcugraph as plc

ap = argparse.ArgumentParser()
ap.add_argument("prefix")
ap.add_argument("--source", type=int, default=0)
ap.add_argument("-r", type=int, default=5)
a = ap.parse_args()

rows, edges, bits = (int(x) for x in open(a.prefix + ".meta").read().split())
off = np.fromfile(a.prefix + ".off", dtype=np.int64 if bits == 64 else np.int32)
col = np.fromfile(a.prefix + ".col", dtype=np.int32)
if bits == 64:
    col = col.astype(np.int64)
handle = plc.ResourceHandle()
try:
    cp.cuda.Device(0).synchronize()
    t0 = time.perf_counter()
    d_off, d_col = cp.asarray(off), cp.asarray(col)
    G = plc.SGGraph(handle, plc.GraphProperties(is_symmetric=True, is_multigraph=False), d_off, d_col, None,
                    store_transposed=False, renumber=False, do_expensive_check=False, input_array_format="CSR")
    del d_off, d_col
    cp.cuda.Device(0).synchronize()
    upload = (time.perf_counter() - t0) * 1e3
    src = cp.asarray([a.source], dtype=col.dtype)
    times = []
    for r in range(a.r + 1):
        cp.cuda.Device(0).synchronize()
        t1 = time.perf_counter()
        dist, _, _ = plc.bfs(handle, G, src, False, -1, False, True)
        cp.cuda.Device(0).synchronize()
        if r:
            times.append((time.perf_counter() - t1) * 1e3)
except (cp.cuda.memory.OutOfMemoryError, MemoryError) as e:
    print(f"OOM: {e}")
    raise SystemExit(3)
except RuntimeError as e:
    if "out of memory" in str(e).lower() or "bad_alloc" in str(e).lower():
        print(f"OOM: {e}")
        raise SystemExit(3)
    raise
unreached = np.iinfo(dist.dtype).max
reached = int((dist != unreached).sum())
print(f"Reached: {reached}")
print(f"Upload Time: {upload:.3f} ms")
print(f"Compute Time: {sorted(times)[len(times) // 2]:.3f} ms")
