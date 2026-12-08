# Loading Graphs {#io}

[TOC]

The readers in `sygraph::io` load a graph into a host-side @ref sygraph::formats::CSR "CSR" or
@ref sygraph::formats::COO "COO", which you then pass to `graph::build::fromCSR`. Every reader is a template on
`<ValueT, IndexT, OffsetT>`. Use the same 32-bit type for `IndexT` and `OffsetT` (see @ref core_concepts).

```cpp
using vertex_t = unsigned int;
using weight_t = float;
```

Readers that take a `graph::Properties*` fill it with what the file says about the graph. Pass it on to
`fromCSR`, so that directed graphs get their inverse CSR.

## Summary

| Function | Input | Output |
|----------|-------|--------|
| `io::csr::fromMM(path or stream, props*)` | Matrix Market (`.mtx`) | CSR |
| `io::coo::fromCOO(stream, undirected, props*)` | Edge list text | COO |
| `io::csr::fromCOO(coo)` | COO object | CSR |
| `io::csr::fromBinary(stream, props*)` | SYgraph binary CSR | CSR |
| `io::csr::toBinary(csr, stream, props)` | CSR | SYgraph binary CSR |
| `io::csr::fromCSR(stream)` | CSR text | CSR |
| `io::csr::fromMatrix(stream)` | Dense adjacency matrix text | CSR |

All readers throw `std::runtime_error` on malformed input, with a message that names the offending line.

## Matrix Market

[Matrix Market](https://math.nist.gov/MatrixMarket/formats.html) is the format of the SuiteSparse collection and of
most published graph datasets.

```cpp
sygraph::graph::Properties props;
auto csr = sygraph::io::csr::fromMM<weight_t, vertex_t, vertex_t>("hollywood-2009.mtx", &props);
auto G = sygraph::graph::build::fromCSR<sygraph::memory::space::device>(q, csr, props);
```

- Only `matrix coordinate` files are supported, with field `real`, `integer` or `pattern` and symmetry `general` or
  `symmetric`. `real` requires a floating-point `ValueT`, and `integer` an integral one.
- The matrix must be square. Indices are 1-based in the file and 0-based in the CSR.
- `symmetric` files are expanded: each off-diagonal entry is stored in both directions, and `props.directed` is set
  to `false`. `general` files set `props.directed = true`.
- `pattern` files have no values. Every weight is 1 and `props.weighted` is set to `false`.
- The entries of each row are sorted by column.

## Edge lists (COO text)

```
% comment lines start with '%'
5 5 4        <- vertex count, vertex count again, number of edge lines
0 1 2.5      <- u v [weight], 0-based; the weight defaults to 1
1 2
2 3 0.5
3 4
```

```cpp
std::ifstream file("graph.txt");
sygraph::graph::Properties props;
auto coo = sygraph::io::coo::fromCOO<weight_t, vertex_t, vertex_t>(file, /*undirected=*/true, &props);
auto csr = sygraph::io::csr::fromCOO(coo);
```

With `undirected = true`, every edge is also stored in the opposite direction. `props.weighted` is set when at least
one line has a weight column.

## Building a graph in code

To generate a graph programmatically, fill a COO and convert it:

```cpp
std::vector<vertex_t> src = {0, 1, 1, 2};
std::vector<vertex_t> dst = {1, 0, 2, 1};
std::vector<weight_t> w   = {1, 1, 1, 1};
sygraph::formats::COO<weight_t, vertex_t, vertex_t> coo{src, dst, w, /*num_nodes=*/4};
auto csr = sygraph::io::csr::fromCOO(coo);   // vertex 3 exists but has no edges
```

The vertex count defaults to the largest index plus one. Pass `num_nodes` to add trailing isolated vertices.
`fromCOO` sorts each row by column and keeps duplicate edges.

Or fill a CSR directly:

```cpp
sygraph::formats::CSR<weight_t, vertex_t, vertex_t> csr{
  /*row_offsets=*/   {0, 1, 3, 4},
  /*column_indices=*/{1, 0, 2, 1},
  /*values=*/        {1, 1, 1, 1}};
```

@note Triangle counting and the device graph's `getIntersectionCount` need the neighbours of each vertex sorted by id.
The Matrix Market and COO readers already sort them. Sort them yourself when you build a CSR by hand.

## Binary CSR

Parsing large text files is slow. Convert a graph once and load the binary file afterwards:

```cpp
// Convert.
sygraph::graph::Properties props;
auto csr = sygraph::io::csr::fromMM<weight_t, vertex_t, vertex_t>("graph.mtx", &props);
std::ofstream out("graph.bin", std::ios::binary);
sygraph::io::csr::toBinary(csr, out, props);

// Load.
std::ifstream in("graph.bin", std::ios::binary);
auto csr2 = sygraph::io::csr::fromBinary<weight_t, vertex_t, vertex_t>(in, &props);
```

The file starts with a magic number, a version byte and a flags byte (bit 0: directed, bit 1: weighted), followed by
the number of row offsets, the number of non-zeros, and the three CSR arrays as raw memory. The arrays are written
with the sizes of the template types, so read a file with the same `<ValueT, IndexT, OffsetT>` it was written with.
Files written by older versions, without the magic number, are still readable and are reported as directed and
weighted.

The examples load binary files with `-b`. The `datasets/manager.py` script can download datasets and convert them to
this format (see @ref examples_page).

## Other text formats

`io::csr::fromCSR(stream)` reads the number of rows *n*, then *n + 1* row offsets, then the column indices and the
values.

`io::csr::fromMatrix(stream)` reads *n* followed by a dense *n × n* matrix; non-zero entries become edges. It is meant
for tiny test graphs.
