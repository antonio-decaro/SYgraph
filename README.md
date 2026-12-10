<!--
  Copyright (c) 2025 University of Salerno
  SPDX-License-Identifier: Apache-2.0
-->

<p align="center">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/sygraph-logo-dark.png">
  <img alt="SYgraph" src="docs/images/sygraph-logo-light.png" width="500">
</picture>
</p>

<p align="center">
  <a href="https://github.com/antonio-decaro/SYgraph/actions/workflows/ci.yml"><img alt="CI" src="https://github.com/antonio-decaro/SYgraph/actions/workflows/ci.yml/badge.svg?branch=main"></a>
  <a href="https://antonio-decaro.github.io/SYgraph/"><img alt="Documentation" src="https://img.shields.io/badge/docs-GitHub%20Pages-blue"></a>
  <a href="./LICENSE"><img alt="License: Apache 2.0" src="https://img.shields.io/badge/license-Apache%202.0-green"></a>
</p>

SYgraph is a high-performance, header-only graph analytics framework built on [SYCL](https://www.khronos.org/sycl/)
and C++20. It targets heterogeneous systems and runs on Intel, AMD and NVIDIA GPUs, with data structures and
primitives (advance, filter, compute, intersection, multi-level bitmap frontiers) tuned for sparse graphs.

## Documentation

> 📖 **The full documentation is available at https://antonio-decaro.github.io/SYgraph/**
>
> It covers getting started, core concepts, examples, graph loading, frontiers, operators, the built-in
> algorithms, build options and profiling, plus the API reference generated from the source code.

The documentation is built from [`docs/`](./docs) with Doxygen and published automatically on every push to `main`.

## Quick start

Requirements: a C++20 compiler with SYCL 2020 support (e.g. [oneAPI DPC++](https://www.intel.com/content/www/us/en/developer/tools/oneapi/dpc-compiler.html)
or [AdaptiveCpp](https://adaptivecpp.github.io)) and CMake ≥ 3.18.

```bash
git clone --recurse-submodules https://github.com/unisa-hpc/SYgraph.git
cd SYgraph
cmake -S . -B build -DCMAKE_CXX_COMPILER=/path/to/sycl/compiler
cmake --install build
```

Then link the `sygraph` CMake target and include `<sygraph/sygraph.hpp>`. Examples, tests and build options
(`SYGRAPH_BUILD_EXAMPLES`, `SYGRAPH_BUILD_TESTS`, `SYGRAPH_DOCS`, ...) are described in the
[Getting Started](https://antonio-decaro.github.io/SYgraph/getting_started.html) and
[Configuration](https://antonio-decaro.github.io/SYgraph/configuration.html) pages.

## Contributing

We welcome contributions! Fork the repository and open a pull request against the `develop` branch. Please test your
changes on multiple backends where possible.

- [MAINTAINERS.md](./MAINTAINERS.md) lists the code owners and maintainers of the project.
- [CONTRIBUTORS.md](./CONTRIBUTORS.md) lists everyone who has contributed to SYgraph. Feel free to add yourself in
  your pull request.

## License

SYgraph is licensed under the Apache License 2.0. See [LICENSE](./LICENSE) for details.
