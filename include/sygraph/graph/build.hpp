/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <sycl/sycl.hpp>

#include <sygraph/formats/csr.hpp>
#include <sygraph/graph/graph.hpp>
#include <sygraph/graph/impls/graph_csr.hpp>
#include <sygraph/graph/properties.hpp>
#include <sygraph/utils/memory.hpp>

namespace sygraph {
namespace graph {
/**
 * @brief Functions that build device graphs.
 */
namespace build {

/**
 * @brief Constructs a device graph from a CSR (Compressed Sparse Row) matrix.
 *
 * The CSR arrays are copied to USM memory in the given space. If `properties.directed` is true, the transposed CSR is
 * built and copied as well, for pull-direction operators. The returned graph keeps a host copy of the CSR, so host-side
 * queries work in every memory space.
 *
 * The graph is move-only, must not outlive `q`, and frees its device memory when destroyed.
 *
 * @code
 * sycl::queue q{sycl::gpu_selector_v};
 * auto G = sygraph::graph::build::fromCSR<sygraph::memory::space::device>(q, csr, properties);
 * @endcode
 *
 * @tparam Space The memory space where the graph will be allocated.
 * @tparam IndexT The type of the indices in the CSR format.
 * @tparam OffsetT The type of the offsets in the CSR format. Must be the same type as `IndexT` (enforced by a
 *         `static_assert` in detail::GraphCSR).
 * @tparam ValueT The type of the values in the CSR format.
 * @param q The SYCL queue to be used for graph operations.
 * @param csr The CSR format representation of the graph.
 * @param properties Optional properties for the graph.
 * @return A graph constructed from the given CSR format.
 */
template<memory::space Space, typename IndexT, typename OffsetT, typename ValueT>
auto fromCSR(sycl::queue& q, const sygraph::formats::CSR<ValueT, IndexT, OffsetT>& csr, graph::Properties properties = graph::Properties()) {
  using GraphT = detail::GraphCSR<Space, IndexT, OffsetT, ValueT>;
  return GraphT{q, csr, properties};
};

/**
 * @brief Constructs a device graph from a CSR matrix, taking ownership of it to avoid a copy of the host arrays.
 *
 * @see fromCSR(sycl::queue&, const sygraph::formats::CSR<ValueT, IndexT, OffsetT>&, graph::Properties)
 */
template<memory::space Space, typename IndexT, typename OffsetT, typename ValueT>
auto fromCSR(sycl::queue& q, sygraph::formats::CSR<ValueT, IndexT, OffsetT>&& csr, graph::Properties properties = graph::Properties()) {
  using GraphT = detail::GraphCSR<Space, IndexT, OffsetT, ValueT>;
  return GraphT{q, std::move(csr), properties};
};

} // namespace build
} // namespace graph
} // namespace sygraph
