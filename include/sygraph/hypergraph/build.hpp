/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <utility>

#include <sycl/sycl.hpp>

#include <sygraph/hypergraph/hypergraph.hpp>
#include <sygraph/hypergraph/incidence.hpp>
#include <sygraph/utils/memory.hpp>

namespace sygraph {
namespace hypergraph {
namespace build {

/**
 * @brief Builds a Hypergraph from its incidence matrix, as produced by the readers in hypergraph/io.hpp.
 *
 * @code
 * auto H = sygraph::hypergraph::build::fromIncidence<memory::space::shared>(q, hypergraph::io::fromHgr<float, uint, uint>(file));
 * @endcode
 */
template<memory::space Space, typename ValueT, typename IndexT, typename OffsetT>
auto fromIncidence(sycl::queue& q, Incidence<ValueT, IndexT, OffsetT> incidence) {
  return Hypergraph<Space, IndexT, OffsetT, ValueT>{q, std::move(incidence)};
}

} // namespace build
} // namespace hypergraph
} // namespace sygraph
