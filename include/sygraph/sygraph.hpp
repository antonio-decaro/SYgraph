/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

// Include formats
#include <sygraph/formats/coo.hpp>
#include <sygraph/formats/csr.hpp>
#include <sygraph/formats/incidence.hpp>

// Include Frontier
#include <sygraph/frontier/frontier.hpp>
#include <sygraph/frontier/set_operations.hpp>
#include <sygraph/frontier/frontier_settings.hpp>

// Inlcude Graphs
#include <sygraph/graph/build.hpp>
#include <sygraph/graph/graph.hpp>
#include <sygraph/graph/hypergraph.hpp>
#include <sygraph/graph/properties.hpp>

// Include IO
#include <sygraph/io/read_coo.hpp>
#include <sygraph/io/read_csr.hpp>
#include <sygraph/io/read_incidence.hpp>

// Include utils
#include <sygraph/sycl/event.hpp>
#include <sygraph/utils/config.hpp>
#include <sygraph/utils/counters.hpp>
#include <sygraph/utils/memory.hpp>

// Include operators
#include <sygraph/operators/advance/advance.hpp>
#include <sygraph/operators/config.hpp>
#include <sygraph/operators/filter/filter.hpp>
#include <sygraph/operators/for/for.hpp>
#include <sygraph/operators/intersection/intersection.hpp>
#include <sygraph/operators/overlap/overlap.hpp>

// Include algorithms
#include <sygraph/algorithms/bc.hpp>
#include <sygraph/algorithms/bfs.hpp>
#include <sygraph/algorithms/cc.hpp>
#include <sygraph/algorithms/sssp.hpp>
#include <sygraph/algorithms/tc.hpp>
#include <sygraph/algorithms/pr.hpp>
#include <sygraph/algorithms/kcore.hpp>
#include <sygraph/algorithms/s_line.hpp>

// Include sync
#include <sygraph/sync/atomics.hpp>

// Include profiler
#include <sygraph/utils/profiler.hpp>
