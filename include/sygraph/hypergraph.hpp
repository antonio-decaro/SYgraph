/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

/**
 * @file hypergraph.hpp
 * @brief Umbrella header of the hypergraph module.
 *
 * The module depends on the graph core and never the other way round: including sygraph/sygraph.hpp alone pulls in
 * no hypergraph code.
 */

#include <sygraph/sygraph.hpp>

#include <sygraph/hypergraph/algorithms/bfs.hpp>
#include <sygraph/hypergraph/algorithms/cc.hpp>
#include <sygraph/hypergraph/algorithms/pr.hpp>
#include <sygraph/hypergraph/build.hpp>
#include <sygraph/hypergraph/convert.hpp>
#include <sygraph/hypergraph/expand.hpp>
#include <sygraph/hypergraph/hypergraph.hpp>
#include <sygraph/hypergraph/incidence.hpp>
#include <sygraph/hypergraph/io.hpp>
#include <sygraph/hypergraph/properties.hpp>
#include <sygraph/hypergraph/side_view.hpp>
