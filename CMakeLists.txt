# Copyright (c) 2025 University of Salerno
# SPDX-License-Identifier: Apache-2.0

cmake_minimum_required(VERSION 3.11)

project(SYgraph VERSION 0.1)

# Set C++ standard
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED True)

# Set compiler flags for debug
set(CMAKE_CXX_FLAGS_DEBUG "-O0 -g -DDEBUG " CACHE STRING "Flags used by the compiler during debug builds." FORCE)

add_library(sygraph INTERFACE)

# Hypergraph module: header-only, under include/sygraph/hypergraph. It depends on the graph core, never the other way round.
option(SYGRAPH_ENABLE_HYPERGRAPH "Provide the hypergraph module (target SYgraph::hypergraph), its tests and examples" ON)
if (SYGRAPH_ENABLE_HYPERGRAPH)
  add_library(sygraph_hypergraph INTERFACE)
  target_link_libraries(sygraph_hypergraph INTERFACE sygraph)
  add_library(SYgraph::hypergraph ALIAS sygraph_hypergraph)
endif()

include(${CMAKE_SOURCE_DIR}/cmake/DoxygenSetup.cmake)
include(${CMAKE_SOURCE_DIR}/cmake/SetupOptions.cmake)

# target_include_directories(sygraph INTERFACE include)
target_include_directories(sygraph INTERFACE  
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>  
  $<INSTALL_INTERFACE:include>
)

# Install library headers
if (SYGRAPH_ENABLE_HYPERGRAPH)
  install(DIRECTORY include/ DESTINATION include)
else()
  install(DIRECTORY include/ DESTINATION include PATTERN "hypergraph" EXCLUDE PATTERN "hypergraph.hpp" EXCLUDE)
endif()

# Install the interface library (header-only)
install(TARGETS sygraph EXPORT SYgraphConfig)
if (SYGRAPH_ENABLE_HYPERGRAPH)
  install(TARGETS sygraph_hypergraph EXPORT SYgraphConfig)
endif()

# Export the configuration for find_package support
include(CMakePackageConfigHelpers)
write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/SYgraphConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY AnyNewerVersion
)

install(EXPORT SYgraphConfig
        DESTINATION lib/cmake/SYgraph
        FILE SYgraphConfig.cmake)