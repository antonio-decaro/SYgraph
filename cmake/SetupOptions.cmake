# Copyright (c) 2025 University of Salerno
# SPDX-License-Identifier: Apache-2.0

option(SYGRAPH_BUILD_TESTS "Build tests" OFF)
option(SYGRAPH_BUILD_EXAMPLES "Build Examples" OFF)
option(SYGRAPH_ENABLE_PROFILING "Enable profiling" OFF)
option(SYGRAPH_ENABLE_COUNTERS "Count the work of every work-item in the advance kernels (slows them down)" OFF)
option(SYGRAPH_ENABLE_PREFETCH "Enable runtime to prefetch shared memory allocation. Turn it OFF for compatibility" OFF)

set(SYGRAPH_BITMAP_SIZE 32 CACHE STRING "Bitmap size in bits (32 or 64). Should match the sub-group size")

if (SYGRAPH_BUILD_TESTS)
  add_subdirectory(tests)
endif()

target_compile_definitions(sygraph INTERFACE "BITMAP_SIZE=${SYGRAPH_BITMAP_SIZE}")

if (SYGRAPH_ENABLE_PROFILING)
  target_compile_definitions(sygraph INTERFACE "ENABLE_PROFILING")
endif()

if (SYGRAPH_ENABLE_COUNTERS)
  target_compile_definitions(sygraph INTERFACE "SYGRAPH_ENABLE_COUNTERS")
endif()

if (SYGRAPH_ENABLE_PREFETCH)
  target_compile_definitions(sygraph INTERFACE "ENABLE_PREFETCH")
endif()

if (SYGRAPH_BUILD_EXAMPLES)
  set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
  add_subdirectory(${CMAKE_SOURCE_DIR}/examples)
endif()
