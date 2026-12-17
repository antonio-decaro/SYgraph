link_libraries(sygraph)
include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

add_executable(bitmap_frontier frontier/bitmap_frontier.cpp)
add_executable(mlb_frontier frontier/mlb_frontier.cpp)
add_executable(mlb_semantics frontier/mlb_semantics.cpp)
add_executable(mlb_active_frontier_large frontier/mlb_active_frontier_large.cpp)
add_executable(sparse_frontier frontier/sparse_frontier.cpp)
add_executable(set_operations frontier/set_operations.cpp)
add_executable(bitmap_semantics frontier/bitmap_semantics.cpp)
add_executable(csr formats/csr.cpp)
add_executable(coo2csr_weighted formats/coo2csr.cpp)
add_executable(coo2csr_unweighted formats/coo2csr_unweighted.cpp)
add_executable(format_properties formats/properties.cpp)
add_executable(matrix_market formats/matrix_market.cpp)
add_executable(coo_reader formats/coo_reader.cpp)
add_executable(csr_io formats/csr_io.cpp)
add_executable(graph_build graph/graph.cpp)
add_executable(graph_teardown graph/graph_teardown.cpp)
add_executable(graph_mixed_types graph/mixed_types.cpp)
add_executable(advance operators/advance.cpp)
add_executable(advance_graph operators/advance_graph.cpp)
add_executable(advance_pull operators/advance_pull.cpp)
add_executable(advance_push_semantics operators/advance_push_semantics.cpp)
add_executable(advance_pull_semantics operators/advance_pull_semantics.cpp)
add_executable(filter_compute operators/filter_compute.cpp)
add_executable(filter_compute_semantics operators/filter_compute_semantics.cpp)
add_executable(intersection_operator operators/intersection.cpp)
add_executable(bfs_algorithm algorithms/bfs.cpp)
add_executable(bfs_random algorithms/bfs_random.cpp)
add_executable(sssp_algorithm algorithms/sssp.cpp)
add_executable(sssp_random algorithms/sssp_random.cpp)
add_executable(cc_algorithm algorithms/cc.cpp)
add_executable(tc_algorithm algorithms/tc.cpp)
add_executable(bc_algorithm algorithms/bc.cpp)
add_executable(pr_algorithm algorithms/pr.cpp)
add_executable(work_group_size utils/work_group_size.cpp)
add_executable(counters utils/counters.cpp)
# Counters are off in the library by default: this test turns them on for itself only.
target_compile_definitions(counters PRIVATE SYGRAPH_ENABLE_COUNTERS)
add_executable(graph_concepts graph/concepts.cpp)
add_executable(csr_rectangular formats/rectangular.cpp)
add_executable(csr_storage graph/csr_storage.cpp)
add_executable(incidence_readers formats/incidence_readers.cpp)
add_executable(hypergraph_build graph/hypergraph.cpp)
add_executable(hypergraph_bipartite graph/hypergraph_bipartite.cpp)
add_executable(hypergraph_operators operators/hypergraph_operators.cpp)
add_executable(advance_rectangular_pull operators/advance_rectangular_pull.cpp)
add_executable(hypergraph_algorithms algorithms/hypergraph.cpp)
add_executable(overlap_operator operators/overlap.cpp)

get_directory_property(all_targets BUILDSYSTEM_TARGETS)

set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fsycl -fsycl-unnamed-lambda")
# Tests check results with assert(); keep them active in Release/RelWithDebInfo builds too.
foreach(test_target IN LISTS all_targets)
  target_compile_options(${test_target} PRIVATE -UNDEBUG)
endforeach()
if (DEFINED ARCH AND NOT ARCH STREQUAL "")
  set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -fsycl-targets=${ARCH}")
endif()

enable_testing()

get_filename_component(SYGRAPH_TEST_COMPILER_DIR "${CMAKE_CXX_COMPILER}" DIRECTORY)
get_filename_component(SYGRAPH_TEST_ONEAPI_ROOT "${SYGRAPH_TEST_COMPILER_DIR}/.." ABSOLUTE)
set(SYGRAPH_TEST_ENV "")
if (EXISTS "${SYGRAPH_TEST_ONEAPI_ROOT}/lib")
  # Prepend to the configure-time library path instead of replacing it: the runtime also needs the other libraries on
  # it (with the compiler's folder alone, SYCL binaries crash at startup on some systems).
  set(SYGRAPH_TEST_LD_PATH "${SYGRAPH_TEST_ONEAPI_ROOT}/lib")
  if (DEFINED ENV{LD_LIBRARY_PATH} AND NOT "$ENV{LD_LIBRARY_PATH}" STREQUAL "")
    string(APPEND SYGRAPH_TEST_LD_PATH ":$ENV{LD_LIBRARY_PATH}")
  endif()
  list(APPEND SYGRAPH_TEST_ENV "LD_LIBRARY_PATH=${SYGRAPH_TEST_LD_PATH}")
endif()

add_test(
  NAME test_bitmap_frontier
  COMMAND bitmap_frontier
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)

add_test(
  NAME test_mlb_frontier
  COMMAND mlb_frontier
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)

add_test(
  NAME mlb_semantics
  COMMAND mlb_semantics
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)

add_test(
  NAME mlb_active_frontier_large
  COMMAND mlb_active_frontier_large
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)

add_test(
  NAME sparse_frontier
  COMMAND sparse_frontier
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)

add_test(
  NAME set_operations
  COMMAND set_operations
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)

add_test(
  NAME bitmap_semantics
  COMMAND bitmap_semantics
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)

add_test(
  NAME test_csr_format
  COMMAND csr
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)

add_test(
  NAME coo2csr_weighted
  COMMAND coo2csr_weighted
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)

add_test(
  NAME coo2csr_unweighted
  COMMAND coo2csr_unweighted
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)

add_test(
  NAME format_properties
  COMMAND format_properties
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)

add_test(
  NAME matrix_market
  COMMAND matrix_market
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)

add_test(
  NAME coo_reader
  COMMAND coo_reader
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)

add_test(
  NAME csr_io
  COMMAND csr_io
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)

add_test(
  NAME graph_build
  COMMAND graph_build
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)

add_test(
  NAME graph_teardown
  COMMAND graph_teardown
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)

add_test(
  NAME advance_operator
  COMMAND advance
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)

add_test(
  NAME advance_graph_operator
  COMMAND advance_graph
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)

add_test(
  NAME advance_pull_operator
  COMMAND advance_pull
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)

add_test(
  NAME advance_push_semantics
  COMMAND advance_push_semantics
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)

add_test(
  NAME advance_pull_semantics
  COMMAND advance_pull_semantics
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)

add_test(
  NAME filter_compute_operator
  COMMAND filter_compute
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)

add_test(
  NAME filter_compute_semantics
  COMMAND filter_compute_semantics
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)

add_test(
  NAME intersection_operator
  COMMAND intersection_operator
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)

add_test(
  NAME bfs_algorithm
  COMMAND bfs_algorithm
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)

add_test(
  NAME bfs_random
  COMMAND bfs_random
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)

add_test(
  NAME sssp_algorithm
  COMMAND sssp_algorithm
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)

add_test(
  NAME sssp_random
  COMMAND sssp_random
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)

add_test(
  NAME cc_algorithm
  COMMAND cc_algorithm
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)

add_test(
  NAME tc_algorithm
  COMMAND tc_algorithm
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)

add_test(
  NAME bc_algorithm
  COMMAND bc_algorithm
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)

add_test(
  NAME pr_algorithm
  COMMAND pr_algorithm
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)

add_test(
  NAME graph_mixed_types
  COMMAND graph_mixed_types
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)

add_test(
  NAME work_group_size
  COMMAND work_group_size
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)

add_test(
  NAME graph_concepts
  COMMAND graph_concepts
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)

add_test(
  NAME csr_rectangular
  COMMAND csr_rectangular
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)

add_test(
  NAME csr_storage
  COMMAND csr_storage
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)

add_test(
  NAME incidence_readers
  COMMAND incidence_readers
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)

add_test(
  NAME hypergraph_build
  COMMAND hypergraph_build
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)

add_test(
  NAME hypergraph_bipartite
  COMMAND hypergraph_bipartite
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)

add_test(
  NAME hypergraph_operators
  COMMAND hypergraph_operators
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)

add_test(
  NAME advance_rectangular_pull
  COMMAND advance_rectangular_pull
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)

add_test(
  NAME hypergraph_algorithms
  COMMAND hypergraph_algorithms
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)

add_test(
  NAME counters
  COMMAND counters
  WORKING_DIRECTORY ${CMAKE_CURRENT_BINARY_DIR}
)

set_tests_properties(
  test_bitmap_frontier
  test_mlb_frontier
  mlb_semantics
  mlb_active_frontier_large
  sparse_frontier
  set_operations
  bitmap_semantics
  test_csr_format
  coo2csr_weighted
  coo2csr_unweighted
  format_properties
  matrix_market
  coo_reader
  csr_io
  graph_build
  graph_teardown
  advance_operator
  advance_graph_operator
  advance_pull_operator
  advance_push_semantics
  advance_pull_semantics
  filter_compute_operator
  filter_compute_semantics
  intersection_operator
  bfs_algorithm
  bfs_random
  sssp_algorithm
  sssp_random
  cc_algorithm
  tc_algorithm
  bc_algorithm
  pr_algorithm
  graph_mixed_types
  work_group_size
  counters
  graph_concepts
  csr_rectangular
  csr_storage
  incidence_readers
  hypergraph_build
  hypergraph_bipartite
  hypergraph_operators
  advance_rectangular_pull
  hypergraph_algorithms
  PROPERTIES ENVIRONMENT "${SYGRAPH_TEST_ENV}"
)

add_test(
  NAME overlap_operator
  COMMAND overlap_operator
  WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}
)

set_tests_properties(
  overlap_operator
  PROPERTIES ENVIRONMENT "${SYGRAPH_TEST_ENV}"
)
