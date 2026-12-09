# Copyright (c) 2025 University of Salerno
# SPDX-License-Identifier: Apache-2.0

# Each test is one executable checked with assert(), as in the parent directory.
function(sygraph_hypergraph_test name source)
  add_executable(${name} ${source})
  target_link_libraries(${name} PRIVATE sygraph_hypergraph)
  target_compile_options(${name} PRIVATE -UNDEBUG)
  add_test(NAME ${name} COMMAND ${name} WORKING_DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR})
  set_tests_properties(${name} PROPERTIES ENVIRONMENT "${SYGRAPH_TEST_ENV}")
endfunction()

sygraph_hypergraph_test(hypergraph_readers readers.cpp)
sygraph_hypergraph_test(hypergraph_build hypergraph.cpp)
sygraph_hypergraph_test(hypergraph_operators operators.cpp)
sygraph_hypergraph_test(hypergraph_bipartite bipartite.cpp)
sygraph_hypergraph_test(hypergraph_algorithms algorithms.cpp)
sygraph_hypergraph_test(hypergraph_pull pull.cpp)
