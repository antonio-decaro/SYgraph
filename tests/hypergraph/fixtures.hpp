#pragma once

#include <sstream>
#include <string_view>
#include <vector>

#include <sygraph/hypergraph.hpp>

namespace sygraph::tests::hyper {

// Six vertices, four hyperedges:
//   e0 = {0, 1, 2}, e1 = {2, 3}, e2 = {3, 4, 5}, e3 = {1, 5}
inline constexpr std::string_view small_hgr = "% four hyperedges, six vertices\n"
                                              "4 6\n"
                                              "1 2 3\n"
                                              "3 4\n"
                                              "4 5 6\n"
                                              "2 6\n";

inline constexpr std::string_view small_pins = "6 4 10\n"
                                               "0 0\n1 0\n2 0\n"
                                               "2 1\n3 1\n"
                                               "3 2\n4 2\n5 2\n"
                                               "1 3\n5 3\n";

inline constexpr std::string_view small_mtx = "%%MatrixMarket matrix coordinate pattern general\n"
                                              "6 4 10\n"
                                              "1 1\n2 1\n3 1\n3 2\n4 2\n4 3\n5 3\n6 3\n2 4\n6 4\n";

inline const std::vector<uint> small_offsets{0, 1, 3, 5, 7, 8, 10};
inline const std::vector<uint> small_columns{0, 0, 3, 0, 1, 1, 2, 2, 2, 3};
inline const std::vector<uint> small_t_offsets{0, 3, 5, 8, 10};
inline const std::vector<uint> small_t_columns{0, 1, 2, 2, 3, 3, 4, 5, 1, 5};

// Hypergraph BFS from vertex 0: levels of vertices and of hyperedges.
inline const std::vector<uint> small_vertex_levels{0, 1, 1, 2, 3, 2};
inline const std::vector<uint> small_hyperedge_levels{0, 1, 2, 1};

template<typename ValueT = float>
inline auto readSmall() {
  std::istringstream iss{std::string(small_hgr)};
  return sygraph::hypergraph::io::fromHgr<ValueT, uint, uint>(iss);
}

} // namespace sygraph::tests::hyper
