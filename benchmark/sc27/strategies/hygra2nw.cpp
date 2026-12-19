// Converts a Hygra binary hypergraph (<prefix>.config, .hidx, .hadj; 32-bit) into NWHypergraph's serialized
// bi_edge_list ("NW" binary): column 0 = hyperedge, column 1 = vertex.
#include <nwgraph/edge_list.hpp>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <vector>
template <class T> std::vector<T> slurp(const std::string& f, size_t n) {
  std::vector<T> v(n); std::ifstream in(f, std::ios::binary); in.read(reinterpret_cast<char*>(v.data()), n * sizeof(T));
  if (!in) { std::cerr << "cannot read " << f << "\n"; std::exit(1); } return v;
}
int main(int argc, char** argv) {
  if (argc != 3) { std::cerr << "usage: hygra2nw <hygra prefix> <out.nw>\n"; return 2; }
  std::string p = argv[1];
  long nv, mv, nh, mh; std::ifstream(p + ".config") >> nv >> mv >> nh >> mh;
  auto hidx = slurp<uint32_t>(p + ".hidx", nh); auto hadj = slurp<uint32_t>(p + ".hadj", mh);
  nw::graph::bi_edge_list<nw::graph::directedness::directed> el(nh, nv);
  el.open_for_push_back();
  for (long e = 0; e < nh; ++e) {
    uint64_t end = e + 1 < nh ? hidx[e + 1] : mh;
    for (uint64_t k = hidx[e]; k < end; ++k) el.push_back(static_cast<uint32_t>(e), hadj[k]);
  }
  el.close_for_push_back();
  el.serialize(std::string(argv[2]));
  std::cout << nh << " hyperedges, " << nv << " vertices, " << el.size() << " pins\n";
}
