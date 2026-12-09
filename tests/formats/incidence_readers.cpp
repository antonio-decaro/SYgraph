#include "hypergraph_fixtures.hpp"
#include "test_utils.hpp"

#include <sstream>
#include <string>

using namespace sygraph::tests::hyper;
namespace hio = sygraph::io::incidence;
using sygraph::tests::expectThrows;

template<typename IncidenceT>
void expectSmall(const IncidenceT& inc) {
  assert(inc.n_hyperedges == 4);
  assert(inc.pins.getRowOffsetsSize() == 6);
  assert(inc.pins.getRowOffsets() == small_offsets);
  assert(inc.pins.getColumnIndices() == small_columns);
}

int main() {
  // The three formats describe the same hypergraph.
  {
    std::istringstream iss{std::string(small_hgr)};
    auto inc = hio::fromHgr<float, uint, uint>(iss);
    expectSmall(inc);
    assert(!inc.properties.weighted_pins && !inc.properties.weighted_hyperedges);
  }
  {
    std::istringstream iss{std::string(small_pins)};
    auto inc = hio::fromPinList<float, uint, uint>(iss);
    expectSmall(inc);
    assert(!inc.properties.weighted_pins);
  }
  {
    std::istringstream iss{std::string(small_mtx)};
    auto inc = hio::fromMM<float, uint, uint>(iss);
    expectSmall(inc);
    assert(!inc.properties.weighted_pins);
  }

  // hgr with hyperedge and vertex weights (format 11): hyperedge weights kept, vertex weights skipped.
  {
    std::istringstream iss("2 3 11\n5 1 2\n7 2 3\n1\n1\n1\n");
    auto inc = hio::fromHgr<float, uint, uint>(iss);
    assert(inc.n_hyperedges == 2);
    assert(inc.properties.weighted_hyperedges);
    assert((inc.hyperedge_weights == std::vector<float>{5.f, 7.f}));
    assert((inc.pins.getRowOffsets() == std::vector<uint>{0, 1, 3, 4}));
  }

  // Weighted pin list; duplicated pins are kept once.
  {
    std::istringstream iss("2 2 3\n0 1 2.5\n1 0 1.5\n0 1 9\n");
    auto inc = hio::fromPinList<float, uint, uint>(iss);
    assert(inc.properties.weighted_pins);
    assert((inc.pins.getColumnIndices() == std::vector<uint>{1, 0}));
    assert((inc.pins.getValues() == std::vector<float>{2.5f, 1.5f}));
  }

  // Errors.
  expectThrows([] { std::istringstream iss("2 3\n1 2\n"); (void)hio::fromHgr<float, uint, uint>(iss); }, "hyperedge lines");
  expectThrows([] { std::istringstream iss("1 3\n1 4\n"); (void)hio::fromHgr<float, uint, uint>(iss); }, "out of range");
  expectThrows([] { std::istringstream iss("1 3 2\n1 2\n"); (void)hio::fromHgr<float, uint, uint>(iss); }, "format code");
  expectThrows([] { std::istringstream iss("2 2 2\n0 0\n"); (void)hio::fromPinList<float, uint, uint>(iss); }, "expected 2");
  expectThrows([] { std::istringstream iss("2 2 1\n0 2\n"); (void)hio::fromPinList<float, uint, uint>(iss); }, "out of range");

  return 0;
}
