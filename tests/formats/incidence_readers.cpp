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
    sygraph::graph::HypergraphProperties props{.weighted_pins = true, .weighted_hyperedges = true};
    auto inc = hio::fromHgr<float, uint, uint>(iss, &props);
    expectSmall(inc);
    assert(!props.weighted_pins && !props.weighted_hyperedges);
  }
  {
    std::istringstream iss{std::string(small_pins)};
    sygraph::graph::HypergraphProperties props{.weighted_pins = true};
    auto inc = hio::fromCOO<float, uint, uint>(iss, &props);
    expectSmall(inc);
    assert(!props.weighted_pins);
  }
  {
    std::istringstream iss{std::string(small_mtx)};
    sygraph::graph::HypergraphProperties props{.weighted_pins = true};
    auto inc = hio::fromMM<float, uint, uint>(iss, &props);
    expectSmall(inc);
    assert(!props.weighted_pins);
  }

  // hgr with hyperedge and vertex weights (format 11): hyperedge weights kept, vertex weights skipped.
  {
    std::istringstream iss("2 3 11\n5 1 2\n7 2 3\n1\n1\n1\n");
    sygraph::graph::HypergraphProperties props;
    auto inc = hio::fromHgr<float, uint, uint>(iss, &props);
    assert(inc.n_hyperedges == 2);
    assert(props.weighted_hyperedges);
    assert((inc.hyperedge_weights == std::vector<float>{5.f, 7.f}));
    assert((inc.pins.getRowOffsets() == std::vector<uint>{0, 1, 3, 4}));
  }

  // Weighted pin list; duplicated pins are kept once.
  {
    std::istringstream iss("2 2 3\n0 1 2.5\n1 0 1.5\n0 1 9\n");
    sygraph::graph::HypergraphProperties props;
    auto inc = hio::fromCOO<float, uint, uint>(iss, &props);
    assert(props.weighted_pins);
    assert((inc.pins.getColumnIndices() == std::vector<uint>{1, 0}));
    assert((inc.pins.getValues() == std::vector<float>{2.5f, 1.5f}));
  }

  // MatrixMarket goes through the same deduplication: the repeated entry (1, 2) is kept once, with its first value.
  {
    std::istringstream iss("%%MatrixMarket matrix coordinate real general\n2 3 3\n1 2 4.0\n2 1 1.0\n1 2 8.0\n");
    sygraph::graph::HypergraphProperties props;
    auto inc = hio::fromMM<float, uint, uint>(iss, &props);
    assert(props.weighted_pins);
    assert(inc.n_hyperedges == 3);
    assert((inc.pins.getRowOffsets() == std::vector<uint>{0, 1, 2}));
    assert((inc.pins.getColumnIndices() == std::vector<uint>{1, 0}));
    assert((inc.pins.getValues() == std::vector<float>{4.f, 1.f}));
  }

  // Binary round trip keeps the arrays, the hyperedge weights and the properties.
  {
    std::istringstream iss("2 3 1\n5 1 2\n7 2 3\n");
    sygraph::graph::HypergraphProperties props;
    auto inc = hio::fromHgr<float, uint, uint>(iss, &props);
    std::stringstream bin(std::ios::in | std::ios::out | std::ios::binary);
    hio::toBinary(inc, bin, props);
    sygraph::graph::HypergraphProperties back;
    auto read = hio::fromBinary<float, uint, uint>(bin, &back);
    assert(read.n_hyperedges == inc.n_hyperedges);
    assert(read.pins.getRowOffsets() == inc.pins.getRowOffsets());
    assert(read.pins.getColumnIndices() == inc.pins.getColumnIndices());
    assert(read.pins.getValues() == inc.pins.getValues());
    assert(read.hyperedge_weights == inc.hyperedge_weights);
    assert(back.weighted_hyperedges && !back.weighted_pins);
  }

  // Errors.
  expectThrows([] { std::istringstream iss("2 3\n1 2\n"); (void)hio::fromHgr<float, uint, uint>(iss); }, "hyperedge lines");
  expectThrows([] { std::istringstream iss("1 3\n1 4\n"); (void)hio::fromHgr<float, uint, uint>(iss); }, "out of range");
  expectThrows([] { std::istringstream iss("1 3 2\n1 2\n"); (void)hio::fromHgr<float, uint, uint>(iss); }, "format code");
  expectThrows([] { std::istringstream iss("2 2 2\n0 0\n"); (void)hio::fromCOO<float, uint, uint>(iss); }, "expected 2");
  expectThrows([] { std::istringstream iss("2 2 1\n0 2\n"); (void)hio::fromCOO<float, uint, uint>(iss); }, "out of range");
  expectThrows([] { std::istringstream iss("not a binary file"); (void)hio::fromBinary<float, uint, uint>(iss); }, "Not a binary incidence");

  return 0;
}
