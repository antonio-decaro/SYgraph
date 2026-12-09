#include "test_utils.hpp"

#include <sstream>
#include <stdexcept>
#include <vector>

using sygraph::tests::expectThrows;

int main() {
  // A 3 x 4 matrix (3 rows, 4 columns):
  //   row 0: 1 3
  //   row 1: 0 1 2
  //   row 2: 3
  sygraph::formats::CSR<float, uint, uint> csr({0, 2, 5, 6}, {1, 3, 0, 1, 2, 3}, {1.f, 2.f, 3.f, 4.f, 5.f, 6.f});

  auto t = csr.invert(4);
  assert(t.getRowOffsetsSize() == 4);
  assert((t.getRowOffsets() == std::vector<uint>{0, 1, 3, 4, 6}));
  assert((t.getColumnIndices() == std::vector<uint>{1, 0, 1, 1, 0, 2}));
  assert((t.getValues() == std::vector<float>{3.f, 1.f, 4.f, 5.f, 2.f, 6.f}));

  // Transposing back with the original row count gives the original matrix.
  auto back = t.invert(3);
  assert(back.getRowOffsets() == csr.getRowOffsets());
  assert(back.getColumnIndices() == csr.getColumnIndices());
  assert(back.getValues() == csr.getValues());

  // A column outside the declared range is rejected.
  bool thrown = false;
  try {
    (void)csr.invert(3);
  } catch (const std::out_of_range&) { thrown = true; }
  assert(thrown);

  // The square overload is unchanged.
  sygraph::formats::CSR<float, uint, uint> sq({0, 1, 2}, {1, 0}, {1.f, 2.f});
  auto sqt = sq.invert();
  assert((sqt.getRowOffsets() == std::vector<uint>{0, 1, 2}));
  assert((sqt.getColumnIndices() == std::vector<uint>{1, 0}));

  // MatrixMarket: rectangular general matrices are read when the caller asks for the column count.
  const std::string rect = "%%MatrixMarket matrix coordinate pattern general\n"
                           "2 3 3\n"
                           "1 3\n"
                           "2 1\n"
                           "1 1\n";
  {
    std::istringstream iss(rect);
    size_t cols = 0;
    auto m = sygraph::io::csr::fromMM<uint, uint, uint>(iss, nullptr, &cols);
    assert(cols == 3);
    assert(m.getRowOffsetsSize() == 2);
    assert((m.getRowOffsets() == std::vector<uint>{0, 2, 3}));
    assert((m.getColumnIndices() == std::vector<uint>{0, 2, 0}));
  }
  {
    // Without the column count the reader still requires a square matrix.
    std::istringstream iss(rect);
    expectThrows([&] { (void)sygraph::io::csr::fromMM<uint, uint, uint>(iss); }, "must be square");
  }
  {
    // A symmetric matrix must be square even when the column count is requested.
    std::istringstream iss("%%MatrixMarket matrix coordinate pattern symmetric\n2 3 1\n1 1\n");
    size_t cols = 0;
    expectThrows([&] { (void)sygraph::io::csr::fromMM<uint, uint, uint>(iss, nullptr, &cols); }, "must be square");
  }

  return 0;
}
