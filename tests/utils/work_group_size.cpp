#include "test_utils.hpp"

#include <stdexcept>
#include <vector>

template<typename F>
bool throwsInvalidArgument(F&& f) {
  try {
    f();
  } catch (const std::invalid_argument&) { return true; }
  return false;
}

int main() {
  auto q = sygraph::tests::makeQueue();
  const auto device = q.get_device();
  const size_t max_size = device.get_info<sycl::info::device::max_work_group_size>();
  const size_t subgroup_size = sygraph::detail::device::getSubgroupSize(q);

  // makeQueue applies SYGRAPH_TEST_WG_SIZE, if set; otherwise this is the library default.
  const size_t base_size = sygraph::config::getWorkGroupSize(q);
  if (std::getenv("SYGRAPH_TEST_WG_SIZE") == nullptr) { assert(base_size == sygraph::config::default_work_group_size); }

  // Invalid values are rejected: zero when set, device limits when first used.
  assert(throwsInvalidArgument([] { sygraph::config::setWorkGroupSize(0); }));
  sygraph::config::setWorkGroupSize(max_size + subgroup_size);
  assert(throwsInvalidArgument([&] { sygraph::config::getWorkGroupSize(q); }));
  if (subgroup_size > 1) {
    sygraph::config::setWorkGroupSize(subgroup_size + 1);
    assert(throwsInvalidArgument([&] { sygraph::config::getWorkGroupSize(q); }));
  }

  // Algorithms give the same result with a different work-group size, chosen at runtime.
  constexpr size_t n = 5000;
  const auto csr = sygraph::tests::gen::randomGraph(n, 3 * n, /*seed=*/53, /*directed=*/true);
  auto graph = sygraph::tests::buildGraph(q, csr, {.directed = true});
  const auto expected = sygraph::tests::ref::bfs(csr, 0);
  for (size_t size : {base_size, base_size / 2}) {
    if (size == 0 || size % subgroup_size != 0) { continue; }
    sygraph::config::setWorkGroupSize(size);
    assert(sygraph::config::getWorkGroupSize(q) == size);
    for (auto direction : {sygraph::algorithms::bfs_direction::push, sygraph::algorithms::bfs_direction::pull}) {
      sygraph::algorithms::BFS bfs(graph);
      bfs.init(0);
      bfs.run(direction);
      assert(bfs.getDistances() == expected);
    }
  }
}
