#include "test_utils.hpp"

#include <map>
#include <queue>
#include <random>
#include <tuple>
#include <vector>

using space = sygraph::memory::space;
using fv_t = sygraph::frontier::frontier_view;
using ft_t = sygraph::frontier::frontier_type;
namespace overlap = sygraph::operators::overlap;

using Pairs = std::map<std::pair<uint32_t, uint32_t>, uint32_t>;

// the operator takes hypergraphs only: a graph is rejected at compile time
static_assert(sygraph::graph::detail::HypergraphConcept<sygraph::graph::detail::HypergraphCSR<space::shared, uint, uint, float>>);
static_assert(!sygraph::graph::detail::HypergraphConcept<sygraph::graph::detail::GraphCSR<space::shared, uint, uint, float>>);

// A random hypergraph with skewed hyperedge sizes and a few hub vertices, so that all three tiers get work.
std::vector<std::vector<uint32_t>> randomHypergraph(uint32_t n, uint32_t m, uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<std::vector<uint32_t>> edges(m);
  std::uniform_int_distribution<uint32_t> vert(0, n - 1), hub(0, 9);
  for (uint32_t e = 0; e < m; ++e) {
    uint32_t size = e % 50 == 0 ? 60 + rng() % 140 : 1 + rng() % 6;
    std::vector<uint32_t> members;
    for (uint32_t k = 0; k < size; ++k) { members.push_back(rng() % 4 == 0 ? hub(rng) : vert(rng)); }
    std::sort(members.begin(), members.end());
    members.erase(std::unique(members.begin(), members.end()), members.end());
    edges[e] = members;
  }
  return edges;
}

Pairs cpuOverlaps(const std::vector<std::vector<uint32_t>>& edges, uint32_t n, uint32_t s) {
  std::vector<std::vector<uint32_t>> inc(n);
  for (uint32_t e = 0; e < edges.size(); ++e) {
    for (auto v : edges[e]) { inc[v].push_back(e); }
  }
  Pairs out;
  for (uint32_t f = 0; f < edges.size(); ++f) {
    std::map<uint32_t, uint32_t> cnt;
    for (auto v : edges[f]) {
      for (auto e : inc[v]) {
        if (e != f) { cnt[e]++; }
      }
    }
    for (auto [e, c] : cnt) {
      if (c >= s) { out[{f, e}] = c; }
    }
  }
  return out;
}

template<typename HypergraphT>
Pairs gpuAllPairs(sycl::queue& q, HypergraphT& H, uint32_t s, overlap::pairs which, const overlap::Config& cfg) {
  const size_t m = H.getHyperedgeCount();
  const size_t cap = m * m;
  uint32_t* buf = sycl::malloc_shared<uint32_t>(3 * cap, q);
  uint32_t* cnt = sycl::malloc_shared<uint32_t>(1, q);
  *cnt = 0;
  overlap::Workspace ws(q, m, cfg);
  overlap::hyperedges(
      H,
      s,
      [=](uint32_t f, uint32_t e, uint32_t c) {
        uint32_t i = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device>(*cnt).fetch_add(1u);
        buf[3 * i] = f;
        buf[3 * i + 1] = e;
        buf[3 * i + 2] = c;
        return false;
      },
      which,
      ws)
      .waitAndThrow();
  Pairs out;
  for (uint32_t i = 0; i < *cnt; ++i) {
    auto key = std::make_pair(buf[3 * i], buf[3 * i + 1]);
    assert(out.find(key) == out.end()); // every pair reported once
    out[key] = buf[3 * i + 2];
  }
  sycl::free(buf, q);
  sycl::free(cnt, q);
  return out;
}

template<ft_t FT, typename HypergraphT>
void checkFrontier(sycl::queue& q, HypergraphT& H, const Pairs& ref, uint32_t s, const overlap::Config& cfg) {
  const size_t m = H.getHyperedgeCount();
  auto in = sygraph::frontier::makeFrontier<fv_t::vertex, FT>(q, H.hyperedges());
  auto out = sygraph::frontier::makeFrontier<fv_t::vertex, ft_t::mlb>(q, H.hyperedges());
  std::vector<bool> active(m);
  for (uint32_t f = 0; f < m; f += 3) {
    in.insert(f);
    active[f] = true;
  }
  uint32_t* hits = sycl::malloc_shared<uint32_t>(m * m, q);
  std::fill(hits, hits + m * m, 0u);
  overlap::Workspace ws(q, m, cfg);
  overlap::frontier(
      H,
      in,
      out,
      s,
      [=](uint32_t f, uint32_t e, uint32_t c) {
        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device>(hits[f * m + e]).fetch_add(c);
        return e % 2 == 0; // only even neighbours go to the output frontier
      },
      overlap::pairs::all,
      ws)
      .waitAndThrow();
  std::vector<bool> expected_out(m);
  for (uint32_t f = 0; f < m; ++f) {
    for (uint32_t e = 0; e < m; ++e) {
      auto it = ref.find({f, e});
      const uint32_t want = active[f] && it != ref.end() ? it->second : 0;
      assert(hits[f * m + e] == want);
      if (want && e % 2 == 0) { expected_out[e] = true; }
    }
  }
  for (uint32_t e = 0; e < m; ++e) { assert(out.check(e) == expected_out[e]); }
  sycl::free(hits, q);
}

int main() {
  auto q = sygraph::tests::makeQueue();
  const uint32_t n = 300, m = 400;
  auto edges = randomHypergraph(n, m, 7);
  std::vector<std::tuple<uint, uint, float>> pins;
  for (uint32_t e = 0; e < m; ++e) {
    for (auto v : edges[e]) { pins.emplace_back(v, e, 1.0f); }
  }
  auto H = sygraph::graph::build::fromIncidence<space::shared>(q, sygraph::formats::fromPins<float, uint, uint>(n, m, pins));

  // default tiers; everything in the work-group tier; small sub-group tier; everything in the global hash tier;
  // everything in the dense tier; everything in the device tier; dense and device tiers mixed
  const std::vector<overlap::Config> configs{{},
                                             {0, 0, 2048, 1u << 18},
                                             {0, 512, 0, 1u << 18},
                                             {0, 0, 0, 128},
                                             {0, 0, 0, 2, 1ull << 40},
                                             {0, 0, 0, 2, 2},
                                             {0, 0, 0, 2, 600},
                                             {0, 0, 0, 2, 600, 0.25f, 50},
                                             {96, 480, 2048, 1u << 18, 1ull << 24, 0.25f, 50},
                                             {96, 480, 2048, 1u << 18, 1ull << 24, 0.25f, 1024, 25, false},
                                             {0, 0, 0, 1u << 18, 1ull << 24},
                                             {0, 0, 0, 1u << 18, 1ull << 24, 0.25f, 1024, 25, true, false},
                                             {0, 0, 0, 1u << 18, 1ull << 24, 0.25f, 1024, 0}};
  for (uint32_t s : {1u, 2u, 3u}) {
    const Pairs ref = cpuOverlaps(edges, n, s);
    Pairs upper_ref;
    for (auto& [k, c] : ref) {
      if (k.first < k.second) { upper_ref[k] = c; }
    }
    for (const auto& cfg : configs) {
      assert(gpuAllPairs(q, H, s, overlap::pairs::all, cfg) == ref);
      assert(gpuAllPairs(q, H, s, overlap::pairs::upper, cfg) == upper_ref);
      checkFrontier<ft_t::sparse>(q, H, ref, s, cfg);
      checkFrontier<ft_t::mlb>(q, H, ref, s, cfg);
    }

    // s-BFS from hyperedge 0 against a CPU BFS on the s-line graph
    std::vector<uint32_t> level(m, UINT32_MAX);
    level[0] = 0;
    std::queue<uint32_t> fifo;
    fifo.push(0);
    while (!fifo.empty()) {
      uint32_t f = fifo.front();
      fifo.pop();
      for (auto it = ref.lower_bound({f, 0}); it != ref.end() && it->first.first == f; ++it) {
        if (level[it->first.second] == UINT32_MAX) {
          level[it->first.second] = level[f] + 1;
          fifo.push(it->first.second);
        }
      }
    }
    sygraph::algorithms::HypergraphSBFS sbfs{H, s};
    sbfs.init(0);
    sbfs.run();
    assert(sbfs.getLevels() == level);

    // s-connected components against a CPU union-find
    std::vector<uint32_t> parent(m);
    for (uint32_t i = 0; i < m; ++i) { parent[i] = i; }
    std::function<uint32_t(uint32_t)> find = [&](uint32_t x) { return parent[x] == x ? x : parent[x] = find(parent[x]); };
    for (auto& [k, c] : ref) {
      uint32_t a = find(k.first), b = find(k.second);
      if (a != b) { parent[std::max(a, b)] = std::min(a, b); }
    }
    std::vector<uint32_t> labels(m);
    for (uint32_t i = 0; i < m; ++i) { labels[i] = find(i); }
    sygraph::algorithms::HypergraphSCC scc{H, s};
    scc.run();
    assert(scc.getLabels() == labels);

    // s-line graph edge list
    auto lg = sygraph::algorithms::sLineGraph(H, s);
    Pairs got;
    for (auto [f, e, c] : lg) { got[{f, e}] = c; }
    assert(got == upper_ref);
    std::cout << "s=" << s << ": " << upper_ref.size() << " s-line edges, all checks passed" << std::endl;
  }
  return 0;
}
