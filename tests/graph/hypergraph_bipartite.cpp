#include "hypergraph_fixtures.hpp"
#include "test_utils.hpp"

using namespace sygraph::tests::hyper;
using space = sygraph::memory::space;

int main() {
  auto q = sygraph::tests::makeQueue();
  auto H = sygraph::graph::build::fromIncidence<space::shared>(q, readSmall());

  auto G = sygraph::graph::build::toBipartiteGraph(H);
  assert(G.getVertexCount() == 10);
  assert(G.getEdgeCount() == 20);
  assert(!G.getProperties().directed);
  // Vertex 1 links to hyperedges 0 and 3 (ids 6 and 9); hyperedge 2 (id 8) links to vertices 3, 4, 5.
  assert(G.getDegree(1) == 2 && G.getDestinationVertex(G.getFirstEdge(1)) == 6 && G.getDestinationVertex(G.getFirstEdge(1) + 1) == 9);
  assert(G.getDegree(8) == 3 && G.getDestinationVertex(G.getFirstEdge(8)) == 3);

  // Graph BFS on the bipartite graph: vertex distances are twice the hypergraph levels, hyperedge ones twice minus one.
  sygraph::algorithms::BFS bfs{G};
  bfs.init(0);
  bfs.run();
  auto dist = bfs.getDistances();
  for (uint v = 0; v < 6; ++v) { assert(dist[v] == 2 * small_vertex_levels[v]); }
  for (uint e = 0; e < 4; ++e) { assert(dist[6 + e] == 2 * small_hyperedge_levels[e] + 1); }

  return 0;
}
