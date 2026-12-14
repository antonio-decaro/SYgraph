/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <concepts>

#include <sygraph/frontier/frontier_settings.hpp>
#include <sygraph/frontier/impls/bitmap_frontier.hpp>
#include <sygraph/frontier/impls/mlb_frontier.hpp>
#include <sygraph/frontier/impls/sparse_frontier.hpp>

namespace sygraph {
namespace frontier {

/**
 * @brief What every frontier's device view provides, whatever its implementation: `insert(v)` (returns whether `v`
 *        was added, or true where the implementation does not tell) and `check(v)`.
 *
 * Operators that only add or test elements rely on this alone, so their input and output frontiers may be of different
 * types.
 */
template<typename DeviceFrontierT>
concept ElementFrontierDevice = requires(const DeviceFrontierT& f) {
  { f.insert(0) } -> std::convertible_to<bool>;
  { f.check(0) } -> std::convertible_to<bool>;
};

namespace detail {
template<typename T, frontier_type Type>
class frontier_impl_t;

template<typename T>
class frontier_impl_t<T, frontier_type::none> {
public:
  frontier_impl_t() {};
  const bool getDeviceFrontier() const { return false; }
};

template<typename T>
class frontier_impl_t<T, frontier_type::bitmap> : public FrontierBitmap<T> {
  using FrontierBitmap<T>::FrontierBitmap;
};

template<typename T>
class frontier_impl_t<T, frontier_type::mlb> : public FrontierMLB<T> {
  using FrontierMLB<T>::FrontierMLB;
};

template<typename T>
class frontier_impl_t<T, frontier_type::sparse> : public FrontierSparse<T> {
  using FrontierSparse<T>::FrontierSparse;
};
} // namespace detail

/**
 * @class Frontier
 * @brief A device-resident set of active elements (usually vertices), the input and output of the operators.
 *
 * Create one with makeFrontier(), or with `Frontier<T, Type>(queue, num_elements)`. Frontiers are move-only and free
 * their device memory when destroyed.
 *
 * Host-side methods (each launches a kernel and blocks):
 * - `insert(v)`, `remove(v)`, `check(v)`: add, remove or test one element;
 * - `empty()`, `size()`: whether the frontier is empty, and its number of active elements;
 * - `clear()`: removes every element;
 * - `merge(other)`, `intersect(other)`, `subtract(other)`: in-place union, intersection and difference with a frontier
 *   of the same type, without waiting (they return an event); for any two types, see set_operations.hpp;
 * - `saveState()`, `loadState(state)` (`mlb` only): snapshot of the bitmap to host memory, and restore;
 * - `getDeviceFrontier()`: the device view, whose `insert`, `remove`, `check` and `set` can be called from kernels.
 *
 * @code
 * auto in = sygraph::frontier::makeFrontier<frontier_view::vertex, frontier_type::mlb>(q, G);
 * in.insert(source);
 * while (!in.empty()) {
 *   // operators read `in` and write `out`
 *   sygraph::frontier::swap(in, out);
 *   out.clear();
 * }
 * @endcode
 *
 * @tparam T The type of the elements (`vertex_t` for vertex frontiers).
 * @tparam Type The frontier implementation: `mlb` (multi-level bitmap, recommended), `sparse` (element list, for
 *              high-diameter graphs, see FrontierSparse) or `bitmap` (deprecated).
 */
template<typename T, frontier_type Type = frontier_type::mlb>
class Frontier : public detail::frontier_impl_t<T, Type> {
public:
  using detail::frontier_impl_t<T, Type>::frontier_impl_t;
  using type_t = T;
};

/**
 * @brief Creates a Frontier object based on the specified view type.
 *
 * This function initializes a Frontier object using the provided SYCL queue and graph.
 * The size of the Frontier is determined by the view type:
 * - If the view type is `frontier_view::vertex`, the Frontier size is set to the number of vertices in the graph.
 * - If the view type is `frontier_view::edge`, the Frontier size is set to the number of edges in the graph.
 *
 * @tparam View The view type, which can be either `frontier_view::vertex` or `frontier_view::edge`.
 * @tparam Type The frontier implementation (`frontier_type::mlb` or `frontier_type::bitmap`).
 * @tparam GraphType The type of the graph.
 * @param q The SYCL queue used for the Frontier.
 * @param graph The graph from which the Frontier is created.
 * @return A Frontier object of the appropriate type and size.
 * @throws std::runtime_error If the view type is invalid.
 */
template<frontier_view View, frontier_type Type, typename GraphType>
auto makeFrontier(sycl::queue& q, const GraphType& graph) {
  size_t frontier_size = 0;
  if constexpr (View == frontier_view::vertex) {
    frontier_size = graph.getVertexCount();
    return Frontier<typename GraphType::vertex_t, Type>(q, frontier_size);
  } else if constexpr (View == frontier_view::edge) {
    frontier_size = graph.getEdgeCount();
    return Frontier<typename GraphType::edge_t, Type>(q, frontier_size);
  } else {
    throw std::runtime_error("Invalid frontier view");
  }
}

/**
 * @brief Swaps the contents of two Frontier objects.
 *
 * Exchanges the device buffers of the two frontiers in constant time, without copying. Typically used at the end of an
 * iteration, to make the output frontier the input of the next one.
 *
 * @tparam T The type of elements in the Frontier.
 * @tparam FT The frontier type, which determines the specific swap method to use.
 * @param a The first Frontier object to swap.
 * @param b The second Frontier object to swap.
 */
template<typename T, frontier_type FT>
void swap(Frontier<T, FT>& a, Frontier<T, FT>& b) {
  if constexpr (FT == frontier_type::bitmap) {
    detail::FrontierBitmap<T>::swap(a, b);
  } else if constexpr (FT == frontier_type::mlb) {
    detail::FrontierMLB<T>::swap(a, b);
  } else if constexpr (FT == frontier_type::sparse) {
    detail::FrontierSparse<T>::swap(a, b);
  }
}

} // namespace frontier
} // namespace sygraph