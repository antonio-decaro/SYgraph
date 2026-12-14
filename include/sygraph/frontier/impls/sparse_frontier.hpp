/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstdint>
#include <utility>

#include <sycl/sycl.hpp>

#include <sygraph/frontier/work_list.hpp>
#include <sygraph/sycl/event.hpp>
#include <sygraph/utils/config.hpp>
#include <sygraph/utils/device.hpp>
#include <sygraph/utils/memory.hpp>
#include <sygraph/utils/types.hpp>
#ifdef ENABLE_PROFILING
#include <sygraph/utils/profiler.hpp>
#endif

namespace sygraph {
namespace frontier {
namespace detail {

/**
 * @brief Device view of a sparse frontier, returned by FrontierSparse::getDeviceFrontier().
 *
 * A list of the elements plus a flat bitmap that deduplicates them: insert() sets the element's bit and appends the
 * element to the list only if the bit was not set. Trivially copyable: capture it by value in kernels.
 */
template<typename T, typename B = types::bitmap_type_t>
class SparseDevice {
public:
  using bitmap_type = B;

  SparseDevice() = default;
  SparseDevice(bitmap_type* data, WorkListDevice<T> list, T num_elems) : _data(data), _list(list), _num_elems(num_elems) {}

  /**
   * @brief Atomically adds `idx` to the frontier.
   * @return True if `idx` was not in the frontier before this call (it was then listed).
   */
  SYCL_EXTERNAL inline bool insert(T idx) const {
    const bitmap_type mask = static_cast<bitmap_type>(static_cast<bitmap_type>(1) << (idx % range));
    bitmap_type& word = _data[idx / range];
    // The plain read skips the atomic for elements already present; the fetch-or settles races.
    if (word & mask) { return false; }
    sycl::atomic_ref<bitmap_type, sycl::memory_order::relaxed, sycl::memory_scope::device> ref(word);
    if (ref.fetch_or(mask) & mask) { return false; }
    _list.append(idx);
    return true;
  }

  /**
   * @brief Sets the bits of `mask` in bitmap word `word` with one atomic, and returns the bits that were not set before.
   *
   * Does not list anything: the caller appends the elements of the returned bits itself (see
   * operators::advance::detail::InsertStage).
   */
  SYCL_EXTERNAL inline bitmap_type insertWord(uint32_t word, bitmap_type mask) const {
    sycl::atomic_ref<bitmap_type, sycl::memory_order::relaxed, sycl::memory_scope::device> ref(_data[word]);
    return static_cast<bitmap_type>(mask & ~ref.fetch_or(mask));
  }

  /// @brief Returns whether `idx` is in the frontier.
  SYCL_EXTERNAL inline bool check(T idx) const { return _data[idx / range] & (static_cast<bitmap_type>(1) << (idx % range)); }

  /// @brief The list of the elements, each once, in insertion order across work-items (i.e. unordered).
  SYCL_EXTERNAL inline const WorkListDevice<T>& getVertexList() const { return _list; }

  SYCL_EXTERNAL inline bitmap_type* getData() const { return _data; }
  SYCL_EXTERNAL inline T getNumElems() const { return _num_elems; }
  SYCL_EXTERNAL inline uint32_t getBitmapRange() const { return range; }
  SYCL_EXTERNAL inline uint32_t getBitmapSize() const { return static_cast<uint32_t>((_num_elems + range - 1) / range); }

  static constexpr uint32_t range = sizeof(bitmap_type) * sygraph::types::detail::byte_size;

private:
  bitmap_type* _data = nullptr;
  WorkListDevice<T> _list;
  T _num_elems = 0;
};

/**
 * @brief Sparse frontier: a list of its elements plus a flat bitmap for deduplication. Use it through Frontier.
 *
 * Every per-level operation costs time proportional to the number of elements, not to the size of the graph: the push
 * advance launches one work-item per listed element, size() reads the list counter, and clear() resets only the
 * bitmap words of the listed elements. That suits graphs whose levels are small compared with the graph, such as road
 * networks and meshes. On frontiers with millions of elements, listing every insert costs more than it saves: use the
 * MLB frontier there.
 *
 * Elements can be inserted but not removed.
 *
 * @tparam T The type of the elements.
 */
template<typename T>
class FrontierSparse {
public:
  using device_frontier_type = SparseDevice<T>;
  using bitmap_type = typename device_frontier_type::bitmap_type;

  /// @brief Allocates an empty frontier for `num_elems` elements in the device memory of `q`.
  FrontierSparse(sycl::queue& q, size_t num_elems) : _queue(q) {
    const size_t words = (num_elems + device_frontier_type::range - 1) / device_frontier_type::range;
    auto* data = memory::detail::memoryAlloc<bitmap_type, memory::space::device>(words, _queue);
    auto* items = memory::detail::memoryAlloc<T, memory::space::device>(num_elems, _queue);
    auto* count = memory::detail::memoryAlloc<uint32_t, memory::space::device>(1, _queue);
    _queue.fill(data, static_cast<bitmap_type>(0), words);
    _queue.fill(count, static_cast<uint32_t>(0), 1);
    _queue.wait();
    _dev = device_frontier_type(data, WorkListDevice<T>(items, count, static_cast<uint32_t>(num_elems)), static_cast<T>(num_elems));
  }

  FrontierSparse(const FrontierSparse&) = delete;
  FrontierSparse& operator=(const FrontierSparse&) = delete;
  FrontierSparse& operator=(FrontierSparse&&) = delete;

  FrontierSparse(FrontierSparse&& other) noexcept : _queue(other._queue), _dev(other._dev) { other._dev = device_frontier_type(); }

  ~FrontierSparse() {
    auto* data = _dev.getData();
    auto* items = _dev.getVertexList().getItems();
    auto* count = _dev.getVertexList().getCount();
    memory::detail::releaseUSM(data, _queue);
    memory::detail::releaseUSM(items, _queue);
    memory::detail::releaseUSM(count, _queue);
  }

  /// @brief Returns the device view, for use inside kernels.
  const device_frontier_type& getDeviceFrontier() const { return _dev; }

  size_t getNumElems() const { return _dev.getNumElems(); }
  size_t getBitmapRange() const { return device_frontier_type::range; }
  size_t getBitmapSize() const { return _dev.getBitmapSize(); }

  /// @brief Adds `idx` to the frontier. Launches one kernel: for many elements, insert from a kernel through getDeviceFrontier().
  bool insert(size_t idx) {
    auto dev = _dev;
    auto e = _queue.single_task([=]() { dev.insert(static_cast<T>(idx)); });
    e.wait();
#ifdef ENABLE_PROFILING
    sygraph::Profiler::addEvent(e, "insertFrontierElement");
#endif
    return true;
  }

  /// @brief Returns whether `idx` is in the frontier. Blocking.
  bool check(size_t idx) const {
    bool* result = memory::detail::memoryAlloc<bool, memory::space::shared>(1, _queue);
    auto dev = _dev;
    _queue.single_task([=]() { *result = dev.check(static_cast<T>(idx)); }).wait();
    const bool found = *result;
    memory::detail::releaseUSM(result, _queue);
    return found;
  }

  /// @brief Returns the number of elements: one 4-byte copy of the list counter. Blocking.
  size_t size() const {
    uint32_t count = 0;
    _queue.copy(_dev.getVertexList().getCount(), &count, 1).wait();
    return count;
  }

  /// @brief Returns whether the frontier is empty: one 4-byte copy. Blocking.
  bool empty() const { return size() == 0; }

  /// @brief Removes every element. Blocking.
  void clear() { clearAsync().wait(); }

  /**
   * @brief Removes every element without waiting for completion.
   *
   * Resets only the bitmap words of the listed elements (or the whole bitmap, when that is cheaper), then the counter.
   * On an out-of-order queue, wait for the returned event before the next command that uses this frontier.
   */
  sygraph::Event clearAsync() {
    auto dev = _dev;
    const size_t local_size = sygraph::config::getWorkGroupSize(_queue);
    const size_t global_size = local_size * sygraph::detail::device::getNumComputeUnits(_queue);
    const uint32_t words = _dev.getBitmapSize();

    auto e = _queue.parallel_for(sycl::nd_range<1>{global_size, local_size}, [=](sycl::nd_item<1> item) {
      const size_t gid = item.get_global_linear_id();
      const uint32_t listed = dev.getVertexList().size();
      // Every work-item reads the same counter, so they all take the same branch.
      if (listed >= words) {
        for (size_t i = gid; i < words; i += global_size) { dev.getData()[i] = 0; }
      } else {
        // Every element in a listed element's word is itself listed, so the whole word can be reset.
        for (size_t i = gid; i < listed; i += global_size) {
          const uint32_t word = static_cast<uint32_t>(dev.getVertexList()[static_cast<uint32_t>(i)] / device_frontier_type::range);
          sycl::atomic_ref<bitmap_type, sycl::memory_order::relaxed, sycl::memory_scope::device> ref(dev.getData()[word]);
          ref.store(0);
        }
      }
    });
#ifdef ENABLE_PROFILING
    sygraph::Profiler::addEvent(e, "clearSparseFrontier");
#endif
    // Reset the counter only after every work-group has read it.
    auto reset_e = _queue.submit([&](sycl::handler& cgh) {
      cgh.depends_on(e);
      cgh.fill(_dev.getVertexList().getCount(), static_cast<uint32_t>(0), 1);
    });
    return {reset_e};
  }

  /// @brief Adds the elements of `other` to this frontier (union): each new one is listed. Non-blocking.
  sygraph::Event merge(const FrontierSparse& other) {
    auto dev = _dev;
    auto other_dev = other._dev;
    const size_t local_size = sygraph::config::getWorkGroupSize(_queue);
    const size_t global_size = local_size * sygraph::detail::device::getNumComputeUnits(_queue);
    auto e = _queue.parallel_for(sycl::nd_range<1>{global_size, local_size}, [=](sycl::nd_item<1> item) {
      const uint32_t listed = other_dev.getVertexList().size();
      for (size_t i = item.get_global_linear_id(); i < listed; i += global_size) { dev.insert(other_dev.getVertexList()[static_cast<uint32_t>(i)]); }
    });
#ifdef ENABLE_PROFILING
    sygraph::Profiler::addEvent(e, "mergeFrontier");
#endif
    return {e};
  }

  /// @brief The queue the frontier was created with.
  sycl::queue& getQueue() const { return _queue; }

  /// @brief Exchanges the contents of two frontiers in constant time.
  static void swap(FrontierSparse& a, FrontierSparse& b) { std::swap(a._dev, b._dev); }

private:
  sycl::queue& _queue;
  device_frontier_type _dev;
};

} // namespace detail
} // namespace frontier
} // namespace sygraph
