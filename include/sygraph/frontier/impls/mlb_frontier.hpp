/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <stdexcept>
#include <vector>

#include <sygraph/frontier/work_list.hpp>
#include <sygraph/operators/config.hpp>
#include <sygraph/sycl/event.hpp>
#include <sygraph/utils/config.hpp>
#include <sygraph/utils/device.hpp>
#include <sygraph/utils/memory.hpp>
#include <sygraph/utils/types.hpp>
#include <sygraph/utils/vector.hpp>
#ifdef ENABLE_PROFILING
#include <sygraph/utils/profiler.hpp>
#endif

namespace sygraph {
namespace frontier {

namespace detail {

class mlb_compute_active_frontier_kernel;
class is_mlb_frontier_empty_kernel;
class compute_size_mlb_frontier_kernel;
class merge_mlb_frontier_kernel;
class intersect_mlb_frontier_kernel;


template<size_t Levels, typename B = types::bitmap_type_t>
class BitmapState {
public:
  std::array<size_t, Levels> size;
  std::array<std::vector<B>, Levels> data;
};


template<typename DeviceFrontier>
concept DeviceFrontierConcept = requires(DeviceFrontier f) {
  { f.getBitmapSize() } -> std::convertible_to<size_t>;
  { f.getNumElems() } -> std::convertible_to<size_t>;
  { f.getBitmapRange() } -> std::convertible_to<size_t>;
  { f.getData() } -> std::convertible_to<typename DeviceFrontier::bitmap_type*>;
  { f.set(0, true) } -> std::convertible_to<void>;
  { f.insert(0) } -> std::convertible_to<bool>;
  { f.remove(0) } -> std::convertible_to<bool>;
  { f.reset() } -> std::convertible_to<void>;
  { f.reset(0) } -> std::convertible_to<void>;
  { f.check(0) } -> std::convertible_to<bool>;
  { f.empty() } -> std::convertible_to<bool>;
  { f.getBitmapIndex(0) } -> std::convertible_to<size_t>;
  { f.getOffsets() } -> std::convertible_to<int*>;
  { f.getOffsetsSize() } -> std::convertible_to<uint32_t*>;
};

template<typename T, size_t Levels, DeviceFrontierConcept DeviceFrontier>
class FrontierMLB;

/**
 * @brief Device view of a multi-level bitmap frontier, returned by FrontierMLB::getDeviceFrontier().
 *
 * Level 0 has one bit per element. Each bit of level `i + 1` covers one word of level `i`, and is set by insert() when
 * that word gains an element. remove() only clears the level-0 bit, so upper levels may mark words that have become
 * empty. Trivially copyable: capture it by value in kernels. All updates are atomic.
 */
template<typename T, size_t Levels, typename B = types::bitmap_type_t>
class MLBDevice {
public:
  using bitmap_type = B;

  MLBDevice(size_t num_elems) : _num_elems(static_cast<T>(num_elems)) {
    _range = sizeof(bitmap_type) * sygraph::types::detail::byte_size;
    _size[0] = (num_elems / _range) + static_cast<size_t>(num_elems % _range != 0);

    for (uint16_t i = 1; i < Levels; i++) { _size[i] = (_size[i - 1] / _range) + (_size[i - 1] % _range != 0); }
  }

  SYCL_EXTERNAL inline uint32_t getBitmapSize() const { return _size[0]; }

  SYCL_EXTERNAL inline T getNumElems() const { return _num_elems; }

  SYCL_EXTERNAL inline const uint32_t getBitmapRange() const { return _range; }

  SYCL_EXTERNAL inline bitmap_type* getData() const { return _data[0]; }

  /// @brief Inserts `idx` if `val` is true, removes it otherwise.
  SYCL_EXTERNAL inline void set(T idx, bool val) const {
    if (val) {
      insert(idx);
    } else {
      remove(idx);
    }
  }

  /**
   * @brief Atomically adds `idx` to the frontier, marking it on every level.
   *
   * Fire-and-forget: the atomic ORs do not wait for the previous word value, which keeps dense frontiers (millions of
   * inserts per level) fast. While the frontier tracks insertions (FrontierMLB::setTracking()) it behaves as
   * tryInsert(), since listing an element requires knowing whether it is new.
   *
   * @return True, or, while tracking, whether `idx` is new.
   */
  SYCL_EXTERNAL inline bool insert(T idx) const {
    if (_tracking) { return tryInsert(idx); }
    setUpperLevels<0>(idx);
    return true;
  }

  /**
   * @brief Atomically adds `idx` to the frontier and reports whether it is new.
   *
   * Waits for the previous word value (an atomic fetch-or), so it costs more than insert() on dense frontiers. A new
   * element is appended to the vertex list while the frontier tracks insertions.
   *
   * @return True if `idx` was not in the frontier before this call.
   */
  SYCL_EXTERNAL inline bool tryInsert(T idx) const {
    const bitmap_type mask = static_cast<bitmap_type>(static_cast<bitmap_type>(1) << (idx % _range));
    bitmap_type& word = _data[0][getBitmapIndex(idx)];
    // The plain read skips the atomic for elements already present; the fetch-or below settles races.
    if (word & mask) { return false; }
    sycl::atomic_ref<bitmap_type, sycl::memory_order::relaxed, sycl::memory_scope::device> ref(word);
    if (ref.fetch_or(mask) & mask) { return false; }
    setUpperLevels<1>(idx);
    if (_tracking) { _vertex_list.append(idx); }
    return true;
  }

  /// @brief Atomically removes `idx` from the frontier (level 0 only). Always returns true.
  SYCL_EXTERNAL inline bool remove(T idx) const {
    sycl::atomic_ref<bitmap_type, sycl::memory_order::relaxed, sycl::memory_scope::device> ref(_data[0][getBitmapIndex(idx)]);
    ref &= ~(static_cast<bitmap_type>(static_cast<bitmap_type>(1) << (idx % _range)));
    return true;
  }

  SYCL_EXTERNAL inline void reset() const {
    for (uint16_t i = 0; i < _size; i++) { _data[i] = static_cast<bitmap_type>(0); }
  }

  SYCL_EXTERNAL inline void reset(uint32_t id) const { _data[id] = static_cast<bitmap_type>(0); }

  /// @brief Returns whether `idx` is in the frontier.
  SYCL_EXTERNAL inline bool check(T idx) const { return _data[0][idx / _range] & (static_cast<bitmap_type>(1) << (idx % _range)); }

  SYCL_EXTERNAL inline bool empty() const {
    bitmap_type any = static_cast<bitmap_type>(0);
    for (uint32_t i = 0; i < _size[0]; i++) { any |= _data[0][i]; }
    return any == static_cast<bitmap_type>(0);
  }

  SYCL_EXTERNAL inline bool empty(uint32_t el_idx, uint16_t level) const { return _data[level][el_idx]; }

  /// @brief Marks `idx` on levels `First` and above, skipping the atomic where the bit is already set.
  template<uint16_t First>
  SYCL_EXTERNAL inline void setUpperLevels(T idx) const {
#pragma unroll
    for (uint16_t i = First; i < Levels; i++) {
      T lidx = idx;
      for (uint16_t _ = 0; _ < i; _++) { lidx /= _range; } // the index must be divided by the range^level
      if (!(_data[i][getBitmapIndex(lidx)] & (static_cast<bitmap_type>(1) << (lidx % _range)))) {
        sycl::atomic_ref<bitmap_type, sycl::memory_order::relaxed, sycl::memory_scope::device> ref(_data[i][getBitmapIndex(lidx)]);
        ref |= static_cast<bitmap_type>(static_cast<bitmap_type>(1) << (lidx % _range));
      }
    }
  }

  /// @brief Returns the index of the level-0 word that holds element `idx`.
  SYCL_EXTERNAL inline const uint32_t getBitmapIndex(T idx) const { return static_cast<uint32_t>(idx / _range); }

  SYCL_EXTERNAL inline int* getOffsets() const { return _offsets; }

  SYCL_EXTERNAL inline uint32_t* getOffsetsSize() const { return _offsets_size; }

  /// @brief The vertex list: every element of the frontier while it tracks insertions (see FrontierMLB::setTracking()).
  SYCL_EXTERNAL inline const WorkListDevice<T>& getVertexList() const { return _vertex_list; }

  /// @brief Whether insert() appends new elements to the vertex list.
  SYCL_EXTERNAL inline bool isTracking() const { return _tracking; }

  SYCL_EXTERNAL inline uint32_t getBitmapSize(const uint level) const { return _size[level]; }

  SYCL_EXTERNAL inline bitmap_type* getData(const uint level) const { return _data[level]; }

  SYCL_EXTERNAL inline bool check(const uint level, T idx) const {
    return _data[level][idx / _range] & (static_cast<bitmap_type>(1) << (idx % _range));
  }

  void setData(bitmap_type* data[Levels]) {
    for (uint16_t i = 0; i < Levels; i++) { this->_data[i] = data[i]; }
  }

  void setData(const uint level, bitmap_type* data) { this->_data[level] = data; }

  void setOffsets(int* offsets) { this->_offsets = offsets; }

  void setOffsetsSize(uint32_t* offsets_size) { this->_offsets_size = offsets_size; }

  void setVertexList(const WorkListDevice<T>& list) { this->_vertex_list = list; }

  void setTracking(bool tracking) { this->_tracking = tracking; }

protected:
  uint _range;                ///< The range of the bitmap.
  T _num_elems;               ///< The number of elements in the bitmap.
  uint32_t _size[Levels];     ///< The size of the bitmap.
  bitmap_type* _data[Levels]; ///< Pointer to the bitmap.

  int* _offsets;
  uint32_t* _offsets_size;

  WorkListDevice<T> _vertex_list; ///< Every element of the frontier, while `_tracking` is set.
  bool _tracking = false;         ///< Whether insert() appends new elements to `_vertex_list`.
};

/**
 * @brief Multi-level bitmap frontier: the host-side owner of the device bitmaps. Use it through Frontier.
 *
 * Before each operator, computeActiveFrontier() lists the level-0 words that may hold elements, so kernels launch work
 * proportional to the number of those words instead of to the size of the graph.
 *
 * @tparam T The type of the elements.
 * @tparam Levels The number of bitmap levels.
 * @tparam DeviceFrontier The device view type.
 */
template<typename T, size_t Levels = 2, DeviceFrontierConcept DeviceFrontier = MLBDevice<T, Levels>>
class FrontierMLB {
public:
  using bitmap_type = typename DeviceFrontier::bitmap_type;
  using device_frontier_type = DeviceFrontier;
  using frontier_state_type = BitmapState<Levels, bitmap_type>;

  /// @brief Allocates an empty frontier for `num_elems` elements in the device memory of `q`.
  FrontierMLB(sycl::queue& q, size_t num_elems) : _queue(q), _bitmap(num_elems) {
    bitmap_type* ptr[Levels];
#pragma unroll
    for (size_t i = 0; i < Levels; i++) {
      size_t size = _bitmap.getBitmapSize(i);
      ptr[i] = sygraph::memory::detail::memoryAlloc<bitmap_type, memory::space::device>(size, _queue);
      _queue.fill(ptr[i], static_cast<bitmap_type>(0), size);
    }
    _queue.wait();
    int* offsets = sygraph::memory::detail::memoryAlloc<int, memory::space::device>(_bitmap.getBitmapSize(), _queue);
    uint32_t* offsets_size = sygraph::memory::detail::memoryAlloc<uint32_t, memory::space::device>(1, _queue);
    auto size = _bitmap.getBitmapSize();
    _queue.fill(offsets_size, static_cast<uint32_t>(0), 1).wait();

    _bitmap.setData(ptr);
    _bitmap.setOffsets(offsets);
    _bitmap.setOffsetsSize(offsets_size);
  }

  FrontierMLB(const FrontierMLB&) = delete;
  FrontierMLB& operator=(const FrontierMLB&) = delete;

  FrontierMLB(FrontierMLB&& other) noexcept : _queue(other._queue), _bitmap(other._bitmap), _list_valid(other._list_valid) {
    other._bitmap = DeviceFrontier(other._bitmap.getNumElems());
    for (size_t i = 0; i < Levels; i++) { other._bitmap.setData(i, nullptr); }
    other._bitmap.setOffsets(nullptr);
    other._bitmap.setOffsetsSize(nullptr);
    other._bitmap.setVertexList({});
    other._bitmap.setTracking(false);
    other._list_valid = false;
  }

  FrontierMLB& operator=(FrontierMLB&&) = delete;

  ~FrontierMLB() {
    for (size_t i = 0; i < Levels; i++) {
      auto* data = _bitmap.getData(i);
      memory::detail::releaseUSM(data, _queue);
      _bitmap.setData(i, data);
    }
    auto* offsets = _bitmap.getOffsets();
    memory::detail::releaseUSM(offsets, _queue);
    _bitmap.setOffsets(offsets);

    auto* offsets_size = _bitmap.getOffsetsSize();
    memory::detail::releaseUSM(offsets_size, _queue);
    _bitmap.setOffsetsSize(offsets_size);

    auto list = _bitmap.getVertexList();
    if (list.isAllocated()) {
      auto* items = list.getItems();
      auto* count = list.getCount();
      memory::detail::releaseUSM(items, _queue);
      memory::detail::releaseUSM(count, _queue);
    }
  }

  size_t getBitmapSize() const { return _bitmap.getBitmapSize(); }

  size_t getNumElems() const { return _bitmap.getNumElems(); }

  size_t getBitmapRange() const { return _bitmap.getBitmapRange(); }

  bool selfAllocated() const { return false; }

  /// @brief Returns whether the frontier is empty. Blocking.
  bool empty() const {
    auto bitmap = this->getDeviceFrontier();

    const size_t local_size = sygraph::config::getWorkGroupSize(_queue);
    const size_t global_size = local_size * sygraph::detail::device::getNumComputeUnits(_queue);

    // Upper levels only mark words that may hold elements (remove() clears level 0 alone), so scan level 0.
    size_t bitmap_size = bitmap.getBitmapSize(0);
    size_t moduled_size = bitmap_size % local_size ? bitmap_size + local_size - (bitmap_size % local_size) : bitmap_size;

    bool check = false;
    sycl::buffer<bool, 1> check_buf(&check, sycl::range<1>(1));
    check_buf.set_write_back(false);

    auto e = _queue.submit([&](sycl::handler& cgh) {
      sycl::accessor check_acc(check_buf, cgh, sycl::read_write);

      cgh.parallel_for<is_mlb_frontier_empty_kernel>(sycl::nd_range<1>{global_size, local_size}, [=](sycl::nd_item<1> item) {
        sycl::group<1> group = item.get_group();
        bool tmp = false;
        for (auto i = item.get_global_linear_id(); i < moduled_size && !tmp && !check_acc[0]; i += global_size) {
          tmp = sycl::any_of_group(group, i < bitmap_size ? bitmap.getData(0)[i] : 0, [](bitmap_type val) { return val != 0; });
        }
        if (group.leader() && !check_acc[0] && tmp) check_acc[0] = true;
      });
    });
    e.wait();
#ifdef ENABLE_PROFILING
    sygraph::Profiler::addEvent(e, "isFrontierEmpty");
#endif
    return !check_buf.get_host_access()[0];
  }

  /// @brief Returns whether `idx` is in the frontier. Blocking.
  bool check(size_t idx) const {
    sycl::buffer<bool, 1> check_buf(sycl::range<1>(1));
    auto e = _queue.submit([&](sycl::handler& cgh) {
      sycl::accessor check_acc(check_buf, cgh, sycl::write_only);
      auto bitmap = this->getDeviceFrontier();
      cgh.single_task([=]() { check_acc[0] = bitmap.check(idx); });
    });
    e.wait();
#ifdef ENABLE_PROFILING
    sygraph::Profiler::addEvent(e, "checkFrontierElement");
#endif
    sycl::host_accessor check_acc(check_buf);
    return check_acc[0];
  }

  /// @brief Adds `idx` to the frontier. Launches one kernel: for many elements, insert from a kernel through getDeviceFrontier().
  bool insert(size_t idx) {
    auto e = _queue.submit([&](sycl::handler& cgh) {
      auto bitmap = this->getDeviceFrontier();
      cgh.single_task([=]() { bitmap.insert(idx); });
    });
    e.wait();
#ifdef ENABLE_PROFILING
    sygraph::Profiler::addEvent(e, "insertFrontierElement");
#endif
    return true;
  }

  /// @brief Removes `idx` from the frontier. Blocking.
  bool remove(size_t idx) {
    auto e = _queue.submit([&](sycl::handler& cgh) {
      auto bitmap = this->getDeviceFrontier();
      cgh.single_task([=]() { bitmap.remove(idx); });
    });
    e.wait();
#ifdef ENABLE_PROFILING
    sygraph::Profiler::addEvent(e, "removeFrontierElement");
#endif
    return true;
  }

  /// @brief Returns the number of elements in the frontier (a population count). Blocking.
  inline const size_t size() const {
    size_t active_count = 0;
    sycl::buffer<size_t, 1> size_buf(&active_count, sycl::range<1>(1));
    size_t frontier_size = this->getBitmapSize();
    size_t bitmap_range = this->getBitmapRange();
    auto e = _queue.submit([&](sycl::handler& cgh) {
      auto bitmap = this->getDeviceFrontier();
      auto size_acc = size_buf.get_access<sycl::access::mode::read_write>(cgh);
      cgh.parallel_for<compute_size_mlb_frontier_kernel>(sycl::range<1>{frontier_size}, [=](sycl::id<1> idx) {
        sycl::atomic_ref<size_t, sycl::memory_order::relaxed, sycl::memory_scope::device> ref(size_acc[0]);
        size_t num_active_nodes = 0;
        bitmap_type t = bitmap.getData()[idx];
        for (size_t i = 0; i < bitmap_range; i++) {
          if (t & (static_cast<bitmap_type>(1) << i)) { num_active_nodes++; }
        }
        ref += num_active_nodes;
      });
    });
    e.wait();
#ifdef ENABLE_PROFILING
    sygraph::Profiler::addEvent(e, "computeFrontierSize");
#endif
    sycl::host_accessor<size_t, 1> size_acc(size_buf);
    return size_acc[0];
  }

  /// @brief Adds the elements of `other` to this frontier (union). Blocking.
  void merge(const FrontierMLB<T>& other) {
    _list_valid = false; // the merged elements are not in the vertex list
    // Every level is combined so that the upper levels keep marking all words that may hold elements.
    for (uint level = 0; level < Levels; level++) {
      auto e = _queue.submit([&](sycl::handler& cgh) {
        auto* data = this->getDeviceFrontier().getData(level);
        auto* other_data = other.getDeviceFrontier().getData(level);
        cgh.parallel_for<merge_mlb_frontier_kernel>(sycl::range<1>(_bitmap.getBitmapSize(level)),
                                                    [=](sycl::id<1> idx) { data[idx] |= other_data[idx]; });
      });
#ifdef ENABLE_PROFILING
      sygraph::Profiler::addEvent(e, "mergeFrontier");
#endif
    }
    _queue.wait();
  }

  /// @brief Keeps only the elements also in `other` (intersection). Blocking.
  void intersect(const FrontierMLB<T>& other) {
    // Every level is combined so that the upper levels keep marking all words that may hold elements.
    for (uint level = 0; level < Levels; level++) {
      auto e = _queue.submit([&](sycl::handler& cgh) {
        auto* data = this->getDeviceFrontier().getData(level);
        auto* other_data = other.getDeviceFrontier().getData(level);
        cgh.parallel_for<intersect_mlb_frontier_kernel>(sycl::range<1>(_bitmap.getBitmapSize(level)),
                                                        [=](sycl::id<1> idx) { data[idx] &= other_data[idx]; });
      });
#ifdef ENABLE_PROFILING
      sygraph::Profiler::addEvent(e, "intersectFrontier");
#endif
    }
    _queue.wait();
  }

  /// @brief Copies every bitmap level to host memory, for loadState(). Blocking.
  sygraph::frontier::detail::BitmapState<Levels, bitmap_type> saveState() {
    sygraph::frontier::detail::BitmapState<Levels, bitmap_type> state;
#pragma unroll
    for (size_t i = 0; i < Levels; i++) {
      state.size[i] = _bitmap.getBitmapSize(i);
      state.data[i].resize(state.size[i]);
      auto e = _queue.copy(_bitmap.getData(i), state.data[i].data(), state.size[i]);
#ifdef ENABLE_PROFILING
      sygraph::Profiler::addEvent(e, "saveFrontierState_level_" + std::to_string(i));
#endif
    }

    _queue.wait();
    return state;
  }

  /// @brief Restores a state returned by saveState() on a frontier of the same size. Blocking.
  void loadState(const sygraph::frontier::detail::BitmapState<Levels, bitmap_type>& state) {
    _list_valid = false;
#pragma unroll
    for (size_t i = 0; i < Levels; i++) {
      assert(state.size[i] == _bitmap.getBitmapSize(i));
      auto e = _queue.copy(state.data[i].data(), _bitmap.getData(i), state.size[i]);
#ifdef ENABLE_PROFILING
      sygraph::Profiler::addEvent(e, "loadFrontierState_level_" + std::to_string(i));
#endif
    }
    _queue.wait();
  }

  /**
   * @brief Removes every element. Blocking.
   *
   * Equivalent to `clearAsync().wait()`.
   */
  void clear() { clearAsync().wait(); }

  /**
   * @brief Removes every element without waiting for completion.
   *
   * When the vertex list is current (see isVertexListCurrent()), only the words holding listed elements are reset, so
   * the cost is proportional to the frontier instead of to the graph; the kernel falls back to resetting every word when
   * that is cheaper or when the list overflowed. Otherwise every level is reset.
   *
   * On an out-of-order queue, wait for the returned event before the next command that reads or writes this frontier.
   *
   * @return An event that completes when the frontier is empty.
   */
  sygraph::Event clearAsync() {
    auto bitmap = this->getDeviceFrontier();
    auto list = bitmap.getVertexList();

    if (isVertexListCurrent()) {
      const size_t local_size = sygraph::config::getWorkGroupSize(_queue);
      const size_t global_size = local_size * sygraph::detail::device::getNumComputeUnits(_queue);
      size_t total_words = 0;
      for (size_t i = 0; i < Levels; i++) { total_words += bitmap.getBitmapSize(i); }
      const uint32_t range = bitmap.getBitmapRange();

      auto e = _queue.submit([&](sycl::handler& cgh) {
        cgh.parallel_for(sycl::nd_range<1>{global_size, local_size}, [=](sycl::nd_item<1> item) {
          const size_t gid = item.get_global_linear_id();
          const uint32_t listed = list.rawSize();
          // Every work-item reads the same counter, so they all take the same branch.
          if (listed > list.getCapacity() || static_cast<size_t>(listed) * Levels > total_words) {
            for (uint16_t level = 0; level < Levels; level++) {
              bitmap_type* data = bitmap.getData(level);
              for (size_t i = gid; i < bitmap.getBitmapSize(level); i += global_size) { data[i] = static_cast<bitmap_type>(0); }
            }
          } else {
            for (size_t i = gid; i < listed; i += global_size) {
              // Every element covered by these words is listed, so the whole word can be reset on every level.
              size_t idx = static_cast<size_t>(list[static_cast<uint32_t>(i)]);
              for (uint16_t level = 0; level < Levels; level++) {
                idx /= range;
                sycl::atomic_ref<bitmap_type, sycl::memory_order::relaxed, sycl::memory_scope::device> word(bitmap.getData(level)[idx]);
                word.store(static_cast<bitmap_type>(0));
              }
            }
          }
        });
      });
#ifdef ENABLE_PROFILING
      sygraph::Profiler::addEvent(e, "clearFrontierSparse");
#endif
      // Reset the counter only after every work-group has read it.
      auto reset_e = _queue.submit([&](sycl::handler& cgh) {
        cgh.depends_on(e);
        cgh.fill(list.getCount(), static_cast<uint32_t>(0), 1);
      });
      return reset_e;
    }

    std::vector<sycl::event> events;
    for (size_t i = 0; i < Levels; i++) {
      auto e = _queue.fill(_bitmap.getData(i), static_cast<bitmap_type>(0), _bitmap.getBitmapSize(i));
#ifdef ENABLE_PROFILING
      sygraph::Profiler::addEvent(e, "clearFrontierLevel_" + std::to_string(i));
#endif
      events.push_back(e);
    }
    events.push_back(_queue.fill(_bitmap.getOffsetsSize(), static_cast<uint32_t>(0), 1));
    if (list.isAllocated()) { events.push_back(_queue.fill(list.getCount(), static_cast<uint32_t>(0), 1)); }
    // An empty list is exact: with tracking on, it stays current from here.
    _list_valid = true;
    return joinEvents(events);
  }

  /**
   * @brief Makes insert() append every new element to the vertex list.
   *
   * While tracking is on, the vertex list holds every element of the frontier (and, after remove(), possibly some that
   * were removed), so operators can map work-items to elements directly and clearAsync() resets only the listed words.
   * Inserting through merge() or loadState() makes the list stale until the next clear() or buildVertexList().
   *
   * Allocates the list on first use (4 bytes per element of the frontier's range).
   */
  void setTracking(bool tracking) {
    ensureVertexList();
    if (tracking && !_bitmap.isTracking()) { _list_valid = false; }
    _bitmap.setTracking(tracking);
  }

  /// @brief Whether insert() appends new elements to the vertex list.
  bool isTracking() const { return _bitmap.isTracking(); }

  /// @brief Whether the vertex list holds every element, so operators can use it without rebuilding it.
  bool isVertexListCurrent() const { return _bitmap.isTracking() && _list_valid; }

  /**
   * @brief Returns the number of listed elements: one 4-byte read instead of a scan of the bitmap. Blocking.
   *
   * Requires a current vertex list (isVertexListCurrent()). It is the exact size while only insertions happened since
   * the list was built or the frontier cleared; elements removed afterwards are still counted. Where that holds (e.g. a
   * push loop of advances), `listedCount() == 0` replaces empty() at a fraction of its cost on large graphs.
   *
   * @throws std::logic_error if the vertex list is not current.
   */
  size_t listedCount() const {
    if (!isVertexListCurrent()) { throw std::logic_error("FrontierMLB::listedCount: the vertex list is not current"); }
    uint32_t count = 0;
    _queue.copy(_bitmap.getVertexList().getCount(), &count, 1).wait_and_throw();
    return static_cast<size_t>(count);
  }

  /**
   * @brief Rebuilds the vertex list from the bitmap. Non-blocking.
   *
   * Lists every element once, in no particular order. Allocates the list on first use.
   *
   * @return An event that completes when the list is built.
   */
  sycl::event buildVertexList() const {
    ensureVertexList();
    auto bitmap = this->getDeviceFrontier();
    auto list = bitmap.getVertexList();
    const size_t local_size = sygraph::config::getWorkGroupSize(_queue);
    const size_t global_size = local_size * sygraph::detail::device::getNumComputeUnits(_queue);

    auto reset_e = _queue.fill(list.getCount(), static_cast<uint32_t>(0), 1);
    auto active_e = computeActiveFrontier();
    auto e = _queue.submit([&](sycl::handler& cgh) {
      cgh.depends_on({reset_e, active_e});
      cgh.parallel_for(sycl::nd_range<1>{global_size, local_size}, [=](sycl::nd_item<1> item) {
        const uint32_t words = *bitmap.getOffsetsSize();
        const uint32_t range = bitmap.getBitmapRange();
        for (size_t i = item.get_global_linear_id(); i < words; i += global_size) {
          const uint32_t word = static_cast<uint32_t>(bitmap.getOffsets()[i]);
          bitmap_type bits = bitmap.getData(0)[word];
          const uint32_t count = static_cast<uint32_t>(sycl::popcount(bits));
          if (count == 0) { continue; }
          // One atomic per word, then the word's elements fill the reserved slots.
          uint32_t slot = list.reserve(count);
          while (bits != 0) {
            const uint32_t bit = static_cast<uint32_t>(sycl::ctz(bits));
            list.write(slot++, static_cast<T>(word * range + bit));
            bits &= static_cast<bitmap_type>(bits - 1);
          }
        }
      });
    });
#ifdef ENABLE_PROFILING
    sygraph::Profiler::addEvent(e, "buildVertexList");
#endif
    _list_valid = true;
    return e;
  }

  /**
   * @brief Returns an event after which the vertex list holds every element: rebuilds it unless it is current.
   */
  sycl::event prepareVertexList() const {
    if (isVertexListCurrent()) { return {}; }
    return buildVertexList();
  }

  /// @brief Returns the device view, for use inside kernels.
  const DeviceFrontier& getDeviceFrontier() const { return _bitmap; }

  /**
   * @brief Computes the active frontier by populating the offsets array with the indices of active elements.
   * @param invert If true, computes the inactive frontier instead (for pull-based advance operations).
   */
  sycl::event computeActiveFrontier(bool invert = false) const {
    sycl::range<1> local_range{sygraph::config::getWorkGroupSize(_queue)};
    auto bitmap = this->getDeviceFrontier();
    size_t size = bitmap.getBitmapSize(1);
    size_t level0_size = bitmap.getBitmapSize(0);
    uint32_t range = bitmap.getBitmapRange();
    size_t global_size = sygraph::detail::device::getNumComputeUnits(_queue) * local_range[0];
    sycl::range<1> global_range{global_size};

    // Reset the counter before the kernel: resetting it from inside would race with other work-groups' additions.
    auto reset_e = _queue.fill(bitmap.getOffsetsSize(), static_cast<uint32_t>(0), 1);

    auto e = this->_queue.submit([&](sycl::handler& cgh) {
      cgh.depends_on(reset_e);
      // Each round, a work-item scans at most one level-1 word, which yields at most `range` offsets.
      // TODO: this buffer exceeds 64 KB at the default sizes; see the @todo on sygraph::config::setWorkGroupSize.
      sycl::local_accessor<int, 1> local_offsets(local_range[0] * range, cgh);
      sycl::local_accessor<uint32_t, 1> local_size(1, cgh);

      cgh.parallel_for<mlb_compute_active_frontier_kernel>(
          sycl::nd_range<1>{global_range, local_range},
          [=, offsets_size = bitmap.getOffsetsSize(), offsets = bitmap.getOffsets()](sycl::nd_item<1> item) {
            auto group = item.get_group();
            const size_t gid = item.get_global_linear_id();
            const size_t lid = item.get_local_linear_id();
            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group> local_size_ref(local_size[0]);
            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device> offsets_size_ref{offsets_size[0]};

            // The loop bound is the same for every work-item of the group, so the barriers below are reached uniformly.
            for (size_t base = 0; base < size; base += global_size) {
              if (group.leader()) { local_size_ref.store(0); }
              sycl::group_barrier(group);

              const size_t word = base + gid;
              if (word < size) {
                bitmap_type data = bitmap.getData(1)[word];
                for (size_t i = 0; i < range && i + (word * range) < level0_size; i++) {
                  bool is_active = (data & (static_cast<bitmap_type>(1) << i)) != 0;
                  if ((!invert && !is_active)
                      || (invert && is_active && (bitmap.getData(0)[i + (word * range)] == std::numeric_limits<bitmap_type>::max()))) {
                    continue;
                  }
                  local_offsets[local_size_ref++] = static_cast<int>(i + (word * range));
                }
              }
              sycl::group_barrier(group);

              const uint32_t count = local_size_ref.load();
              size_t data_offset = 0;
              if (group.leader()) { data_offset = offsets_size_ref.fetch_add(count); }
              data_offset = sycl::group_broadcast(group, data_offset, 0);
              for (size_t i = lid; i < count; i += item.get_local_range(0)) { offsets[data_offset + i] = local_offsets[i]; }
              sycl::group_barrier(group);
            }
          });
    });

#ifdef ENABLE_PROFILING
    sygraph::Profiler::addEvent(e, "computeActiveFrontier");
#endif
    return e;
  }

  static void swap(FrontierMLB<T>& a, FrontierMLB<T>& b) {
    std::swap(a._bitmap, b._bitmap);
    std::swap(a._list_valid, b._list_valid);
  }

protected:
  sycl::queue& _queue;    ///< The SYCL queue used for memory allocation.
  DeviceFrontier _bitmap; ///< The bitmap.
  /// Host-side: whether the vertex list was complete when last known. Meaningful only while tracking is on.
  mutable bool _list_valid = false;

  /// @brief Allocates the vertex list on first use.
  void ensureVertexList() const {
    if (_bitmap.getVertexList().isAllocated()) { return; }
    const size_t capacity = _bitmap.getNumElems();
    T* items = sygraph::memory::detail::memoryAlloc<T, memory::space::device>(capacity, _queue);
    uint32_t* count = sygraph::memory::detail::memoryAlloc<uint32_t, memory::space::device>(1, _queue);
    _queue.fill(count, static_cast<uint32_t>(0), 1).wait();
    const_cast<DeviceFrontier&>(_bitmap).setVertexList(WorkListDevice<T>(items, count, static_cast<uint32_t>(capacity)));
  }

  /// @brief Returns one event that completes after all `events`.
  sycl::event joinEvents(const std::vector<sycl::event>& events) const {
    return _queue.submit([&](sycl::handler& cgh) {
      cgh.depends_on(events);
      cgh.single_task([]() {});
    });
  }
};


} // namespace detail
} // namespace frontier
} // namespace sygraph
