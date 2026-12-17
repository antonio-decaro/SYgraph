/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <sygraph/operators/config.hpp>
#include <sygraph/sycl/event.hpp>
#include <sygraph/utils/config.hpp>
#include <sygraph/utils/device.hpp>
#include <sygraph/utils/memory.hpp>
#include <sygraph/utils/profiler.hpp>
#include <sygraph/utils/types.hpp>
#include <sygraph/utils/vector.hpp>

#ifndef SYGRAPH_MLB_COUNTED
/// Keep the number of elements in insert() and remove(), so that size() and empty() read one counter.
#define SYGRAPH_MLB_COUNTED 1
#endif
#ifndef SYGRAPH_MLB_WORDLIST
/// List the level-0 words as they gain their first element, so that push advances and clear() follow the list.
#define SYGRAPH_MLB_WORDLIST 1
#endif

namespace sygraph {
namespace frontier {

namespace detail {

inline constexpr bool mlb_counted = SYGRAPH_MLB_COUNTED != 0;
inline constexpr bool mlb_wordlist = SYGRAPH_MLB_WORDLIST != 0;

class mlb_compute_active_frontier_kernel;
class is_mlb_frontier_empty_kernel;
class compute_size_mlb_frontier_kernel;
class merge_mlb_frontier_kernel;
class clear_listed_mlb_frontier_kernel;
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
 *
 * insert() and remove() also keep the number of elements in a counter, and the insert that sets a level-1 bit appends
 * its level-0 word to the offsets list. A level-1 bit is never cleared before clear(), so every word is listed at most
 * once, and every non-empty word is listed. Both updates are aggregated over the work-items that make them together.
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

  /// @brief Atomically adds `idx` to the frontier. Upper levels are only updated when its word was empty. Always returns true.
  SYCL_EXTERNAL inline bool insert(T idx) const {
    const uint32_t word = getBitmapIndex(idx);
    const bitmap_type bit = static_cast<bitmap_type>(1) << (idx % _range);
    if (_data[0][word] & bit) { return true; }
    sycl::atomic_ref<bitmap_type, sycl::memory_order::relaxed, sycl::memory_scope::device> ref(_data[0][word]);
    const bitmap_type old = ref.fetch_or(bit);
    if (old & bit) { return true; }
    if constexpr (mlb_counted) { aggregatedAdd(_count, false); }
    // A word that held an element already has its upper bits: they are set by the insert that found it empty.
    if (old == 0) { markWord(word); }
    return true;
  }

  /// @brief Atomically removes `idx` from the frontier (level 0 only). Always returns true.
  SYCL_EXTERNAL inline bool remove(T idx) const {
    const uint32_t word = getBitmapIndex(idx);
    const bitmap_type bit = static_cast<bitmap_type>(1) << (idx % _range);
    if (!(_data[0][word] & bit)) { return true; }
    sycl::atomic_ref<bitmap_type, sycl::memory_order::relaxed, sycl::memory_scope::device> ref(_data[0][word]);
    const bitmap_type old = ref.fetch_and(static_cast<bitmap_type>(~bit));
    if constexpr (mlb_counted) {
      if (old & bit) { aggregatedAdd(_count, true); }
    }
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

  /// @brief Returns the index of the level-0 word that holds element `idx`.
  SYCL_EXTERNAL inline const uint32_t getBitmapIndex(T idx) const { return static_cast<uint32_t>(idx / _range); }

  SYCL_EXTERNAL inline int* getOffsets() const { return _offsets; }

  SYCL_EXTERNAL inline uint32_t* getOffsetsSize() const { return _offsets_size; }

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

  /// @brief The element counter kept by insert() and remove().
  SYCL_EXTERNAL inline uint32_t* getCount() const { return _count; }

  void setCount(uint32_t* count) { this->_count = count; }

protected:
  /// Adds one to `*counter` (or subtracts one) for every work-item that calls it together: the leader makes one atomic.
  SYCL_EXTERNAL static inline void aggregatedAdd(uint32_t* counter, bool subtract) {
    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device> ref(*counter);
#ifdef __SYCL_DEVICE_ONLY__
    auto group = sycl::ext::oneapi::experimental::this_kernel::get_opportunistic_group();
    if (group.leader()) {
      const uint32_t n = static_cast<uint32_t>(group.get_local_linear_range());
      if (subtract) {
        ref.fetch_sub(n);
      } else {
        ref.fetch_add(n);
      }
    }
#else
    if (subtract) {
      ref.fetch_sub(1);
    } else {
      ref.fetch_add(1);
    }
#endif
  }

  /// Sets the upper-level bits of level-0 word `word`, which just gained its first element. The insert that sets the
  /// level-1 bit lists the word.
  SYCL_EXTERNAL inline void markWord(uint32_t word) const {
    uint32_t lidx = word;
#pragma unroll
    for (uint16_t i = 1; i < Levels; i++) {
      const uint32_t w = lidx / _range;
      const bitmap_type bit = static_cast<bitmap_type>(1) << (lidx % _range);
      if (_data[i][w] & bit) { return; }
      sycl::atomic_ref<bitmap_type, sycl::memory_order::relaxed, sycl::memory_scope::device> ref(_data[i][w]);
      const bitmap_type old = ref.fetch_or(bit);
      if (old & bit) { return; }
      if (i == 1) {
        if constexpr (mlb_wordlist) { appendWord(word); }
      }
      if (old != 0) { return; }
      lidx = w;
    }
  }

  /// Appends `word` to the offsets list; the work-items that append together reserve their slots with one atomic.
  SYCL_EXTERNAL inline void appendWord(uint32_t word) const {
    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device> ref(*_offsets_size);
#ifdef __SYCL_DEVICE_ONLY__
    auto group = sycl::ext::oneapi::experimental::this_kernel::get_opportunistic_group();
    uint32_t base = 0;
    if (group.leader()) { base = ref.fetch_add(static_cast<uint32_t>(group.get_local_linear_range())); }
    base = sycl::group_broadcast(group, base);
    const uint32_t pos = base + static_cast<uint32_t>(group.get_local_linear_id());
#else
    const uint32_t pos = ref.fetch_add(1);
#endif
    // The list holds each word at most once; the bound only guards a list that a pull scan has overwritten.
    if (pos < _size[0]) { _offsets[pos] = static_cast<int>(word); }
  }


  uint _range;                ///< The range of the bitmap.
  T _num_elems;               ///< The number of elements in the bitmap.
  uint32_t _size[Levels];     ///< The size of the bitmap.
  bitmap_type* _data[Levels]; ///< Pointer to the bitmap.

  int* _offsets;
  uint32_t* _offsets_size;
  uint32_t* _count; ///< Number of elements, kept by insert() and remove().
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
    uint32_t* count = sygraph::memory::detail::memoryAlloc<uint32_t, memory::space::device>(1, _queue);
    _queue.fill(offsets_size, static_cast<uint32_t>(0), 1);
    _queue.fill(count, static_cast<uint32_t>(0), 1);
    _queue.wait();

    _bitmap.setData(ptr);
    _bitmap.setOffsets(offsets);
    _bitmap.setOffsetsSize(offsets_size);
    _bitmap.setCount(count);
  }

  FrontierMLB(const FrontierMLB&) = delete;
  FrontierMLB& operator=(const FrontierMLB&) = delete;

  FrontierMLB(FrontierMLB&& other) noexcept
      : _queue(other._queue), _bitmap(other._bitmap), _count_valid(other._count_valid), _list_valid(other._list_valid) {
    other._bitmap = DeviceFrontier(other._bitmap.getNumElems());
    for (size_t i = 0; i < Levels; i++) { other._bitmap.setData(i, nullptr); }
    other._bitmap.setOffsets(nullptr);
    other._bitmap.setOffsetsSize(nullptr);
    other._bitmap.setCount(nullptr);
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

    auto* count = _bitmap.getCount();
    memory::detail::releaseUSM(count, _queue);
    _bitmap.setCount(count);
  }

  size_t getBitmapSize() const { return _bitmap.getBitmapSize(); }

  size_t getNumElems() const { return _bitmap.getNumElems(); }

  size_t getBitmapRange() const { return _bitmap.getBitmapRange(); }

  bool selfAllocated() const { return false; }

  /// @brief Returns whether the frontier is empty. Blocking.
  bool empty() const {
    if (mlb_counted && _count_valid) { return readCount() == 0; }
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
    sygraph::Profiler::addEvent(e, "isFrontierEmpty");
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
    sygraph::Profiler::addEvent(e, "checkFrontierElement");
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
    sygraph::Profiler::addEvent(e, "insertFrontierElement");
    return true;
  }

  /// @brief Removes `idx` from the frontier. Blocking.
  bool remove(size_t idx) {
    auto e = _queue.submit([&](sycl::handler& cgh) {
      auto bitmap = this->getDeviceFrontier();
      cgh.single_task([=]() { bitmap.remove(idx); });
    });
    e.wait();
    sygraph::Profiler::addEvent(e, "removeFrontierElement");
    return true;
  }

  /// @brief Returns the number of elements in the frontier: the counter, or a population count after a set operation. Blocking.
  inline const size_t size() const {
    if (mlb_counted && _count_valid) { return readCount(); }
    // One work-group reduction and one atomic per work-group, into the counter itself.
    uint32_t* count = _bitmap.getCount();
    auto reset_e = _queue.fill(count, static_cast<uint32_t>(0), 1);
    const size_t words = this->getBitmapSize();
    const bitmap_type* data = _bitmap.getData(0);
    const size_t local_size = sygraph::config::getWorkGroupSize(_queue);
    const size_t global_size = local_size * sygraph::detail::device::getNumComputeUnits(_queue);
    auto e = _queue.parallel_for<compute_size_mlb_frontier_kernel>(sycl::nd_range<1>{global_size, local_size}, reset_e, [=](sycl::nd_item<1> item) {
      uint32_t local = 0;
      for (size_t i = item.get_global_linear_id(); i < words; i += global_size) { local += sycl::popcount(data[i]); }
      local = sycl::reduce_over_group(item.get_group(), local, sycl::plus<uint32_t>());
      if (item.get_group().leader()) {
        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device> ref(*count);
        ref += local;
      }
    });
    e.wait();
    sygraph::Profiler::addEvent(e, "computeFrontierSize");
    uint32_t active_count = 0;
    _queue.copy(count, &active_count, 1).wait();
    if constexpr (mlb_counted) { _count_valid = true; }
    return active_count;
  }

  /// @brief Adds the elements of `other` to this frontier (union). Non-blocking.
  sygraph::Event merge(const FrontierMLB<T>& other) {
    // New words are not listed, and the counter does not know the overlap.
    _count_valid = false;
    _list_valid = false;
    // Every level is combined so that the upper levels keep marking all words that may hold elements.
    std::vector<sycl::event> events;
    for (uint level = 0; level < Levels; level++) {
      auto e = _queue.submit([&](sycl::handler& cgh) {
        auto* data = this->getDeviceFrontier().getData(level);
        auto* other_data = other.getDeviceFrontier().getData(level);
        cgh.parallel_for<merge_mlb_frontier_kernel>(sycl::range<1>(_bitmap.getBitmapSize(level)),
                                                    [=](sycl::id<1> idx) { data[idx] |= other_data[idx]; });
      });
      sygraph::Profiler::addEvent(e, "mergeFrontier");
      events.push_back(e);
    }
    return joinEvents(events);
  }

  /// @brief Keeps only the elements also in `other` (intersection). Non-blocking.
  sygraph::Event intersect(const FrontierMLB<T>& other) {
    // Cleared level-1 bits would let a later insert list a word again.
    _count_valid = false;
    _list_valid = false;
    // Every level is combined so that the upper levels keep marking all words that may hold elements.
    std::vector<sycl::event> events;
    for (uint level = 0; level < Levels; level++) {
      auto e = _queue.submit([&](sycl::handler& cgh) {
        auto* data = this->getDeviceFrontier().getData(level);
        auto* other_data = other.getDeviceFrontier().getData(level);
        cgh.parallel_for<intersect_mlb_frontier_kernel>(sycl::range<1>(_bitmap.getBitmapSize(level)),
                                                        [=](sycl::id<1> idx) { data[idx] &= other_data[idx]; });
      });
      sygraph::Profiler::addEvent(e, "intersectFrontier");
      events.push_back(e);
    }
    return joinEvents(events);
  }

  /// @brief Removes the elements of `other` from this frontier (difference). Non-blocking.
  sygraph::Event subtract(const FrontierMLB<T>& other) {
    // The list stays a superset of the non-empty words; the counter does not know the overlap.
    _count_valid = false;
    // Level 0 only: the upper levels may then mark words that became empty, as after remove().
    auto e = _queue.submit([&](sycl::handler& cgh) {
      auto* data = this->getDeviceFrontier().getData(0);
      auto* other_data = other.getDeviceFrontier().getData(0);
      cgh.parallel_for(sycl::range<1>(_bitmap.getBitmapSize(0)), [=](sycl::id<1> idx) { data[idx] &= ~other_data[idx]; });
    });
    sygraph::Profiler::addEvent(e, "subtractFrontier");
    return {e};
  }

  /// @brief The queue the frontier was created with.
  sycl::queue& getQueue() const { return _queue; }

  /// @brief Copies every bitmap level to host memory, for loadState(). Blocking.
  sygraph::frontier::detail::BitmapState<Levels, bitmap_type> saveState() {
    sygraph::frontier::detail::BitmapState<Levels, bitmap_type> state;
#pragma unroll
    for (size_t i = 0; i < Levels; i++) {
      state.size[i] = _bitmap.getBitmapSize(i);
      state.data[i].resize(state.size[i]);
      auto e = _queue.copy(_bitmap.getData(i), state.data[i].data(), state.size[i]);
      sygraph::Profiler::addEvent(e, "saveFrontierState_level_", i);
    }

    _queue.wait();
    return state;
  }

  /// @brief Restores a state returned by saveState() on a frontier of the same size. Blocking.
  void loadState(const sygraph::frontier::detail::BitmapState<Levels, bitmap_type>& state) {
    _count_valid = false;
    _list_valid = false;
#pragma unroll
    for (size_t i = 0; i < Levels; i++) {
      assert(state.size[i] == _bitmap.getBitmapSize(i));
      auto e = _queue.copy(state.data[i].data(), _bitmap.getData(i), state.size[i]);
      sygraph::Profiler::addEvent(e, "loadFrontierState_level_", i);
    }
    _queue.wait();
  }

  /// @brief Removes every element: zeroes the listed words when the list is valid, else every level. Blocking.
  void clear() {
    sycl::event e;
    if (mlb_wordlist && _list_valid && Levels == 2) {
      auto bitmap = this->getDeviceFrontier();
      const size_t local_size = sygraph::config::getWorkGroupSize(_queue);
      const size_t global_size = local_size * sygraph::detail::device::getNumComputeUnits(_queue);
      const uint32_t capacity = bitmap.getBitmapSize(0);
      const uint32_t range = bitmap.getBitmapRange();
      e = _queue.parallel_for<clear_listed_mlb_frontier_kernel>(sycl::nd_range<1>{global_size, local_size}, [=](sycl::nd_item<1> item) {
        const uint32_t listed = sycl::min(*bitmap.getOffsetsSize(), capacity);
        for (size_t i = item.get_global_linear_id(); i < listed; i += global_size) {
          const uint32_t word = static_cast<uint32_t>(bitmap.getOffsets()[i]);
          bitmap.getData(0)[word] = 0;
          bitmap.getData(1)[word / range] = 0; // several work-items may zero the same level-1 word
        }
      });
      sygraph::Profiler::addEvent(e, "clearFrontierListed");
      e.wait();
    } else {
      for (size_t i = 0; i < Levels; i++) {
        e = _queue.fill(_bitmap.getData(i), static_cast<bitmap_type>(0), _bitmap.getBitmapSize(i));
        sygraph::Profiler::addEvent(e, "clearFrontierLevel_", i);
      }
    }
    e = _queue.fill(_bitmap.getOffsetsSize(), static_cast<uint32_t>(0), 1);
    sygraph::Profiler::addEvent(e, "clearFrontierOffsets");
    e = _queue.fill(_bitmap.getCount(), static_cast<uint32_t>(0), 1);
    _queue.wait();
    _count_valid = true;
    _list_valid = true;
  }

  /// @brief Returns the device view, for use inside kernels.
  const DeviceFrontier& getDeviceFrontier() const { return _bitmap; }

  /**
   * @brief Computes the active frontier by populating the offsets array with the indices of active elements.
   * @param invert If true, computes the inactive frontier instead (for pull-based advance operations).
   */
  sycl::event computeActiveFrontier(bool invert = false) const {
    // The inserts have listed every non-empty word already.
    if (mlb_wordlist && !invert && _list_valid) { return sycl::event{}; }
    // A push scan lists exactly the words with a level-1 bit, which is what the inserts maintain; a pull scan does not.
    _list_valid = !invert;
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

    sygraph::Profiler::addEvent(e, "computeActiveFrontier");
    return e;
  }

  static void swap(FrontierMLB<T>& a, FrontierMLB<T>& b) {
    std::swap(a._bitmap, b._bitmap);
    std::swap(a._count_valid, b._count_valid);
    std::swap(a._list_valid, b._list_valid);
  }

private:
  /// @brief Returns one event that completes after all `events`.
  sygraph::Event joinEvents(const std::vector<sycl::event>& events) const {
    return {_queue.submit([&](sycl::handler& cgh) {
      cgh.depends_on(events);
      cgh.single_task([]() {});
    })};
  }


  /// @brief Copies the element counter to the host. Blocking.
  size_t readCount() const {
    uint32_t count = 0;
    auto e = _queue.copy(_bitmap.getCount(), &count, 1);
    e.wait();
    sygraph::Profiler::addEvent(e, "frontierCountFetch");
    return count;
  }

protected:
  sycl::queue& _queue;    ///< The SYCL queue used for memory allocation.
  DeviceFrontier _bitmap; ///< The bitmap.
  mutable bool _count_valid = true; ///< Whether the device counter holds the number of elements.
  mutable bool _list_valid = true;  ///< Whether the offsets list holds every word with a level-1 bit, each once.
};


} // namespace detail
} // namespace frontier
} // namespace sygraph
