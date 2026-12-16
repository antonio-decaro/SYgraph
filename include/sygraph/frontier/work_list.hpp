/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <cstdint>

#include <sycl/sycl.hpp>

namespace sygraph {
namespace frontier {
namespace detail {

/**
 * @brief Device view of a work list: a flat array of elements plus a device-side counter.
 *
 * Kernels iterate over a work list instead of scanning a bitmap, so the work they launch is proportional to the number
 * of listed elements. Elements are appended with append(), which reserves a slot with one atomic on the counter.
 *
 * The counter may grow past the capacity (an overflow); the elements beyond the capacity are dropped and size() is
 * clamped. Readers that must be exact check overflowed() and fall back to another source.
 *
 * Trivially copyable: capture it by value in kernels.
 *
 * @tparam T The type of the elements.
 */
template<typename T>
class WorkListDevice {
public:
  WorkListDevice() = default;
  WorkListDevice(T* items, uint32_t* count, uint32_t capacity) : _items(items), _count(count), _capacity(capacity) {}

  /// @brief Whether the list has storage.
  bool isAllocated() const { return _items != nullptr; }

  /// @brief Number of slots reserved so far, which may exceed the capacity.
  SYCL_EXTERNAL inline uint32_t rawSize() const {
    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device> ref(*_count);
    return ref.load();
  }

  /// @brief Number of readable elements: the counter, clamped to the capacity.
  SYCL_EXTERNAL inline uint32_t size() const { return sycl::min(rawSize(), _capacity); }

  /// @brief Whether more elements were appended than the list can hold.
  SYCL_EXTERNAL inline bool overflowed() const { return rawSize() > _capacity; }

  /// @brief Returns the element in slot `i` (`i < size()`).
  SYCL_EXTERNAL inline T operator[](uint32_t i) const { return _items[i]; }

  /// @brief Reserves `n` consecutive slots and returns the first one.
  SYCL_EXTERNAL inline uint32_t reserve(uint32_t n) const {
    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device> ref(*_count);
    return ref.fetch_add(n);
  }

  /// @brief Writes `value` into a slot returned by reserve(); slots past the capacity are dropped.
  SYCL_EXTERNAL inline void write(uint32_t slot, T value) const {
    if (slot < _capacity) { _items[slot] = value; }
  }

  /// @brief Appends `value`.
  SYCL_EXTERNAL inline void append(T value) const { write(reserve(1), value); }

  T* getItems() const { return _items; }
  uint32_t* getCount() const { return _count; }
  uint32_t getCapacity() const { return _capacity; }

private:
  T* _items = nullptr;
  uint32_t* _count = nullptr;
  uint32_t _capacity = 0;
};

} // namespace detail
} // namespace frontier
} // namespace sygraph
