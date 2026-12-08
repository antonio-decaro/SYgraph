/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <sycl/sycl.hpp>

namespace sygraph {
/**
 * @brief Device-side atomic helpers for use inside operator functors and kernels.
 *
 * Every helper wraps `sycl::atomic_ref` with relaxed memory order and device scope.
 */
namespace sync {

/**
 * @brief Performs an atomic fetch-and-add operation on the given pointer.
 *
 * This function uses SYCL's atomic_ref to perform an atomic fetch-and-add
 * operation on the value pointed to by the given pointer. The operation
 * is performed with relaxed memory order and device memory scope.
 *
 * @tparam T The type of the value to be added.
 * @param ptr A pointer to the value to be modified.
 * @param val The value to be added to the value pointed to by ptr.
 * @return The value of the pointed-to object immediately before the addition.
 */
template<typename T>
SYCL_EXTERNAL inline T atomicFetchAdd(T* ptr, T val) {
  sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::device> ref(*ptr);
  return ref.fetch_add(val);
}

/**
 * @brief Loads a value from the given pointer using SYCL atomic operations.
 *
 * This function uses SYCL's atomic_ref to load a value from the memory location
 * pointed to by the given pointer. The load operation is performed with relaxed
 * memory order and device memory scope.
 *
 * @tparam T The type of the value to be loaded.
 * @param ptr A pointer to the memory location from which the value is to be loaded.
 * @return The value loaded from the memory location.
 */
template<typename T>
SYCL_EXTERNAL inline T load(T* ptr) {
  sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::device> ref(*ptr);
  return ref.load();
}

/**
 * @brief Stores a value into the memory location pointed to by ptr using atomic operations.
 *
 * This function uses SYCL's atomic_ref to store the given value into the memory location
 * pointed to by ptr. The store operation is performed with relaxed memory order and device
 * memory scope.
 *
 * @tparam T The type of the value to be stored.
 * @param ptr A pointer to the memory location where the value will be stored.
 * @param val The value to be stored.
 */
template<typename T>
SYCL_EXTERNAL inline void store(T* ptr, T val) {
  sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::device> ref(*ptr);
  ref.store(val);
}

/**
 * @brief Atomically sets `*v1` to the minimum of `*v1` and `*v2`.
 *
 * `*v2` is read atomically, then `*v1` is updated with an atomic fetch-min. Only `*v1` is modified. Both operations
 * use relaxed memory order and device scope.
 *
 * @tparam T The type of the values.
 * @param v1 Pointer to the value to update.
 * @param v2 Pointer to the candidate value.
 * @return The value of `*v1` before the operation. The update took effect if the result is greater than `*v2`.
 */
template<typename T>
SYCL_EXTERNAL inline T min(T* v1, T* v2) {
  sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::device> ref1(*v1);
  sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::device> ref2(*v2);
  return ref1.fetch_min(ref2.load());
}

/**
 * @brief Atomically sets `*ptr` to the maximum of its value and `val`.
 *
 * The operation uses relaxed memory order and device scope.
 *
 * @tparam T The type of the value.
 * @param ptr A pointer to the value to update.
 * @param val The candidate value.
 * @return The value of `*ptr` before the operation.
 */
template<typename T>
SYCL_EXTERNAL inline T max(T* ptr, T val) {
  sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::device> ref(*ptr);
  return ref.fetch_max(val);
}

/**
 * @brief Performs an atomic compare-and-swap (CAS) on the given pointer.
 *
 * If `*ptr` equals `expected`, it is replaced with `desired`. Otherwise `expected` is updated with the current value
 * of `*ptr`. The operation uses relaxed memory order and device scope.
 *
 * @tparam T The type of the value pointed to by ptr.
 * @param ptr A pointer to the value to be compared and potentially swapped.
 * @param expected The value expected at `ptr`; on failure, it receives the value found there.
 * @param desired The value to store at `ptr` if the comparison succeeds.
 * @return true if the swap took place, false otherwise.
 */
template<typename T>
SYCL_EXTERNAL inline bool cas(T* ptr, T& expected, T desired) {
  sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::device> ref(*ptr);
  return ref.compare_exchange_strong(expected, desired);
}
} // namespace sync
} // namespace sygraph