/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <sycl/sycl.hpp>

namespace sygraph {
/**
 * @brief Memory management: where graph data is allocated.
 */
namespace memory {

/**
 * @brief The USM memory space in which an object is allocated.
 */
enum class space {
  host,   /**< `sycl::malloc_host`: host memory, accessible from the device. Slow on the device. */
  device, /**< `sycl::malloc_device`: device memory. The fastest choice for graphs. */
  shared, /**< `sycl::malloc_shared`: migrates between host and device on demand. */
};

namespace detail {

template<typename T, space V>
inline T* memoryAlloc(size_t n, sycl::queue& q) {
  if constexpr (V == space::host) {
    return sycl::malloc_host<T>(n, q);
  } else if constexpr (V == space::device) {
    return sycl::malloc_device<T>(n, q);
  } else if constexpr (V == space::shared) {
    T* ptr = sycl::malloc_shared<T>(n, q);
#ifdef ENABLE_PREFETCH
    q.prefetch(ptr, n * sizeof(T)).wait();
#endif
    return ptr;
  }

  throw std::runtime_error("Unknown memory space");
}

template<typename T>
inline T* memoryAlloc(size_t n, sycl::queue& q, sygraph::memory::space s) {
  if (s == space::host) return memoryAlloc<T, space::host>(n, q);
  if (s == space::device) return memoryAlloc<T, space::device>(n, q);
  if (s == space::shared) return memoryAlloc<T, space::shared>(n, q);

  throw std::runtime_error("Unknown memory space");
}

template<typename T>
inline void releaseUSM(T*& ptr, sycl::queue& q) {
  if (ptr == nullptr) { return; }

  sycl::free(ptr, q);
  ptr = nullptr;
}

} // namespace detail
} // namespace memory
} // namespace sygraph
