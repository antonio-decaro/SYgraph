/*
 * Copyright (c) 2025 University of Salerno
 * SPDX-License-Identifier: Apache-2.0
 */
#pragma once

#include <CLI/CLI.hpp>
#include <cctype>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <unistd.h>

#include <sygraph/sygraph.hpp>

// Map the numeric macro to the actual object
#if GRAPH_LOCATION == 0
constexpr sygraph::memory::space graph_location = sygraph::memory::space::host;
#elif GRAPH_LOCATION == 1
constexpr sygraph::memory::space graph_location = sygraph::memory::space::device;
#elif GRAPH_LOCATION == 2
constexpr sygraph::memory::space graph_location = sygraph::memory::space::shared;
#else
#error "Invalid GRAPH_LOCATION value. Must be 0 (host), 1 (device), or 2 (shared)."
#endif

/// @brief Creates the GPU queue used by the examples.
///
/// The queue is in-order: SYgraph skips the per-command waits it needs on out-of-order queues, which matters on graphs
/// with many small levels (road networks).
inline sycl::queue makeQueue() {
  if constexpr (sygraph::profiling_enabled) {
    return sycl::queue{sycl::gpu_selector_v, {sycl::property::queue::in_order(), sycl::property::queue::enable_profiling()}};
  } else {
    return sycl::queue{sycl::gpu_selector_v, sycl::property::queue::in_order()};
  }
}

/// @brief Run-time options shared by the graph and hypergraph examples: profiling output, counters, work-group size.
struct RuntimeOptions {
  bool profile_summary = false;
  bool profile_detailed = false;
  size_t work_group_size = 0; // 0 keeps the library default
  std::string counters_path;  // where to write the work counters; empty: not written
};

struct GraphOptions : RuntimeOptions {
  bool print_output = false;
  bool validate = false;
  bool binary_format = false;
  bool matrix_market = false;
  bool undirected = false;
  bool random_source = true;
  std::string path;
  size_t source = 0;
};

/// @brief Adds the run-time flags: -v and -V (profiling), -w (work-group size), --counters (when built with counters).
inline void configureRuntimeCLI(CLI::App& app, RuntimeOptions& opts) {
  auto* profile_summary_flag = app.add_flag("-v", opts.profile_summary, "Print grouped kernel timing summary");
  auto* profile_detailed_flag = app.add_flag("-V", opts.profile_detailed, "Print detailed timing for each kernel invocation");
  if ((profile_summary_flag != nullptr) && (profile_detailed_flag != nullptr)) {
    profile_summary_flag->excludes(profile_detailed_flag);
    profile_detailed_flag->excludes(profile_summary_flag);
  }

  app.add_option("-w,--wg-size", opts.work_group_size, "Work-group size of the kernels (default: 512)")->check(CLI::PositiveNumber);

  if constexpr (sygraph::counters_enabled) {
    app.add_option("--counters", opts.counters_path, "Write the per-launch work counters of the operators to this JSON file");
  }
}

/// @brief Applies the run-time options to the library. Call it after parsing the command line.
inline void applyRuntimeOptions(const RuntimeOptions& opts) {
  if (opts.work_group_size > 0) { sygraph::config::setWorkGroupSize(opts.work_group_size); }
}

inline CLI::Option* configureBaseCLI(CLI::App& app, GraphOptions& opts) {
  auto* binary_flag = app.add_flag("-b,--binary", opts.binary_format, "Treat input as binary CSR format");
  auto* matrix_flag = app.add_flag("-m,--matrix-market", opts.matrix_market, "Treat input as Matrix Market format");
  if ((binary_flag != nullptr) && (matrix_flag != nullptr)) {
    binary_flag->excludes(matrix_flag);
    matrix_flag->excludes(binary_flag);
  }

  app.add_flag("-p,--print", opts.print_output, "Print algorithm output to stdout");

  app.add_flag("-c,--validate", opts.validate, "Validate algorithm output against CPU implementation");
  app.add_flag("-u,--undirected", opts.undirected, "Treat input COO as an undirected graph");

  CLI::Option* source_opt = app.add_option("-s,--source", opts.source, "Specify the source vertex");
  source_opt->check(CLI::NonNegativeNumber);

  configureRuntimeCLI(app, opts);

  app.add_option("graph", opts.path, "Path to the graph file")->required();

  return source_opt;
}

inline void finalizeGraphOptions(GraphOptions& opts, CLI::Option* source_opt) {
  opts.random_source = (source_opt == nullptr) || source_opt->count() <= 0;
  applyRuntimeOptions(opts);
}

template<typename ValueT, typename IndexT, typename OffsetT>
sygraph::formats::CSR<ValueT, IndexT, OffsetT> readCSR(const GraphOptions& opts, sygraph::graph::Properties* properties = nullptr) {
  sygraph::formats::CSR<ValueT, IndexT, OffsetT> csr;
  sygraph::graph::Properties local_properties;
  auto* props = properties ? properties : &local_properties;
  if (opts.binary_format) {
    std::ifstream file(opts.path, std::ios::binary);
    if (!file.is_open()) {
      std::cerr << "Error: could not open file " << opts.path << std::endl;
      exit(1);
    }
    csr = sygraph::io::csr::fromBinary<ValueT, IndexT, OffsetT>(file, props);
  } else if (opts.matrix_market) {
    csr = sygraph::io::csr::fromMM<ValueT, IndexT, OffsetT>(opts.path, props);
  } else {
    std::ifstream file(opts.path);
    if (!file.is_open()) {
      std::cerr << "Error: could not open file " << opts.path << std::endl;
      exit(1);
    }
    auto coo = sygraph::io::coo::fromCOO<ValueT, IndexT, OffsetT>(file, opts.undirected, props);
    csr = sygraph::io::csr::fromCOO(coo);
  }

  return csr;
}

/// @brief Input formats of a hypergraph, one per reader in sygraph::io::incidence.
enum class IncidenceFormat { coo, matrix_market, hmetis, binary };

/// @brief How the hypergraph examples read their input.
struct IncidenceOptions {
  bool binary_format = false; ///< -b: SYgraph binary incidence (io::incidence::toBinary).
  bool matrix_market = false; ///< -m: rectangular MatrixMarket, rows are vertices.
  bool hmetis = false;        ///< --hgr: hMETIS .hgr.
};

/// @brief Adds the input-format flags of the hypergraph examples: -b and -m as for graphs, plus --hgr. They exclude each other.
inline void configureIncidenceCLI(CLI::App& app, IncidenceOptions& opts) {
  auto* binary_flag = app.add_flag("-b,--binary", opts.binary_format, "Treat input as binary incidence format");
  auto* matrix_flag = app.add_flag("-m,--matrix-market", opts.matrix_market, "Treat input as Matrix Market format (rows are vertices)");
  auto* hgr_flag = app.add_flag("--hgr", opts.hmetis, "Treat input as hMETIS .hgr format");
  binary_flag->excludes(matrix_flag)->excludes(hgr_flag);
  matrix_flag->excludes(binary_flag)->excludes(hgr_flag);
  hgr_flag->excludes(binary_flag)->excludes(matrix_flag);
}

/**
 * @brief Tells which format a hypergraph file is in.
 *
 * An explicit flag wins. Without one, the extension decides (`.bin`, `.mtx`, `.hgr`, case-insensitive), and any other
 * file is read as a COO pin list, the default text format, as for graphs.
 */
inline IncidenceFormat detectIncidenceFormat(const std::string& path, const IncidenceOptions& opts) {
  if (opts.binary_format) { return IncidenceFormat::binary; }
  if (opts.matrix_market) { return IncidenceFormat::matrix_market; }
  if (opts.hmetis) { return IncidenceFormat::hmetis; }
  const auto dot = path.find_last_of('.');
  std::string ext = dot == std::string::npos ? "" : path.substr(dot + 1);
  for (auto& c : ext) { c = static_cast<char>(std::tolower(static_cast<unsigned char>(c))); }
  if (ext == "bin") { return IncidenceFormat::binary; }
  if (ext == "mtx") { return IncidenceFormat::matrix_market; }
  if (ext == "hgr") { return IncidenceFormat::hmetis; }
  return IncidenceFormat::coo;
}

/// @brief Reads a hypergraph with the reader that detectIncidenceFormat() picks. Exits with an error if the file cannot be opened.
template<typename ValueT, typename IndexT, typename OffsetT>
sygraph::formats::Incidence<ValueT, IndexT, OffsetT>
readIncidence(const std::string& path, const IncidenceOptions& opts, sygraph::graph::HypergraphProperties* properties = nullptr) {
  const auto format = detectIncidenceFormat(path, opts);
  std::ifstream file(path, format == IncidenceFormat::binary ? std::ios::in | std::ios::binary : std::ios::in);
  if (!file.is_open()) {
    std::cerr << "Error: could not open file " << path << std::endl;
    exit(1);
  }
  switch (format) {
    case IncidenceFormat::binary: return sygraph::io::incidence::fromBinary<ValueT, IndexT, OffsetT>(file, properties);
    case IncidenceFormat::matrix_market: return sygraph::io::incidence::fromMM<ValueT, IndexT, OffsetT>(file, properties);
    case IncidenceFormat::hmetis: return sygraph::io::incidence::fromHgr<ValueT, IndexT, OffsetT>(file, properties);
    default: return sygraph::io::incidence::fromCOO<ValueT, IndexT, OffsetT>(file, properties);
  }
}

template<typename T>
void printFrontier(T& f, std::string prefix = "") {
  using type_t = typename T::type_t;
  auto size = f.getBitmapSize() * f.getBitmapRange();
  std::cout << prefix;
  for (int i = size - 1; i >= 0; --i) { std::cout << (f.check(static_cast<type_t>(i)) ? "1" : "0"); }
  std::cout << " [" << f.getDeviceFrontier().get_data()[0] << "]" << std::endl;
  std::cout << std::endl;
}

inline size_t getRandomSource(size_t size) {
  std::random_device rd;
  std::mt19937 gen(rd());
  std::uniform_int_distribution<> dis(0, size - 1);
  return dis(gen);
}

/// @brief Wall-clock timer around an algorithm run.
///
/// start() and stop() wait for the queue, so the time covers all the device work submitted in between. print() writes
/// "Total Host Time: <ms> ms" with microsecond resolution; the scripts in benchmark/ parse this line.
class HostTimer {
public:
  void start(sycl::queue& q) {
    q.wait_and_throw();
    begin_ = clock::now();
  }

  void stop(sycl::queue& q) {
    q.wait_and_throw();
    end_ = clock::now();
  }

  double milliseconds() const { return std::chrono::duration<double, std::milli>(end_ - begin_).count(); }

  void print() const {
    std::ostringstream ms;
    ms << std::fixed << std::setprecision(3) << milliseconds();
    std::cout << "Total Host Time: " << ms.str() << " ms" << std::endl;
  }

private:
  using clock = std::chrono::steady_clock;
  clock::time_point begin_;
  clock::time_point end_;
};

template<typename GraphT>
void printGraphInfo(const GraphT& g) {
  std::cerr << "-----------------------------------" << std::endl;
  std::cerr << std::left;
  std::cerr << std::setw(17) << "Vertex count:" << std::setw(10) << g.getVertexCount() << std::endl;
  std::cerr << std::setw(17) << "Edge count:" << std::setw(10) << g.getEdgeCount() << std::endl;
  std::cerr << std::setw(17) << "Average degree:" << std::setw(10) << g.getEdgeCount() / g.getVertexCount() << std::endl;
  std::cerr << std::setw(17) << "Directed:" << std::setw(10) << (g.getProperties().directed ? "yes" : "no") << std::endl;
  std::cerr << "-----------------------------------" << std::endl;
}

inline void printDeviceInfo(sycl::queue& queue, std::string prefix = "") {
  std::string device_name = queue.get_device().get_info<sycl::info::device::name>();
  std::string device_backend = queue.get_device().get_platform().get_info<sycl::info::platform::name>();
  std::cerr << prefix << "Running on: " << "[" << device_backend << "] " << device_name << std::endl;
}

inline bool isConsoleOutput() { return static_cast<int>(isatty(STDOUT_FILENO) != 0) != 0; }

inline std::string successString() {
  if (!isConsoleOutput()) { return "Success"; }
  return "\033[1;32mSuccess\033[0m";
}

inline std::string failString() {
  if (!isConsoleOutput()) { return "Failed"; }
  return "\033[1;31mFailed\033[0m";
}

inline void printProfilingOutput(const RuntimeOptions& opts) {
  if (opts.profile_detailed) {
    sygraph::Profiler::print(true);
  } else if (opts.profile_summary) {
    sygraph::Profiler::print(false);
  }
  if (!opts.counters_path.empty()) {
    sygraph::Counters::writeJson(opts.counters_path);
    std::cerr << "[*] Counters written to " << opts.counters_path << std::endl;
  }
}

inline void clearProfilingOutput() {
  sygraph::Profiler::clear();
  sygraph::Counters::clear();
}
