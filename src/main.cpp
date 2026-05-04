#include "config.hpp"
#include "topology.hpp"
#include <CLI/CLI.hpp>
#include <format>
#include <fstream>
#include <iostream>
#include <mpi.h>

int main(int argc, char **argv) {

  MPI_Init(&argc, &argv);
  CLI::App app("CLAT : Cluster Latency Assessment Tool");

  std::string config_file;
  std::string output_file;

  app.add_option("-c,--Config", config_file, "Path to the configuration.json")
      ->required()
      ->check(CLI::ExistingFile);

  app.add_option("-o,--output", output_file, "Output file path (JSON format)")
      ->default_val("results.json");

  try {
    app.parse(argc, argv);
  } catch (const CLI::ParseError &e) {
    MPI_Finalize();
    return app.exit(e);
  }

  Config config(config_file);

  int rank, size;
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &size);

  if (rank == 0) {
    std::cout << std::format("\n┌{:─^45}┐\n", " MPI BENCHMARK ");
    std::cout << std::format("│ {:<25} : {:>15} │\n", "Processes", size);
    std::cout << std::format("│ {:<25} : {:>15} │\n", "Iterations",
                             config.iterations);
    std::cout << std::format("└{:─^45}┘\n", "");
  }

  json results;
  results["metadata"]["processes"] = size;
  results["metadata"]["iterations"] = config.iterations;

  results["ring"] = clat::RingLatency(MPI_COMM_WORLD, config);
  results["mesh"] = clat::MeshLatency(MPI_COMM_WORLD, config);
  results["star"] = clat::StarLatency(MPI_COMM_WORLD, config);
  results["tree"] = clat::TreeLatency(MPI_COMM_WORLD, config);

  if (rank == 0) {
    std::cout << std::format("└{:─^45}┘\n\n", "");
    std::ofstream out(output_file);
    out << results.dump(2) << "\n";
    std::cout << std::format("Results written to {}\n", output_file);
  }

  MPI_Finalize();
  return 0;
}
