#pragma once

#include "config.hpp"
#include <mpi.h>
#include <vector>

namespace clat {

json BcastLatency(MPI_Comm comm, Config &config) {
  int rank, size;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &size);

  std::vector<double> duration(size, 0.0);

  for (int host = 0; host < size; host++) {
    MPI_Barrier(comm);
    double start_time = MPI_Wtime();
    for (int i = 0; i < config.iterations; i++) {
      MPI_Bcast(config.msg.data, config.msg.count, config.msg.type, host,
                comm);
    }
    double end_time = MPI_Wtime();
    if (rank == host)
      duration[host] = ((end_time - start_time) / config.iterations) * 1e6;
  }

  double my_duration = duration[rank];
  std::vector<double> all_durations;
  if (rank == 0)
    all_durations.resize(size);
  MPI_Gather(&my_duration, 1, MPI_DOUBLE, all_durations.data(), 1, MPI_DOUBLE,
             0, comm);

  json result;
  if (rank == 0)
    result["root_latency_us"] = all_durations;
  return result;
}

json ScatterLatency(MPI_Comm comm, Config &config) {
  int rank, size;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &size);

  MPI_Aint lb, extent;
  MPI_Type_get_extent(config.msg.type, &lb, &extent);
  std::vector<char> scatter_buf(extent * config.msg.count * size);

  std::vector<double> duration(size, 0.0);

  for (int host = 0; host < size; host++) {
    MPI_Barrier(comm);
    double start_time = MPI_Wtime();
    for (int i = 0; i < config.iterations; i++) {
      MPI_Scatter(scatter_buf.data(), config.msg.count, config.msg.type,
                  config.msg.data, config.msg.count, config.msg.type, host,
                  comm);
    }
    double end_time = MPI_Wtime();
    if (rank == host)
      duration[host] = ((end_time - start_time) / config.iterations) * 1e6;
  }

  double my_duration = duration[rank];
  std::vector<double> all_durations;
  if (rank == 0)
    all_durations.resize(size);
  MPI_Gather(&my_duration, 1, MPI_DOUBLE, all_durations.data(), 1, MPI_DOUBLE,
             0, comm);

  json result;
  if (rank == 0)
    result["root_latency_us"] = all_durations;
  return result;
}

json GatherLatency(MPI_Comm comm, Config &config) {
  int rank, size;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &size);

  MPI_Aint lb, extent;
  MPI_Type_get_extent(config.msg.type, &lb, &extent);
  std::vector<char> gather_buf(extent * config.msg.count * size);

  std::vector<double> duration(size, 0.0);

  for (int host = 0; host < size; host++) {
    MPI_Barrier(comm);
    double start_time = MPI_Wtime();
    for (int i = 0; i < config.iterations; i++) {
      MPI_Gather(config.msg.data, config.msg.count, config.msg.type,
                 gather_buf.data(), config.msg.count, config.msg.type, host,
                 comm);
    }
    double end_time = MPI_Wtime();
    if (rank == host)
      duration[host] = ((end_time - start_time) / config.iterations) * 1e6;
  }

  double my_duration = duration[rank];
  std::vector<double> all_durations;
  if (rank == 0)
    all_durations.resize(size);
  MPI_Gather(&my_duration, 1, MPI_DOUBLE, all_durations.data(), 1, MPI_DOUBLE,
             0, comm);

  json result;
  if (rank == 0)
    result["root_latency_us"] = all_durations;
  return result;
}

json AllGatherLatency(MPI_Comm comm, Config &config) {
  int rank, size;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &size);

  MPI_Aint lb, extent;
  MPI_Type_get_extent(config.msg.type, &lb, &extent);
  std::vector<char> gather_buf(extent * config.msg.count * size);

  MPI_Barrier(comm);
  double start_time = MPI_Wtime();
  for (int i = 0; i < config.iterations; i++) {
    MPI_Allgather(config.msg.data, config.msg.count, config.msg.type,
                  gather_buf.data(), config.msg.count, config.msg.type, comm);
  }
  double end_time = MPI_Wtime();

  double duration = ((end_time - start_time) / config.iterations) * 1e6;
  double max_duration;
  MPI_Reduce(&duration, &max_duration, 1, MPI_DOUBLE, MPI_MAX, 0, comm);

  json result;
  if (rank == 0)
    result["latency_us"] = max_duration;
  return result;
}

} // namespace clat
