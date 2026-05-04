#pragma once

#include "config.hpp"
#include <algorithm>
#include <format>
#include <fstream>
#include <iostream>
#include <mpi.h>
#include <numeric>
#include <vector>

namespace clat {

std::vector<std::vector<std::pair<int, int>>> getMeshSchedule(int n) {
  int num_elements = (n % 2 == 0) ? n : n + 1;
  int num_rounds = num_elements - 1;
  int half = num_elements / 2;
  std::vector<int> nodes(num_elements);
  std::iota(nodes.begin(), nodes.end(), 0);

  std::vector<std::vector<std::pair<int, int>>> schedule;
  for (int round = 0; round < num_rounds; ++round) {
    std::vector<std::pair<int, int>> current_round;
    for (int i = 0; i < half; ++i) {
      int a = nodes[i];
      int b = nodes[num_elements - 1 - i];
      if (a < n && b < n)
        current_round.push_back({a, b});
    }
    schedule.push_back(current_round);
    std::rotate(nodes.begin() + 1, nodes.end() - 1, nodes.end());
  }
  return schedule;
}

json RingLatency(MPI_Comm comm, Config &config) {
  int rank, size;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &size);

  if (size < 2)
    return {};

  int ping_to = (rank + 1) % size;
  int ping_from = (rank - 1 + size) % size;
  int pong_to = ping_from;
  int pong_from = ping_to;

  MPI_Barrier(comm);
  double start_time = MPI_Wtime();
  for (int i = 0; i < config.iterations; i++) {
    MPI_Sendrecv(config.msg.data, config.msg.count, config.msg.type, ping_to,
                 0, config.msg.data, config.msg.count, config.msg.type,
                 ping_from, 0, comm, MPI_STATUS_IGNORE);
    MPI_Sendrecv(config.msg.data, config.msg.count, config.msg.type, pong_to,
                 0, config.msg.data, config.msg.count, config.msg.type,
                 pong_from, 0, comm, MPI_STATUS_IGNORE);
  }
  double end_time = MPI_Wtime();
  double duration = end_time - start_time;

  double sum_t;
  MPI_Reduce(&duration, &sum_t, 1, MPI_DOUBLE, MPI_SUM, 0, comm);

  json result;
  if (rank == 0) {
    double avg_t = sum_t / size;
    double latency_us = (avg_t / config.iterations) * 1e6;
    std::cout << std::format("├{:─^45}┤\n", " Ring Latency ");
    std::cout << std::format("│ {:<25} : {:>12.2f} µs │\n", "RTT",
                             latency_us);
    result["rtt_us"] = latency_us;
  }
  return result;
}

json MeshLatency(MPI_Comm comm, Config &config) {
  int rank, size;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &size);

  if (size < 2)
    return {};

  auto schedule = getMeshSchedule(size);
  std::vector<double> time_to(size, 0.0);

  for (auto &round : schedule) {
    int partner = -1;
    for (const auto &[a, b] : round) {
      if (rank == a)
        partner = b;
      if (rank == b)
        partner = a;
    }
    MPI_Barrier(comm);
    if (partner != -1) {
      double start_time = MPI_Wtime();
      for (int i = 0; i < config.iterations; ++i) {
        MPI_Sendrecv(config.msg.data, config.msg.count, config.msg.type,
                     partner, 0, config.msg.data, config.msg.count,
                     config.msg.type, partner, 0, comm, MPI_STATUS_IGNORE);
        MPI_Sendrecv(config.msg.data, config.msg.count, config.msg.type,
                     partner, 1, config.msg.data, config.msg.count,
                     config.msg.type, partner, 1, comm, MPI_STATUS_IGNORE);
      }
      double end_time = MPI_Wtime();
      time_to[partner] = ((end_time - start_time) / config.iterations) * 1e6;
    }
    MPI_Barrier(comm);
  }

  std::vector<double> full_matrix;
  if (rank == 0)
    full_matrix.resize(size * size);
  MPI_Gather(time_to.data(), size, MPI_DOUBLE, full_matrix.data(), size,
             MPI_DOUBLE, 0, comm);

  json result;
  if (rank == 0) {
    std::cout << std::format("├{:─^45}┤\n", " Pingpong Latency ");
    for (int j = 0; j < size; ++j)
      std::cout << std::format("{:<3}", j);
    std::cout << "\n";

    std::vector<std::vector<double>> matrix(size, std::vector<double>(size));
    for (int i = 0; i < size; ++i) {
      std::cout << std::format("│{:<3} ", i);
      for (int j = 0; j < size; ++j) {
        double val = full_matrix[i * size + j];
        matrix[i][j] = val;
        if (i == j)
          std::cout << "    -    ";
        else
          std::cout << std::format(" {:>7.2f} ", val);
      }
      std::cout << "│\n";
    }
    result["latency_matrix_us"] = matrix;
  }
  return result;
}

json StarLatency(MPI_Comm comm, Config &config) {
  int rank, size;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &size);

  if (size < 2)
    return {};

  MPI_Aint lb, extent;
  MPI_Type_get_extent(config.msg.type, &lb, &extent);
  std::vector<char> recv_buffer(extent * config.msg.count * size);

  double my_duration = 0.0;

  for (int host = 0; host < size; host++) {
    MPI_Barrier(comm);
    double start_time = MPI_Wtime();
    for (int i = 0; i < config.iterations; i++) {
      MPI_Bcast(config.msg.data, config.msg.count, config.msg.type, host,
                comm);
      MPI_Gather(config.msg.data, config.msg.count, config.msg.type,
                 recv_buffer.data(), config.msg.count, config.msg.type, host,
                 comm);
      MPI_Barrier(comm);
    }
    double end_time = MPI_Wtime();
    if (rank == host)
      my_duration = ((end_time - start_time) / config.iterations) * 1e6;
  }

  std::vector<double> all_durations;
  if (rank == 0)
    all_durations.resize(size);
  MPI_Gather(&my_duration, 1, MPI_DOUBLE, all_durations.data(), 1, MPI_DOUBLE,
             0, comm);

  json result;
  if (rank == 0) {
    std::cout << std::format("├{:─^45}┤\n", " Star Latency ");
    for (int i = 0; i < size; i++)
      std::cout << std::format("│ {:<25} : {:>12.2f} µs │\n",
                               std::format("Root {}", i), all_durations[i]);
    result["root_latency_us"] = all_durations;
  }
  return result;
}

json TreeLatency(MPI_Comm comm, Config &config) {
  int rank, size;
  MPI_Comm_rank(comm, &rank);
  MPI_Comm_size(comm, &size);

  if (size < 2)
    return {};

  int left_child = 2 * rank + 1;
  int right_child = 2 * rank + 2;
  int parent = (rank - 1) / 2;

  MPI_Barrier(comm);
  double start_time = MPI_Wtime();
  for (int i = 0; i < config.iterations; i++) {
    // PING down
    if (rank != 0)
      MPI_Recv(config.msg.data, config.msg.count, config.msg.type, parent, 0,
               comm, MPI_STATUS_IGNORE);
    if (left_child < size)
      MPI_Send(config.msg.data, config.msg.count, config.msg.type, left_child,
               0, comm);
    if (right_child < size)
      MPI_Send(config.msg.data, config.msg.count, config.msg.type, right_child,
               0, comm);

    // PONG up
    if (left_child < size)
      MPI_Recv(config.msg.data, config.msg.count, config.msg.type, left_child,
               1, comm, MPI_STATUS_IGNORE);
    if (right_child < size)
      MPI_Recv(config.msg.data, config.msg.count, config.msg.type, right_child,
               1, comm, MPI_STATUS_IGNORE);
    if (rank != 0)
      MPI_Send(config.msg.data, config.msg.count, config.msg.type, parent, 1,
               comm);
  }
  double end_time = MPI_Wtime();

  json result;
  if (rank == 0) {
    double avg_lat = ((end_time - start_time) / config.iterations) * 1e6;
    std::cout << std::format("├{:─^45}┤\n", " Tree Latency ");
    std::cout << std::format("│ {:<25} : {:>12.2f} µs │\n", "RTT", avg_lat);
    result["rtt_us"] = avg_lat;
  }
  return result;
}

} // namespace clat
