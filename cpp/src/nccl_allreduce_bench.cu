#include <cuda_runtime.h>
#include <nccl.h>

#include <chrono>
#include <cstdlib>
#include <iostream>
#include <vector>

#define CUDA_CHECK(call)                                                         \
  do {                                                                           \
    cudaError_t err = call;                                                      \
    if (err != cudaSuccess) {                                                    \
      std::cerr << "CUDA error: " << cudaGetErrorString(err) << std::endl;       \
      std::exit(EXIT_FAILURE);                                                   \
    }                                                                            \
  } while (0)

#define NCCL_CHECK(call)                                                         \
  do {                                                                           \
    ncclResult_t err = call;                                                     \
    if (err != ncclSuccess) {                                                    \
      std::cerr << "NCCL error: " << ncclGetErrorString(err) << std::endl;       \
      std::exit(EXIT_FAILURE);                                                   \
    }                                                                            \
  } while (0)

int main() {
  int device_count = 0;
  CUDA_CHECK(cudaGetDeviceCount(&device_count));
  if (device_count < 2) {
    std::cerr << "Need at least 2 visible CUDA devices for NCCL all-reduce benchmark." << std::endl;
    return EXIT_FAILURE;
  }

  const size_t elements = 1 << 20;
  std::vector<float*> buffers(device_count, nullptr);
  std::vector<cudaStream_t> streams(device_count);
  std::vector<int> device_ids(device_count);
  for (int i = 0; i < device_count; ++i) {
    device_ids[i] = i;
    CUDA_CHECK(cudaSetDevice(i));
    CUDA_CHECK(cudaMalloc(&buffers[i], elements * sizeof(float)));
    CUDA_CHECK(cudaMemset(buffers[i], 0, elements * sizeof(float)));
    CUDA_CHECK(cudaStreamCreate(&streams[i]));
  }

  std::vector<ncclComm_t> comms(device_count);
  NCCL_CHECK(ncclCommInitAll(comms.data(), device_count, device_ids.data()));

  for (int warmup = 0; warmup < 5; ++warmup) {
    NCCL_CHECK(ncclGroupStart());
    for (int i = 0; i < device_count; ++i) {
      NCCL_CHECK(ncclAllReduce(
          buffers[i], buffers[i], elements, ncclFloat, ncclSum, comms[i], streams[i]));
    }
    NCCL_CHECK(ncclGroupEnd());
    for (int i = 0; i < device_count; ++i) {
      CUDA_CHECK(cudaStreamSynchronize(streams[i]));
    }
  }

  const int iterations = 20;
  auto start = std::chrono::high_resolution_clock::now();
  for (int iter = 0; iter < iterations; ++iter) {
    NCCL_CHECK(ncclGroupStart());
    for (int i = 0; i < device_count; ++i) {
      NCCL_CHECK(ncclAllReduce(
          buffers[i], buffers[i], elements, ncclFloat, ncclSum, comms[i], streams[i]));
    }
    NCCL_CHECK(ncclGroupEnd());
    for (int i = 0; i < device_count; ++i) {
      CUDA_CHECK(cudaStreamSynchronize(streams[i]));
    }
  }
  auto end = std::chrono::high_resolution_clock::now();
  double avg_ms = std::chrono::duration<double, std::milli>(end - start).count() / iterations;
  std::cout << "Average NCCL all-reduce latency over " << iterations << " iterations: "
            << avg_ms << " ms" << std::endl;

  for (int i = 0; i < device_count; ++i) {
    CUDA_CHECK(cudaSetDevice(i));
    CUDA_CHECK(cudaFree(buffers[i]));
    CUDA_CHECK(cudaStreamDestroy(streams[i]));
    NCCL_CHECK(ncclCommDestroy(comms[i]));
  }

  return 0;
}
