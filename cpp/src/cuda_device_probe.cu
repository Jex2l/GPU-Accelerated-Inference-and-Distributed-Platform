#include <cuda_runtime.h>

#include <cstdlib>
#include <iostream>

#define CUDA_CHECK(call)                                                         \
  do {                                                                           \
    cudaError_t err = call;                                                      \
    if (err != cudaSuccess) {                                                    \
      std::cerr << "CUDA error: " << cudaGetErrorString(err) << std::endl;       \
      std::exit(EXIT_FAILURE);                                                   \
    }                                                                            \
  } while (0)

int main() {
  int device_count = 0;
  CUDA_CHECK(cudaGetDeviceCount(&device_count));
  std::cout << "Visible CUDA devices: " << device_count << std::endl;
  for (int i = 0; i < device_count; ++i) {
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, i));
    std::cout << "Device " << i << ": " << prop.name
              << " | compute capability " << prop.major << "." << prop.minor
              << " | totalGlobalMem=" << (prop.totalGlobalMem / (1024 * 1024)) << " MiB"
              << " | multiProcessorCount=" << prop.multiProcessorCount
              << std::endl;
  }
  return 0;
}
