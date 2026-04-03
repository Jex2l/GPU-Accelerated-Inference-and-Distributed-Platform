cmake_minimum_required(VERSION 3.21)
project(mlsys_opt_cpp LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

find_package(CUDAToolkit REQUIRED)

add_executable(cuda_device_probe src/cuda_device_probe.cu)
target_link_libraries(cuda_device_probe PRIVATE CUDA::cudart)

find_path(NCCL_INCLUDE_DIR nccl.h)
find_library(NCCL_LIBRARY nccl)

if (NCCL_INCLUDE_DIR AND NCCL_LIBRARY)
  add_executable(nccl_allreduce_bench src/nccl_allreduce_bench.cu)
  target_include_directories(nccl_allreduce_bench PRIVATE ${NCCL_INCLUDE_DIR})
  target_link_libraries(nccl_allreduce_bench PRIVATE CUDA::cudart ${NCCL_LIBRARY})
else()
  message(WARNING "NCCL headers or library not found; nccl_allreduce_bench target will not be built.")
endif()
