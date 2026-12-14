cmake_minimum_required(VERSION 3.26)
project(gyaradax_cuda_experiments LANGUAGES CUDA CXX)

include(../../gyaradax/backends/cuda_kernels/cmake/CudaDefaults.cmake)
find_package(CUDAToolkit REQUIRED)

# Only active experiments belong in kernels/. Adding a file here opts it in.
file(GLOB experiment_kernels CONFIGURE_DEPENDS kernels/*.cu)
add_library(gyaradax_cuda_experiments SHARED ${experiment_kernels})
set_property(TARGET gyaradax_cuda_experiments PROPERTY CUDA_ARCHITECTURES "${GPU_ARCHITECTURES}")
target_compile_features(gyaradax_cuda_experiments PRIVATE cxx_std_20 cuda_std_20)
target_link_libraries(gyaradax_cuda_experiments PRIVATE CUDA::cudart)
