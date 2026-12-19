cmake_minimum_required(VERSION 3.26)
project(gyaradax_cuda LANGUAGES CUDA CXX)

include(cmake/CudaDefaults.cmake)
include(CTest)
option(BUILD_CUDA_BACKEND "Build the JAX FFI shared library" ON)

add_library(gyaradax_stencil INTERFACE)
target_compile_features(gyaradax_stencil INTERFACE cxx_std_20 cuda_std_20)
target_include_directories(gyaradax_stencil INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/include")

if(BUILD_TESTING)
    add_subdirectory(tests)
endif()
if(NOT BUILD_CUDA_BACKEND)
    return()
endif()

find_package(CUDAToolkit REQUIRED)
include(cmake/JaxFFI.cmake)
include(cmake/CufftCallbacks.cmake)
include(cmake/CufftDx.cmake)

add_library(gyaradax_cuda SHARED
    kernels/bracket_plane.cu
    kernels/cufft_graph_bracket_fp64.cu
    kernels/cufft_graph_bracket_true_fp32.cu
    lto_callbacks/bracket_v5_lto_fatbins.cu
    kernels/plan.cu
    kernels/linear_rhs_fused.cu
    kernels/linear_rhs_es.cu
    kernels/sbp_volume.cu
    kernels/sbp_upwind.cu
    kernels/sbp_faces.cu
    kernels/sbp_fields.cu
    kernels/sbp_landau.cu
    kernels/collision_rhs.cu
    kernels/field_moments.cu)
set_property(TARGET gyaradax_cuda PROPERTY CUDA_ARCHITECTURES "${GPU_ARCHITECTURES}")
message(STATUS "CUDA architectures: ${GPU_ARCHITECTURES}")
target_compile_options(gyaradax_cuda PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-Xptxas=-v>)
target_link_libraries(gyaradax_cuda PRIVATE
    gyaradax_stencil JAX::FFI CUDA::cufft CUDA::cudart CUDA::nvJitLink)

add_cufft_callbacks(gyaradax_cuda)
add_cufftdx_bracket(gyaradax_cuda)
include(cmake/Selective.cmake)

# The Python backend loads the library alongside this file by default.
if(CMAKE_INSTALL_PREFIX_INITIALIZED_TO_DEFAULT)
    set(CMAKE_INSTALL_PREFIX "${CMAKE_CURRENT_SOURCE_DIR}" CACHE PATH "Install directory" FORCE)
endif()
install(TARGETS gyaradax_cuda LIBRARY DESTINATION . COMPONENT runtime)

if(BUILD_TESTING)
    find_package(Threads REQUIRED)
    add_executable(stencil_plans tests/plans.cu)
    target_link_libraries(stencil_plans PRIVATE gyaradax_stencil JAX::FFI Threads::Threads)
    set_property(TARGET stencil_plans PROPERTY CUDA_ARCHITECTURES "${GPU_ARCHITECTURES}")
    add_test(NAME stencil_plans COMMAND stencil_plans)
    add_test(NAME stencil_codegen_parser
        COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_compare_codegen.py")
    get_filename_component(compiler_bin "${CMAKE_CUDA_COMPILER}" DIRECTORY)
    set(sweeps sbp_upwind_project)
    if(NOT "es" IN_LIST SELECTIVE_STENCILS)
        list(APPEND sweeps linear_rhs_es_kernel)
    endif()
    if(NOT "sbp" IN_LIST SELECTIVE_STENCILS)
        list(APPEND sweeps sbp_volume)
    endif()
    foreach(sweep IN LISTS sweeps)
        add_test(NAME ${sweep}_spills
            COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/tests/compare_codegen.py"
                    --check-spills --kernel "${sweep}" "$<TARGET_FILE:gyaradax_cuda>")
        set_tests_properties(${sweep}_spills PROPERTIES ENVIRONMENT_MODIFICATION
            "PATH=path_list_prepend:${CUDAToolkit_BIN_DIR};PATH=path_list_prepend:${compiler_bin}")
    endforeach()
endif()
