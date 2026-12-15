set(CUFFTDX_INCLUDE_DIR "" CACHE PATH "cuFFTDx headers (empty to detect with Python)")
set(BRACKET_V6_NKY_MAX 192 CACHE STRING "Largest nky used to generate v6 row FFT lengths")

function(add_cufftdx_bracket target)
    set(headers "${CUFFTDX_INCLUDE_DIR}")
    if(NOT headers)
        execute_process(
            COMMAND "${Python3_EXECUTABLE}" -c
                "from pathlib import Path; import nvidia.mathdx as dx; print(Path(next(iter(dx.__path__))) / 'include')"
            OUTPUT_VARIABLE headers
            OUTPUT_STRIP_TRAILING_WHITESPACE
            ERROR_QUIET)
        if(NOT EXISTS "${headers}/cufftdx.hpp")
            message(STATUS "cuFFTDx unavailable, building the v5 and plane brackets only")
            return()
        endif()
    elseif(NOT EXISTS "${headers}/cufftdx.hpp")
        message(FATAL_ERROR "CUFFTDX_INCLUDE_DIR must contain cufftdx.hpp (got '${headers}')")
    endif()

    # cuFFTDx uses 900 for SM 90 and 1030 for SM 103. Use the same devices
    # CMake detected for 'native', including any CUDA_VISIBLE_DEVICES filter.
    get_target_property(architectures ${target} CUDA_ARCHITECTURES)
    if(architectures STREQUAL "native")
        set(architectures "${CMAKE_CUDA_ARCHITECTURES_NATIVE}")
    endif()
    set(sms)
    foreach(arch IN LISTS architectures)
        if(NOT arch MATCHES "^([0-9]+)(-real|-virtual)?$")
            message(FATAL_ERROR "Cannot resolve '${arch}' for cuFFTDx. Set GPU_ARCHITECTURES explicitly.")
        endif()
        list(APPEND sms "${CMAKE_MATCH_1}0")
    endforeach()
    if(NOT sms)
        message(FATAL_ERROR "No native GPU detected. Set GPU_ARCHITECTURES explicitly.")
    endif()
    list(REMOVE_DUPLICATES sms)
    list(JOIN sms ", " sm_list)

    if(NOT BRACKET_V6_NKY_MAX MATCHES "^[1-9][0-9]*$")
        message(FATAL_ERROR "BRACKET_V6_NKY_MAX must be a positive integer")
    endif()
    set(generator "${CMAKE_CURRENT_FUNCTION_LIST_DIR}/fft_sizes.py")
    set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
        "${generator}" "${CMAKE_CURRENT_SOURCE_DIR}/../../operators/precompute.py")
    execute_process(
        COMMAND "${Python3_EXECUTABLE}" "${generator}" "${BRACKET_V6_NKY_MAX}"
        OUTPUT_VARIABLE sizes
        OUTPUT_STRIP_TRAILING_WHITESPACE
        COMMAND_ERROR_IS_FATAL ANY)

    # A generated header keeps commas in template argument lists out of NVCC -D flags.
    file(CONFIGURE OUTPUT "${CMAKE_CURRENT_BINARY_DIR}/gyx_dx_config.h"
        CONTENT "#define GYX_DX_ARCHS ${sm_list}\n#define GYX_DX_SIZES ${sizes}\n")
    target_sources(${target} PRIVATE kernels/cufft_bracket_v6.cu)
    set_source_files_properties(kernels/cufft_bracket_v6.cu PROPERTIES
        COMPILE_OPTIONS "--threads=0"
        INCLUDE_DIRECTORIES "${headers};${headers}/../external/cutlass/include")
    message(STATUS "cuFFTDx: ${headers} (SM ${sm_list}, nky <= ${BRACKET_V6_NKY_MAX})")
    message(STATUS "v6 row FFT candidates: ${sizes}")
endfunction()
