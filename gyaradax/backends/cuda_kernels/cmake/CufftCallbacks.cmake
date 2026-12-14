set(LTO_ARCHITECTURES "80;90;100" CACHE STRING
    "Compute capabilities for the cuFFT LTO callbacks")

function(add_cufft_callbacks target)
    find_program(bin2c NAMES bin2c HINTS "${CUDAToolkit_BIN_DIR}" REQUIRED)
    set(flags)
    foreach(arch IN LISTS LTO_ARCHITECTURES)
        list(APPEND flags --generate-code "arch=compute_${arch},code=lto_${arch}")
    endforeach()

    target_include_directories(${target} PRIVATE lto_callbacks "${CMAKE_CURRENT_BINARY_DIR}")
    foreach(name IN ITEMS bracket_v5_z2z_load_cb bracket_v5_d2z_load_cb bracket_v5_store_cb)
        set(source "${CMAKE_CURRENT_SOURCE_DIR}/lto_callbacks/${name}.cu")
        set(fatbin "${CMAKE_CURRENT_BINARY_DIR}/${name}.fatbin")
        set(header "${CMAKE_CURRENT_BINARY_DIR}/${name}_fatbin.h")
        # NVCC tracks the headers actually read by each callback, including nested includes.
        add_custom_command(
            OUTPUT "${header}"
            BYPRODUCTS "${fatbin}"
            DEPENDS "${source}" "${bin2c}"
            WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
            DEPFILE "${fatbin}.d"
            COMMAND "${CMAKE_CUDA_COMPILER}" ${flags} --ptxas-options=-v -dc -fatbin
                    -MD -MF "${fatbin}.d" -MT "${header}" "${source}" -o "${fatbin}"
            COMMAND "${bin2c}" --name "${name}_fatbin" --type longlong "${fatbin}" > "${header}"
            VERBATIM)
        target_sources(${target} PRIVATE "${header}")
    endforeach()
endfunction()
