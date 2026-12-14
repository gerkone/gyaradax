find_package(Python3 REQUIRED COMPONENTS Interpreter)
execute_process(
    COMMAND "${Python3_EXECUTABLE}" -c
        "from pathlib import Path; import jaxlib; print(Path(jaxlib.__file__).parent / 'include')"
    OUTPUT_VARIABLE jax_include
    OUTPUT_STRIP_TRAILING_WHITESPACE
    COMMAND_ERROR_IS_FATAL ANY)
if(NOT EXISTS "${jax_include}/xla/ffi/api/ffi.h")
    message(FATAL_ERROR "Missing JAX FFI headers in ${jax_include} for ${Python3_EXECUTABLE}")
endif()

add_library(JAX::FFI INTERFACE IMPORTED)
target_include_directories(JAX::FFI INTERFACE "${jax_include}")
message(STATUS "JAX FFI headers: ${jax_include}")
