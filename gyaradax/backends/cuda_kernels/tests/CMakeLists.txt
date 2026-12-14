add_executable(stencil_contracts contracts.cu)
target_link_libraries(stencil_contracts PRIVATE gyaradax_stencil)
# A standalone host check can use the compiler default on a machine without a GPU.
if(BUILD_CUDA_BACKEND OR NOT GPU_ARCHITECTURES STREQUAL "native")
    set_property(TARGET stencil_contracts PROPERTY CUDA_ARCHITECTURES "${GPU_ARCHITECTURES}")
endif()
add_test(NAME stencil_contracts COMMAND stencil_contracts)
