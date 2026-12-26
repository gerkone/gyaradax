#pragma once

#include <gyaradax/types/views.cuh>

namespace stencil {

// Copies from global to shared memory that skip registers. Each thread waits for its own.
struct async_copy {
    // Writes zero when the source is absent. Only 16-byte copies can skip L1.
    template <class T>
    __device__ __forceinline__ static void issue(T& slot, const T* source, bool present) {
        static_assert(sizeof(T) == 16 || sizeof(T) == 8);
        auto target = static_cast<unsigned>(__cvta_generic_to_shared(&slot));
        if constexpr (sizeof(T) == 16)
            asm volatile("{ .reg .pred absent; setp.eq.s32 absent, %2, 0;\n"
                         "cp.async.cg.shared.global [%0], [%1], 16, absent; }"
                         :: "r"(target), "l"(source), "r"(int(present)) : "memory");
        else
            asm volatile("{ .reg .pred absent; setp.eq.s32 absent, %2, 0;\n"
                         "cp.async.ca.shared.global [%0], [%1], 8, absent; }"
                         :: "r"(target), "l"(source), "r"(int(present)) : "memory");
    }

    __device__ __forceinline__ static void commit() {
        asm volatile("cp.async.commit_group;" ::: "memory");
    }

    // at most Pending of the latest groups can still be in flight afterwards
    template <int Pending>
    __device__ __forceinline__ static void wait() {
        asm volatile("cp.async.wait_group %0;" :: "n"(Pending) : "memory");
    }
};

} // namespace stencil
