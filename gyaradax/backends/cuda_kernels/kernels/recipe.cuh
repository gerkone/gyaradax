#pragma once

#include "plan.cuh"
#include <gyaradax/types/physics.cuh>

namespace stencil {

#ifdef GYX_SELECTIVE
cudaError_t resolve_kernel(std::string recipe, cudaKernel_t& kernel);
#endif

template <template <auto...> class Family, auto... Options, class PlanLaunch, class Bind>
static cudaError_t prepare_recipe(Submit& submit, PlanLaunch launch, Family<Options...>, Bind bind,
                                  int64_t batch = 1) {
    using Recipe = Family<Options...>;
    using Arg = typename Recipe::Argument;
    static_assert(std::is_invocable_r_v<Arg, Bind, Buffers> ||
                  std::is_invocable_r_v<Arg, Bind, Buffers, int64_t>);
#ifdef GYX_SELECTIVE
    std::string key = Recipe::name;
    key += '<';
    ((key += std::to_string(Options) + ","), ...);
    key.back() = '>';
    cudaKernel_t kernel;
    auto status = resolve_kernel(key, kernel);
    if (status != cudaSuccess) return status;
#else
    auto kernel = Recipe::kernel();
#endif
    if constexpr (std::is_same_v<PlanLaunch, Launch>) {
        return prepare(submit, launch, kernel, bind, batch);
    } else {
        cudaFuncAttributes attr{};
        auto result = cudaFuncGetAttributes(&attr, kernel);
        if (result != cudaSuccess) return result;
        Launch plan = launch(attr.maxThreadsPerBlock);
        if (!plan.block.x) return cudaErrorInvalidConfiguration;
        return prepare(submit, plan, kernel, bind, batch);
    }
}

} // namespace stencil
