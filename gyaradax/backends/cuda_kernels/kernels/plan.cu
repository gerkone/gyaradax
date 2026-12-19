#include "plan.cuh"

namespace stencil {
ffi::TypeId CallSite::id{};

ffi::ErrorOr<std::unique_ptr<CallSite>> instantiate(ffi::Dictionary) {
    return std::make_unique<CallSite>();
}

ffi::Error execute(CallSite* plans, int32_t device, cudaStream_t stream, ffi::RemainingArgs args,
                   ffi::RemainingRets rets, ffi::Dictionary) {
    const auto* submit = plans->find(device);
    if (!submit) return ffi::Error::Internal("stencil launch was not initialized on this device");
    return launch_status((*submit)(stream, {args, rets}));
}
} // namespace stencil

extern "C" XLA_FFI_TypeId* gyaradax_plan_id() { return &stencil::CallSite::id; }
extern "C" const XLA_FFI_TypeInfo* gyaradax_plan_info() {
    static constexpr auto info = xla::ffi::MakeTypeInfo<stencil::CallSite>();
    return &info;
}

using namespace stencil;
XLA_FFI_DEFINE_HANDLER_SYMBOL(gyaradax_plan_instantiate, instantiate,
    ffi::Ffi::BindInstantiate().Attrs<ffi::Dictionary>());
XLA_FFI_DEFINE_HANDLER_SYMBOL(gyaradax_plan_execute, execute,
    ffi::Ffi::Bind().Ctx<ffi::State<CallSite>>().Ctx<ffi::DeviceOrdinal>()
        .Ctx<ffi::PlatformStream<cudaStream_t>>().RemainingArgs().RemainingRets().Attrs<ffi::Dictionary>(),
    {ffi::Traits::kCmdBufferCompatible});
