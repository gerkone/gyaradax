#include "../kernels/layout.cuh"
#include <array>
#include <thread>

using namespace stencil;

int main() {
    double2 a[]{{}, {3, 0}}, b[]{{}, {5, 0}}, shared{7, 0}, out[2]{};
    int64_t dims[] = {2};
    XLA_FFI_Buffer src{XLA_FFI_Buffer_STRUCT_SIZE, nullptr, XLA_FFI_DataType_C128, a, 1, dims};
    XLA_FFI_Buffer scalar{XLA_FFI_Buffer_STRUCT_SIZE, nullptr, XLA_FFI_DataType_C128, &shared, 0, nullptr};
    XLA_FFI_Buffer dst{XLA_FFI_Buffer_STRUCT_SIZE, nullptr, XLA_FFI_DataType_C128, out, 1, dims};
    XLA_FFI_ArgType inputs[]{XLA_FFI_ArgType_BUFFER, XLA_FFI_ArgType_BUFFER};
    XLA_FFI_RetType outputs[]{XLA_FFI_RetType_BUFFER};
    void* in[]{&src, &scalar};
    void* result[]{&dst};
    XLA_FFI_Args args{XLA_FFI_Args_STRUCT_SIZE, nullptr, 2, inputs, in};
    XLA_FFI_Rets rets{XLA_FFI_Rets_STRUCT_SIZE, nullptr, 1, outputs, result};
    Buffers frame{ffi::RemainingArgs(&args, 0), ffi::RemainingRets(&rets, 0)};
    XLA_FFI_Attrs attrs{};
    Layout invalid{frame.args, frame.rets, ffi::Dictionary(&attrs)};
    invalid.set_batch(3);
    if (invalid.valid) return 7;
    CallSite plans;
    auto failure = plans.initialize(0, [](Submit&) { return ffi::Error::InvalidArgument("bad shape"); });
    if (failure.success() || plans.find(0)) return 1;

    std::array<std::atomic<int>, 2> builds{};
    std::atomic<bool> failed{false};
    auto initialize_device = [&](int device) {
        auto error = plans.initialize(device, [&](Submit& submit) {
            ++builds[device];
            Layout layout{frame.args, frame.rets, ffi::Dictionary(&attrs)};
            layout.set_batch(1);
            auto input = layout.input<double2>(), common = layout.input<double2>();
            auto output = layout.output();
            if (!layout.complete() || layout.batch != 2 || common.stride != 0 ||
                input.stride != 1 || output.stride != 1)
                return ffi::Error::Internal("incorrect vmap layout");
            submit = [=](cudaStream_t, Buffers b) {
                output(b, 1)->x = input(b, 1)->x + common(b, 1)->x + device;
                return cudaSuccess;
            };
            return ffi::Error::Success();
        });
        if (error.failure() || !plans.find(device)) failed = true;
    };
    std::array<std::thread, 8> workers;
    for (size_t i = 0; i < workers.size(); ++i)
        workers[i] = std::thread(initialize_device, i % builds.size());
    for (auto& worker : workers) worker.join();
    if (failed || builds[0] != 1 || builds[1] != 1 || plans.find(2)) return 2;

    if ((*plans.find(0))(nullptr, frame) != cudaSuccess || out[1].x != 10) return 3;
    src.data = b;
    dst.data = a;
    if ((*plans.find(0))(nullptr, frame) != cudaSuccess || a[1].x != 12 || out[1].x != 10) return 4;
    if ((*plans.find(1))(nullptr, frame) != cudaSuccess || a[1].x != 13) return 5;
    CallSite other_call;
    if (other_call.find(0)) return 6;
}
