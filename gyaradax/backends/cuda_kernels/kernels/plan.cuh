#pragma once

#include "stencil_ffi.cuh"
#include <gyaradax/execution/launch.cuh>
#include <atomic>
#include <functional>
#include <memory>
#include <mutex>

namespace stencil {

struct Buffers {
    ffi::RemainingArgs args;
    ffi::RemainingRets rets;

    template <class T>
    const T* input(size_t slot) const {
        return static_cast<const T*>(args.get<ffi::AnyBuffer>(slot)->untyped_data());
    }

    template <class T>
    T* output(size_t slot) const {
        return static_cast<T*>((*rets.get<ffi::AnyBuffer>(slot))->untyped_data());
    }
};

using Submit = std::function<cudaError_t(cudaStream_t, Buffers)>;

class CallSite {
    struct Entry {
        int device;
        Submit submit;
        Entry* next;
    };
    std::mutex mutex;
    std::atomic<Entry*> head{nullptr};

public:
    static ffi::TypeId id;

    ~CallSite() {
        auto p = head.load();
        while (p) {
            auto next = p->next;
            delete p;
            p = next;
        }
    }

    const Submit* find(int device) const {
        for (auto p = head.load(std::memory_order_acquire); p; p = p->next)
            if (p->device == device) return &p->submit;
        return nullptr;
    }

    template <class Build>
    ffi::Error initialize(int device, Build build) {
        if (find(device)) return ffi::Error::Success();
        std::lock_guard lock(mutex);
        if (find(device)) return ffi::Error::Success();
        Submit submit;
        auto error = build(submit);
        if (error.failure()) return error;
        if (!submit) return ffi::Error::Internal("missing stencil launch");
        head.store(new Entry{device, std::move(submit), head.load()}, std::memory_order_release);
        return ffi::Error::Success();
    }
};

template <auto Build>
ffi::Error initialize(CallSite* plans, int32_t device, ffi::RemainingArgs args,
                      ffi::RemainingRets rets, ffi::Dictionary attrs) {
    return plans->initialize(device, [&](Submit& submit) {
        return Build(submit, args, rets, attrs);
    });
}

inline auto bind_initialize() {
    return ffi::Ffi::BindInitialize().Ctx<ffi::State<CallSite>>().Ctx<ffi::DeviceOrdinal>()
        .RemainingArgs().RemainingRets().Attrs<ffi::Dictionary>();
}

template <class Run>
Submit batched(int64_t count, Run run) {
    return [=](cudaStream_t stream, Buffers b) {
        for (int64_t i = 0; i < count; ++i) {
            auto status = run(stream, b, i);
            if (status != cudaSuccess) return status;
        }
        return cudaSuccess;
    };
}

template <class Arg, class Bind>
cudaError_t prepare(Submit& submit, Launch launch, void (*kernel)(Arg), Bind bind, int64_t batch = 1) {
    auto status = launch.configure(kernel);
    if (status != cudaSuccess) return status;
    if constexpr (std::is_invocable_v<Bind, Buffers>) {
        submit = [=](cudaStream_t stream, Buffers b) {
            return launch.submit(stream, kernel, bind(b));
        };
    } else {
        submit = batched(batch, [=](cudaStream_t stream, Buffers b, int64_t i) {
            return launch.submit(stream, kernel, bind(b, i));
        });
    }
    return cudaSuccess;
}
} // namespace stencil
