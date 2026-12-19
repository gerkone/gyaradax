#pragma once

#include "plan.cuh"
#include <limits>

namespace stencil {

template <class T>
struct Port {
    size_t slot;
    int64_t stride;

    T* operator()(Buffers b, int64_t i = 0) const {
        T* base;
        if constexpr (std::is_const_v<T>) base = b.input<T>(slot);
        else base = b.output<T>(slot);
        return stride ? base + i * stride : base;
    }
};

template <class T> struct Wire;
template <> struct Wire<double2> { using type = Complex; };
template <> struct Wire<float2> { using type = ffi::Buffer<ffi::C64>; };
template <> struct Wire<double> { using type = Real; };
template <> struct Wire<int> { using type = Index; };
template <> struct Wire<int2> { using type = Index; };

struct Layout {
    ffi::RemainingArgs args;
    ffi::RemainingRets rets;
    ffi::Dictionary attrs;
    int64_t batch = 1;
    size_t inputs = 0, outputs = 0;
    bool valid = true;

    int integer(const char* name) { return attr<int32_t>(name); }
    double real(const char* name) { return attr<double>(name); }

    template <class... Dims>
    void set_batch(Dims... dims) {
        auto result = rets.get<Complex>(0);
        if (!result) {
            valid = false;
            return;
        }
        size_t item = 1;
        for (size_t dim : {size_t(dims)...}) {
            if (!dim || item > std::numeric_limits<size_t>::max() / dim) {
                valid = false;
                return;
            }
            item *= dim;
        }
        auto count = (*result)->element_count();
        if (count % item) valid = false;
        batch = count / item;
    }

    template <class T>
    Port<const T> input() {
        size_t slot = inputs++;
        auto b = args.get<typename Wire<T>::type>(slot);
        if (!b) valid = false;
        return {slot, b ? stride<T>(*b) : 0};
    }

    Port<double2> output() {
        size_t slot = outputs++;
        auto b = rets.get<Complex>(slot);
        if (!b) valid = false;
        return {slot, b ? stride<double2>(**b) : 0};
    }

    bool complete() const {
        return valid && inputs == args.size() && outputs == rets.size();
    }

    template <class T> size_t size(Port<T> p) const { return buffer(p).element_count(); }
    template <class T> auto shape(Port<T> p) const { return buffer(p).dimensions(); }

private:
    template <class T>
    T attr(const char* name) {
        auto value = attrs.get<T>(name);
        if (!value) valid = false;
        return value ? *value : T{};
    }

    template <class T, class Buffer>
    int64_t stride(Buffer b) {
        auto shape = b.dimensions();
        if (batch <= 1 || !shape.size() || shape[0] != batch) return 0;
        size_t bytes = b.size_bytes() / batch;
        if (bytes % sizeof(T)) valid = false;
        return bytes / sizeof(T);
    }

    template <class T>
    auto buffer(Port<T> p) const {
        if constexpr (std::is_const_v<T>) return *args.get<ffi::AnyBuffer>(p.slot);
        else return **rets.get<ffi::AnyBuffer>(p.slot);
    }
};
} // namespace stencil
