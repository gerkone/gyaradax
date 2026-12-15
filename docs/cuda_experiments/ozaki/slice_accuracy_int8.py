"""Ozaki Stage 1: how many INT8 slices does OUR parallel stencil need for
FP64-level accuracy, on random AND on physically evolved data?

out(p) = sum_{i=2..6} c_i(p) * f_i(p) is a length-5 dot product per point
(real coefficients, complex data -> two real dot products). Ozaki-I splits each
operand into k INT8 slices with a per-point power-of-two scale, forms the
slice-pair products exactly (INT8*INT8 -> INT32), and sums the triangular set
i+j <= k+1. The error that matters is relative to |out|, not to the inputs:
derivative stencils on smooth data cancel heavily.
"""

import numpy as np

from stencil_case import stencil_case, taps


def split_int8(x, k):
    """Ozaki-I: x ~= s * sum_{i<k} q_i 2^{-7(i+1)}, q_i in [-127,127], per point."""
    m = np.max(np.abs(x), axis=-1, keepdims=True)
    e = np.where(m > 0, np.ceil(np.log2(np.where(m > 0, m, 1.0))), 0.0)
    s = np.exp2(e)
    r = x / s
    qs = []
    for i in range(k):
        q = np.trunc(r * 2.0 ** (7 * (i + 1)))
        q = np.clip(q, -127, 127)
        qs.append(q)
        r = r - q * 2.0 ** (-7 * (i + 1))
    return s, qs


def ozaki_dot(c, f, k):
    """Triangular Ozaki-I dot product over the last axis; every slice product exact."""
    sa, qa = split_int8(c, k)
    sb, qb = split_int8(f, k)
    acc = np.zeros(c.shape[:-1])
    for i in range(k):
        for j in range(k - i):  # i + j <= k - 1
            prod = np.sum(qa[i].astype(np.int64) * qb[j].astype(np.int64), axis=-1)
            acc = acc + prod * 2.0 ** (-7 * (i + j + 2))
    return acc * sa[..., 0] * sb[..., 0]


def report(native, tag, field):
    C, F = taps(native, field)
    for part, Fp in (("re", F.real), ("im", F.imag)):
        ref = np.sum(C * Fp, axis=-1)
        scale = np.max(np.abs(ref))
        # cancellation: how much smaller is the result than the terms that make it
        terms = np.sum(np.abs(C * Fp), axis=-1)
        canc = np.median(terms[np.abs(ref) > 1e-300] / np.abs(ref[np.abs(ref) > 1e-300]))
        row = []
        for k in (3, 4, 5, 6, 7, 8, 9):
            got = ozaki_dot(C, Fp, k)
            err = np.abs(got - ref)
            row.append(f"k={k}:{np.max(err) / scale:.1e}")
        print(f"  {tag:8s} {part}  median cancellation x{canc:6.1f}   " + "  ".join(row))


if __name__ == "__main__":
    native, random, evolved = stencil_case()
    print("  max |ozaki - fp64| / max|fp64 result|, by INT8 slice count k\n")
    report(native, "random", random)
    report(native, "evolved", evolved)
    print("\n  FP64 roundoff reference ~1e-16; a usable k must reach ~1e-15 on EVOLVED data.")
