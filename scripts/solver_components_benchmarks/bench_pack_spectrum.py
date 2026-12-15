#!/usr/bin/env python3
"""C6: pack_half_spectrum / unpack_half_spectrum — FFT index permutation."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from _runtime_config_loader import COMPONENT_CONFIG, component_parser

_runtime_parser = component_parser()

import jax
from gyaradax.core.jax_config import enable_x64

enable_x64()

from common import BASELINES_DIR, load_setup, check_accuracy, measure_component
from gyaradax.operators.precompute import pack_half_spectrum, unpack_half_spectrum


def run(config=COMPONENT_CONFIG):
    print(f"\n{'=' * 60}")
    print("C6: pack_half_spectrum / unpack_half_spectrum")
    print(f"{'=' * 60}")

    df, _, _, pre = load_setup(config)

    jind = pre.spectral.jind
    mrad = int(pre.spectral.mrad)
    mphiw3 = int(pre.spectral.mphiw3)
    nky = df.shape[-1]

    # (nv, nmu, nkx, nky) — one s-slice
    spec_in = df[:, :, 0, :, :]

    @jax.jit
    def fn_pack(s):
        return pack_half_spectrum(s, jind, mrad, mphiw3)

    @jax.jit
    def fn_unpack(p):
        return unpack_half_spectrum(p, jind, nky)

    baseline = BASELINES_DIR / "pack_spectrum.npz"

    print("\n  -- pack_half_spectrum")
    out_pack = fn_pack(spec_in)
    check_accuracy(out_pack, baseline, "output_packed")

    measure_component("pack_half_spectrum", fn_pack, spec_in)
    check_accuracy(fn_unpack(out_pack), baseline, "output_unpacked")
    measure_component("unpack_half_spectrum", fn_unpack, out_pack)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(parents=[_runtime_parser])
    args = parser.parse_args()
    run(args.config)
