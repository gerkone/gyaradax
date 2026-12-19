"""Dealiased ExB bracket with batched or memory-bounded FFTs."""

import math

import jax
import jax.numpy as jnp

from gyaradax.core.state import GKPre
from gyaradax.operators.precompute import pack_half_spectrum, unpack_half_spectrum

# budget for one full-batch real-space bracket intermediate before the bracket is looped
_NL_CHUNK_BYTES = 1 << 30


# smallest divisor of nv whose vpar chunks keep one real-space intermediate in budget
def _nl_v_chunks(nv: int, planes_per_v: int, plane_bytes: int) -> int:
    for n in range(1, nv + 1):
        if nv % n == 0 and (nv // n) * planes_per_v * plane_bytes <= _NL_CHUNK_BYTES:
            return n
    return nv


def _pack_full_z2z(field, kx_vec, ky_vec, jind, rev_jind, mrad, mphi, mphiw3, nky, dtype):
    """Scatter from packed [nkx, nky] directly to full z2z workspace [mrad, mphi].

    Gathers field values at each output position via rev_jind: no intermediate
    [mrad, mphiw3] buffer, no scatter ops.

    Packing convention: ws = (i·ky − kx)·F, so Re(IFFT(ws)) = ∂y·F, Im(IFFT(ws)) = ∂x·F.
    Bracket = ∂yϕ · ∂xf − ∂xϕ · ∂yf  (matches R2C path).
    """
    real_dtype = jnp.float32 if dtype == jnp.complex64 else jnp.float64
    one_j = jnp.array(1j, dtype=dtype)
    nkx = field.shape[-2]

    kx_dense = jnp.zeros(mrad, dtype=real_dtype).at[jind].set(kx_vec.astype(real_dtype))
    ky_half = jnp.zeros(mphiw3, dtype=real_dtype).at[:nky].set(ky_vec[:nky].astype(real_dtype))
    m_mirror = (mrad - jnp.arange(mrad)) % mrad

    # ── Primary half [mrad, mphiw3] ──────────────────────────────────
    m_p = jnp.arange(mrad)
    m_g, j_g = jnp.meshgrid(m_p, jnp.arange(mphiw3), indexing="ij")

    m_src = rev_jind[m_g]
    valid = (m_src >= 0) & (j_g < nky)
    val = jnp.where(valid, field[..., jnp.clip(m_src, 0, nkx - 1), j_g], 0).astype(dtype)

    # symmetrize ky=0 with F(kx,0) = conj(F(-kx,0))
    m_src_mir = rev_jind[m_mirror[m_g]]
    val0_mir = jnp.where(
        (j_g == 0) & (m_src_mir >= 0),
        field[..., jnp.clip(m_src_mir, 0, nkx - 1), 0],
        0,
    ).astype(dtype)
    val = jnp.where(j_g == 0, 0.5 * (val + jnp.conj(val0_mir)), val)

    primary = (one_j * ky_half[j_g] - kx_dense[m_g]).astype(dtype) * val

    # ── Mirror half [mrad, mphi − mphiw3] ────────────────────────────
    j_src = mphi - jnp.arange(mphiw3, mphi)
    m_g2, j_src_g = jnp.meshgrid(m_p, j_src, indexing="ij")

    m_mir_g2 = m_mirror[m_g2]
    m_src_mir2 = rev_jind[m_mir_g2]
    valid_mir2 = (m_src_mir2 >= 0) & (j_src_g < nky)
    val_mir = jnp.where(
        valid_mir2,
        field[..., jnp.clip(m_src_mir2, 0, nkx - 1), jnp.clip(j_src_g, 0, nky - 1)],
        0,
    ).astype(dtype)
    # kx_dense[m_g2]: output position kx (not source/mirror kx)
    mirror = jnp.conj((one_j * ky_half[j_src_g] - kx_dense[m_g2]).astype(dtype) * val_mir)

    return jnp.concatenate([primary, mirror], axis=-1)


def bracket(
    df,
    phi,
    bessel,
    chi_correction,
    pre: GKPre,
    *,
    use_z2z,
    mixed_precision,
    efun_sign,
    fft_prefactor,
    exclude_zero_mode,
):
    """Apply the bracket on a local velocity block, optionally with a species axis."""
    spectral = pre.spectral
    mrad, mphi, mphiw3 = spectral.mrad, spectral.mphi, spectral.mphiw3
    jind, nky = spectral.jind, df.shape[-1]
    kx, ky = pre.grid.kx_b.reshape(-1), pre.grid.ky_b.reshape(-1)
    fft_dtype = jnp.complex64 if mixed_precision else jnp.complex128
    real_dtype = jnp.float32 if mixed_precision else jnp.float64
    plane_bytes = mrad * mphi * (4 if mixed_precision else 8)

    if use_z2z:
        rev_jind = (
            jnp.full(mrad, -1, dtype=jnp.int32).at[jind].set(jnp.arange(len(jind), dtype=jnp.int32))
        )

        def gradients(field):
            packed = _pack_full_z2z(
                field,
                kx,
                ky,
                jind,
                rev_jind,
                mrad,
                mphi,
                mphiw3,
                nky,
                fft_dtype,
            )
            pair = jnp.fft.ifft2(packed, axes=(-2, -1), norm="backward")
            return pair.real, pair.imag
    else:
        ikx = jnp.zeros((mrad, 1), dtype=fft_dtype).at[jind, 0].set((1j * kx).astype(fft_dtype))
        iky = jnp.pad((1j * ky).astype(fft_dtype), (0, mphiw3 - nky))

        def gradients(field):
            packed = pack_half_spectrum(field, jind, mrad, mphiw3).astype(fft_dtype)
            return (
                jnp.fft.irfft2(iky * packed, s=(mrad, mphi), norm="backward"),
                jnp.fft.irfft2(ikx * packed, s=(mrad, mphi), norm="backward"),
            )

    def per_s(f, potential, j0, dum, correction):
        chi = j0 * potential[None, None, :, :]
        if correction is not None:
            chi = chi + correction
        fy, fx = gradients(f)
        cy, cx = gradients(chi)
        real = (efun_sign * dum).astype(real_dtype) * (cy * fx - cx * fy)
        raw = jnp.fft.rfft2(real, s=(mrad, mphi), norm="backward")
        half = (
            jnp.asarray(fft_prefactor, dtype=jnp.complex128)
            * (mrad * mphi)
            * raw.astype(jnp.complex128)
        )
        return unpack_half_spectrum(half, jind, nky)

    def per_species(f, j0, correction):
        def chunk(values, weights, corr):
            return jax.vmap(per_s, in_axes=(2, 0, 2, 0, 2), out_axes=2)(
                values, phi, weights, spectral.dum_s, corr
            )

        nv = f.shape[0]
        count = _nl_v_chunks(nv, f.shape[1] * f.shape[2], plane_bytes)
        if count == 1:
            return chunk(f, j0, correction)
        width = nv // count

        def blocks(x):
            # keep velocity-independent inputs outside the map
            if x is None or x.shape[0] == 1:
                return None
            return x.reshape(count, width, *x.shape[1:])

        def apply_block(xs):
            values, weights, corr = xs
            return chunk(
                values, j0 if weights is None else weights, correction if corr is None else corr
            )

        inputs = blocks(f), blocks(j0), blocks(correction)
        return jax.lax.map(apply_block, inputs).reshape(f.shape)

    if df.ndim == 5:
        nl = per_species(df, bessel, chi_correction)
    else:
        args = df, bessel, chi_correction
        if math.prod(df.shape[:4]) * plane_bytes > _NL_CHUNK_BYTES:
            nl = jax.lax.map(lambda xs: per_species(*xs), args)
        else:
            nl = jax.vmap(per_species)(*args)
    if exclude_zero_mode:
        nl = nl.at[..., pre.grid.ixzero, pre.grid.iyzero].set(0.0)
    return nl
