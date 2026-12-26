"""Distributed initialization and typed coefficient construction on small meshes."""

from dataclasses import replace

import jax
import numpy as np
import pytest
from jax.sharding import NamedSharding
from jax.sharding import PartitionSpec as P

from gyaradax import sharding
from gyaradax.core.params import gkparams_from_config, load_config
from gyaradax.geometry import compute_geometry_from_config
from gyaradax.operators.precompute import linear_precompute, stage_coefficients
from gyaradax.solver.initialization import init_f
from tests.support.cases import config_path

pytestmark = pytest.mark.multi_device


def _case(kinetic):
    path = (
        "kinetic/nonlinear/benchmark.yaml" if kinetic else "adiabatic/nonlinear/itg_high_shear.yaml"
    )
    cfg = load_config(config_path(path))
    cfg.grid.update({"nvpar": 8, "nmu": 4, "ns": 8, "nkx": 9, "nky": 3})
    return compute_geometry_from_config(cfg), gkparams_from_config(
        cfg, backend="jax", parallel_closure="native"
    )


@pytest.mark.parametrize("kinetic", [False, True], ids=("adiabatic", "kinetic"))
@pytest.mark.parametrize("finit", ["cosine2", "noise"])
def test_sharded_init_matches_single_device(kinetic, finit):
    geometry, params = _case(kinetic)
    distributed = replace(params, n_gpus_vp=2)
    reference = init_f(geometry, finit=finit, params=params)
    actual = init_f(geometry, finit=finit, params=distributed)
    assert actual.shape == ((2,) if kinetic else ()) + (8, 4, 8, 9, 3)
    assert actual.addressable_shards[0].data.shape[-5] == 4
    np.testing.assert_array_equal(actual, reference)


@pytest.mark.parametrize("kinetic", [False, True], ids=("adiabatic", "kinetic"))
def test_sharded_precompute_matches_single_device(kinetic):
    geometry, params = _case(kinetic)
    params = replace(
        params,
        collisions=True,
        coll_freq=0.05,
        coll_freq_override=True,
        coll_mom_conservation=True,
        coll_ene_conservation=True,
        disp_par_conserve=2,
    )
    distributed = replace(params, n_gpus_mu=2)
    reference = linear_precompute(geometry, params)
    actual = linear_precompute(geometry, distributed)
    assert jax.tree.structure(actual) == jax.tree.structure(reference)
    for (path, x), y in zip(
        jax.tree_util.tree_leaves_with_path(actual), jax.tree.leaves(reference), strict=True
    ):
        assert x.shape == y.shape
        np.testing.assert_allclose(x, y, rtol=1e-10, atol=1e-10, err_msg=jax.tree_util.keystr(path))
    assert actual.species.bessel.addressable_shards[0].data.shape[-4] == 2
    assert actual.native.streaming.projection.gyro_weight.addressable_shards[0].data.shape[-4] == 2
    assert actual.collisions.stencil.addressable_shards[0].data.shape[-2] == 2
    assert actual.collisions.mom_factor.addressable_shards[0].data.shape[-2] == 2


def test_packed_tables_use_logical_axes():
    if jax.device_count() < 4:
        pytest.skip("requires four devices")
    # Table construction is pure JAX and does not launch CUDA kernels.
    geometry, params = _case(True)
    params = replace(
        params,
        backend="cuda",
        linear_arith="ds",
        fused_linear=True,
        n_gpus_sp=2,
        n_gpus_mu=2,
        collisions=True,
        coll_freq=0.05,
        coll_freq_override=True,
    )
    pre = stage_coefficients(geometry, params)
    mesh = sharding.build_mesh(params.execution)

    def check(x, *axes):
        assert x.sharding.is_equivalent_to(NamedSharding(mesh, P(*axes)), x.ndim)

    check(pre.ds.bessel, "sp", "mu")
    check(pre.ds.wvp, "sp", "mu")
    check(pre.ds.s_upar_tab, "sp", "vp")
    check(pre.ds.s_t7_tab, "sp", "vp", "mu")
    check(pre.ds.coll_stencil, "sp", None, "vp", "mu")
    check(pre.ds.hyper)
    check(pre.collisions.stencil, "sp", None, "vp", "mu")
    check(pre.species.tmp0, "sp")


def test_one_kinetic_species_keeps_its_axis():
    geometry, params = _case(False)
    params = replace(
        params,
        adiabatic_electrons=False,
        n_gpus_vp=2,
        collisions=True,
        coll_freq=0.05,
        coll_freq_override=True,
    )
    pre = stage_coefficients(geometry, params)
    df = init_f(geometry, params=params)
    assert df.shape == (1, 8, 4, 8, 9, 3)
    assert df.addressable_shards[0].data.shape == (1, 4, 4, 8, 9, 3)
    assert pre.species.fmaxwl.shape[:3] == (1, 8, 4)
    assert pre.species.fmaxwl.addressable_shards[0].data.shape[:3] == (1, 4, 4)
    assert pre.collisions.stencil.addressable_shards[0].data.shape[:4] == (1, 9, 4, 4)
    assert pre.native.streaming.s_upar_tab.addressable_shards[0].data.shape[:3] == (1, 4, 1)
    assert pre.fields.phi_mu_weight.addressable_shards[0].data.shape[:3] == (1, 1, 4)
    assert pre.fields.field_vp.addressable_shards[0].data.shape[0] == 4
    assert pre.species.bessel.sharding.is_fully_replicated
    assert pre.native.par_stencil_class.sharding.is_fully_replicated
