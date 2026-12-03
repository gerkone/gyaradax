"""The parallel section, its command-line flags and the layout planner."""

import argparse
import math

import pytest

from gyaradax import sharding
from gyaradax.cli import _configure_env, _parallel_section, _peek_config
from gyaradax.core.params import GKParams, gkparams_from_config, load_config
from gyaradax.sharding import GridFacts, ParallelRequest, Topology, plan

KINETIC = GridFacts(nsp=2, nvpar=64, nmu=16, ns=16, nkx=85, nky=32)
ADIABATIC = GridFacts(nsp=1, nvpar=32, nmu=8, ns=16, nkx=85, nky=32)
EM3 = GridFacts(nsp=3, nvpar=48, nmu=32, ns=32, nkx=128, nky=64, n_fields=3)
ONE_NODE = Topology(1, 64)


def _args(**kw):
    base = dict(
        gpus=None, gpu_split=None, node_split=None, reduce=None, device=None, device_list=None,
        n_gpus=None, n_gpus_sp=None, n_gpus_vp=None, n_gpus_mu=None, mem_fraction=None,
    )
    return argparse.Namespace(**{**base, **kw})


def _facts(section=None):
    return {"adiabatic": False, "parallel": section}


@pytest.mark.parametrize(
    "n, grid, expected",
    [
        (2, KINETIC, (2, 1, 1)),
        (8, KINETIC, (2, 1, 4)),
        (32, KINETIC, (2, 1, 16)),
        (64, KINETIC, (2, 2, 16)),
        (4, ADIABATIC, (1, 1, 4)),
        (16, ADIABATIC, (1, 2, 8)),
    ],
)
def test_plan_fills_species_then_mu_then_vpar(n, grid, expected):
    assert plan(ParallelRequest(gpus=n), grid, ONE_NODE).shape == expected


def test_plan_rejects_counts_the_grid_cannot_take():
    with pytest.raises(ValueError, match="cannot split 3 GPUs"):
        plan(ParallelRequest(gpus=3), ADIABATIC, ONE_NODE)


def test_plan_uses_the_whole_allocation_by_default():
    assert math.prod(plan(ParallelRequest(gpus=None), ADIABATIC, Topology(1, 4)).shape) == 4


def test_plan_keeps_vpar_inside_nodes():
    layout = plan(ParallelRequest(gpus=16), EM3, Topology(4, 4))
    assert layout.nodes[1] == 1
    assert layout.nodes[0] * layout.nodes[2] == 4
    with pytest.raises(ValueError, match="cannot hold vpar"):
        plan(ParallelRequest(gpus=8, node_split=("vpar",)), EM3, Topology(2, 4))


def test_plan_node_split_order():
    grid = GridFacts(nsp=2, nvpar=16, nmu=8)
    assert plan(ParallelRequest(gpus=8), grid, Topology(2, 4)).nodes == (2, 1, 1)
    order = ParallelRequest(gpus=8, node_split=("mu", "species"))
    assert plan(order, grid, Topology(2, 4)).nodes == (1, 1, 2)


def test_plan_checks_the_allocation():
    with pytest.raises(ValueError, match="allocation has 8"):
        plan(ParallelRequest(gpus=16), EM3, Topology(2, 4))
    with pytest.raises(ValueError, match="whole number of nodes"):
        plan(ParallelRequest(gpus=6), EM3, Topology(2, 4))
    with pytest.raises(ValueError, match="start it on 1 node"):
        plan(ParallelRequest(gpus=4), EM3, Topology(2, 4))
    assert plan(ParallelRequest(gpus=2), EM3, Topology(1, 4)).shape == (1, 1, 2)


def test_plan_forced_split():
    assert plan(ParallelRequest(gpus=8, gpu_split=(1, 2, 4)), KINETIC, ONE_NODE).shape == (1, 2, 4)
    with pytest.raises(ValueError, match="does not divide nmu"):
        plan(ParallelRequest(gpus=3, gpu_split=(1, 1, 3)), KINETIC, ONE_NODE)
    with pytest.raises(ValueError, match="vpar points"):
        plan(ParallelRequest(gpus=64, gpu_split=(1, 64, 1)), KINETIC, ONE_NODE)
    with pytest.raises(ValueError, match="not parallel.gpus=4"):
        plan(ParallelRequest(gpus=4, gpu_split=(2, 1, 1)), KINETIC, ONE_NODE)


def test_candidates_are_ranked_by_the_model():
    found = sharding.candidates(16, EM3, Topology(4, 4))
    assert [c.step_s for c in found] == sorted(c.step_s for c in found)
    assert all(c.nodes[1] == 1 for c in found)


def test_parse_parallel():
    assert sharding.parse_parallel(None) == ParallelRequest()
    req = sharding.parse_parallel(
        {"gpus": 16, "gpu_split": {"species": 2, "mu": 8}, "node_split": ["species", "mu"], "reduce": "ordered"}
    )
    assert req == ParallelRequest(16, (2, 1, 8), ("species", "mu"), "ordered")
    assert sharding.parse_parallel({}).gpus == 1
    assert sharding.parse_parallel({"gpus": "all"}).gpus is None
    with pytest.raises(ValueError, match="count or all"):
        sharding.parse_parallel({"gpus": "many"})
    with pytest.raises(ValueError, match="use parallel.gpus"):
        sharding.parse_parallel({"n_gpus": 4})
    with pytest.raises(ValueError, match="axes are"):
        sharding.parse_parallel({"gpu_split": {"sp": 2}})
    with pytest.raises(ValueError, match="must be one of"):
        sharding.parse_parallel({"reduce": "tree"})


def test_parallel_section_flags():
    assert _parallel_section(_args(), _facts()) is None
    assert _parallel_section(_args(device_list="0,1,2,3"), _facts()) is None
    assert _parallel_section(_args(gpus="all", device_list="0,1"), _facts()) == {"gpus": "all"}
    assert _parallel_section(_args(gpus=8), _facts()) == {"gpus": 8}
    section = {"gpus": 4, "gpu_split": {"species": 2, "vpar": 1, "mu": 2}}
    assert _parallel_section(_args(gpus=8), _facts(section)) == {"gpus": 8}
    split = _parallel_section(_args(gpu_split="species=2,mu=4"), _facts())
    assert split == {"gpu_split": {"species": 2, "mu": 4}, "gpus": 8}
    assert _parallel_section(_args(node_split="mu,species"), _facts({}))["node_split"] == ["mu", "species"]


def _write(tmp_path, name, text):
    path = tmp_path / name
    path.write_text(text)
    return str(path)


def test_old_flags_and_keys_name_the_new_ones(tmp_path):
    with pytest.raises(SystemExit, match="--n-gpus was removed; use --gpus"):
        _configure_env(_args(n_gpus=4), [_facts()])
    with pytest.raises(SystemExit, match="use --gpu-split"):
        _configure_env(_args(n_gpus_vp=2), [_facts()])
    old = _write(tmp_path, "old.yaml", "solver: {dt: 0.01}\ngrid: {nvpar: 16}\nsharding: {n_gpus_mu: 2}\n")
    with pytest.raises(SystemExit, match="sharding.n_gpus_mu was removed; use parallel.gpu_split"):
        _peek_config(old)
    with pytest.raises(ValueError, match="use parallel.gpu_split"):
        gkparams_from_config(load_config(old))
    new = _write(tmp_path, "new.yaml", "solver: {dt: 0.01}\ngrid: {nvpar: 16, nmu: 4}\n")
    with pytest.raises(ValueError, match="override.n_gpus_vp was removed"):
        gkparams_from_config(load_config(new), n_gpus_vp=2)


def test_reduce_mode_reads_params():
    assert sharding.reduce_mode(GKParams()) == "psum"
