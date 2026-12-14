"""Check that the CLI reports and uses the stability bound."""

import os

import numpy as np
from omegaconf import OmegaConf

from gyaradax.cli import main
from tests.support.cases import config_path


def test_cli_reports_and_uses_the_reduced_dt(tmp_path, capsys):
    cfg = OmegaConf.load(config_path("kinetic/nonlinear/benchmark.yaml"))
    for key, value in dict(nvpar=8, nmu=2, ns=8, nkx=11, nky=5).items():
        cfg.grid[key] = value
    cfg.solver.non_linear = False
    cfg.solver.adaptive_dt = False
    cfg.solver.dt = 1.0
    path = tmp_path / "linear.yaml"
    OmegaConf.save(cfg, path)
    out = str(tmp_path / "run")
    argv = [
        "run",
        str(path),
        "--from-scratch",
        "--backend",
        "jax",
        "--n-steps",
        "4",
        "--output-dir",
        out,
    ]
    assert main(argv) == 0
    assert "linear timestep automatically reduced: dt 1.0000e+00 ->" in capsys.readouterr().out
    snap = max(f for f in os.listdir(out) if f.startswith("step_") and f.endswith(".npz"))
    with np.load(os.path.join(out, snap)) as ck:
        assert 0.0 < float(ck["time"]) < 4 * 1.0 * 0.5
