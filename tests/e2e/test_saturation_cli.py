"""Exercise the saved-run comparison and its exit codes."""

import json
import sys

import numpy as np
import pytest

from gyaradax.io.rundir import load_run
from workflows.comparisons import saturation


def test_saved_saturation_cli(tmp_path, monkeypatch, capsys):
    times = np.arange(12)
    spec = np.tile([1.0, 2.0, 4.0], (12, 1))
    flux = np.zeros((12, 2, 3))
    flux[:, 1, 1] = times
    np.savez(tmp_path / "fluxes.npz", time=times, fluxes=flux)
    np.savez(tmp_path / "kyspec.npz", time=times, ky_spec=spec)
    np.savez(tmp_path / "kxspec.npz", time=times, kx_spec=spec)
    ref = dict(
        time=times.tolist(),
        species=["ion", "electron"],
        average={"window": [2, 11]},
        fluxes={s: {"heat": times.tolist()} for s in ("ion", "electron")},
        kx_spectrum=spec.tolist(),
        ky_spectrum=spec.tolist(),
    )
    path = tmp_path / "nonlinear.json"
    path.write_text(json.dumps(ref))
    monkeypatch.setattr(sys, "argv", ["saturation", str(tmp_path), str(path)])
    with pytest.raises(SystemExit):
        saturation.main()
    sys.argv.extend(["--margin", "1"])
    with pytest.raises(SystemExit) as exc:
        saturation.main()
    assert exc.value.code == 1
    report = json.loads(capsys.readouterr().out)
    assert report["status"] == "inconclusive"
    assert report["heat"]["electron"]["simulation"]["mean"] == 6.5
    assert report["heat"]["ion"]["difference"] == -6.5
    assert report["spectra"]["kx"]["log_rel_l2"] == 0
    run = load_run(tmp_path)
    run["ky_spec_time"] = times + 1
    assert saturation.compare_saturation(run, ref, 1)["spectra"]["ky"]["log_rel_l2"] == 0
    run["ky_spec_time"] = times + 3
    assert saturation.compare_saturation(run, ref, 1)["spectra"]["ky"]["status"] == "incomplete"
    run["time"] = times - 1
    assert "incomplete" in saturation.compare_saturation(run, ref, 1)["reason"]
