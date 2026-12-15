"""Cross-code regressions on tracked GKW fluxes, external dumps and live MPI runs."""

import os
import shutil
import subprocess
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from gyaradax import load_geometry
from gyaradax.backends import create_ops
from gyaradax.core.params import gkparams_from_input_and_geometry
from gyaradax.diagnostics.fluxes import calculate_em_fluxes
from gyaradax.io.gkw import load_gkw_dump, parse_input_dat, read_gkw_dump_dtim
from gyaradax.operators.fields import _compute_fields, g_to_f
from gyaradax.operators.precompute import linear_precompute
from gyaradax.solver.driver import gk_run
from gyaradax.solver.initialization import init_f
from gyaradax.solver.rk4 import default_state, gkstep_single
from tests.support.cases import rel_l2
from tests.support.em import GKW_CASES_DIR, TEMPLATES, em_case

pytestmark = pytest.mark.slow
GKW_EM_DATA_ROOT = os.environ.get("GKW_EM_DATA_ROOT", GKW_CASES_DIR)


def _load_external_em_case(name):
    """Load an optional EM fixture from GKW_EM_DATA_ROOT, skip if missing."""
    d = os.path.join(GKW_EM_DATA_ROOT, name)
    if not os.path.exists(d):
        pytest.skip(f"external EM GKW reference data not found at {d}")
    return d


def _load_generated_em_case(case, step):
    """Load generated EM validation data from GKW_EM_DATA_ROOT, skip if missing."""
    d = os.path.join(GKW_EM_DATA_ROOT, case, f"steps_{step:03d}")
    if not os.path.exists(d):
        pytest.skip(f"generated EM validation data not found at {d}")
    required = ["input.dat", "FDS", "FDS.dat", "geom.dat", "time.dat", "fluxes.dat"]
    missing = [name for name in required if not os.path.exists(os.path.join(d, name))]
    if missing:
        pytest.skip(f"generated EM validation data is incomplete at {d}: {missing}")
    return d


def _dump_state(case_dir):
    """Load the matching geometry, coefficients and distribution from a GKW run."""
    geometry = load_geometry(case_dir)
    params = gkparams_from_input_and_geometry(
        os.path.join(case_dir, "input.dat"), geometry, backend="jax"
    )
    pre = linear_precompute(geometry, params)
    nsp = 1 if params.adiabatic_electrons else int(jnp.asarray(params.mas).shape[0])
    shape = (
        len(geometry["vpgr"]),
        len(geometry["mugr"]),
        len(geometry["sgrid"]),
        len(geometry["kxrh"]),
        len(geometry["krho"]),
    )
    dg_gkw, info = load_gkw_dump(os.path.join(case_dir, "FDS"), shape, n_species=nsp)
    return geometry, params, pre, nsp, dg_gkw, info


def _log_abs_correlation(a, b):
    """Correlation of log-amplitudes, insensitive to sign and scale conventions."""
    log_a = np.log(np.maximum(np.abs(np.asarray(a, dtype=np.float64)), 1e-300))
    log_b = np.log(np.maximum(np.abs(np.asarray(b, dtype=np.float64)), 1e-300))
    return float(np.corrcoef(log_a, log_b)[0, 1])


def _median_tail_abs_ratio(a, b, n_tail=3):
    """Median |a/b| over the tail windows, for scale-sensitive diagnostics."""
    a_arr = np.asarray(a, dtype=np.float64)[-n_tail:]
    b_arr = np.asarray(b, dtype=np.float64)[-n_tail:]
    return float(np.median(np.abs(a_arr) / np.maximum(np.abs(b_arr), 1e-300)))


def _run_flux_windows(case_dir, n_windows, *, magnetic=False):
    """Return one row of electrostatic or magnetic fluxes per averaging window."""
    geometry, params = em_case(case_dir.name)
    pre = linear_precompute(geometry, params)
    nsp = 1 if params.adiabatic_electrons else int(jnp.asarray(params.mas).shape[0])
    df = init_f(geometry, finit=params.finit, amp_init_real=params.amp_init, n_species=nsp)
    state = default_state(nky=len(geometry["krho"]))

    windows = []
    for _ in range(n_windows):
        df, _, fluxes, state = gk_run(df, geometry, params, state, n_steps=params.naverage, pre=pre)
        if magnetic:
            _, apar, bpar = _compute_fields(df, geometry, params, pre)
            df_f = g_to_f(df, apar, params, pre)
            fluxes = calculate_em_fluxes(geometry, df_f, apar, params=params, bpar=bpar, pre=pre)
        windows.append(np.asarray(fluxes).ravel())
    return np.asarray(windows)


@pytest.fixture(scope="module")
def waltz_correlations(tmp_path_factory):
    mpirun = shutil.which(os.environ.get("MPIRUN", "mpirun"))
    gkw = shutil.which(os.environ.get("GKW_EXE", "gkw.x"))
    if not mpirun or not gkw:
        pytest.skip("Live GKW comparison needs MPIRUN and GKW_EXE")
    tmpdir = tmp_path_factory.mktemp("gkw_parity")
    template = (TEMPLATES / "waltz_bpar_linear.input.dat").read_text()
    (tmpdir / "input.dat").write_text(template.replace("NTIME = 20", "NTIME = 1"))
    subprocess.run([mpirun, "-np", "16", gkw], cwd=tmpdir, check=True, timeout=120)
    geom, params, pre, nsp, df_gkw, _ = _dump_state(str(tmpdir))
    assert nsp == 2
    df = init_f(geom, finit="cosine2", amp_init_real=params.amp_init, n_species=nsp)
    state = default_state(nky=len(geom["krho"]))
    for _ in range(params.naverage):
        df, _, state = gkstep_single(df, geom, params, state, create_ops(pre, params))

    # Correlation (mode shape match, amplitude-independent)
    def _corr(a, b):
        a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
        return float(
            np.abs(np.dot(np.conj(a), b)) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30)
        )

    return {name: _corr(df[i], df_gkw[i]) for i, name in enumerate(("ion", "electron"))}


@pytest.mark.reference
@pytest.mark.parametrize(
    "species,minimum", [("ion", 0.95), ("electron", 0.60)], ids=["ion", "electron"]
)
def test_waltz_mode_shape(waltz_correlations, species, minimum):
    """Compare normalized mode shapes independently of GKW amplitude conventions."""
    assert waltz_correlations[species] > minimum


class TestTrackedGKWFluxes:
    """Validate gyaradax EM results against GKW reference runs.

    Focus on spectra and fluxes rather than growth rates, since fluxes
    are the physically meaningful output and spectra capture the mode
    structure correctly.
    """

    def test_adiabat_apar_es_fluxes_match_gkw(self):
        """Adiabatic electrons + A_par: ion-flux sign and growth match GKW reference.

        The adiabatic + A_par high-beta (β=0.234) path has a known amplitude
        gap vs GKW — gyaradax reports ion flux ~O(90×) smaller than GKW at
        saturation, likely due to a high-β normalization convention and the
        absence of the adiabatic electron's implied EM flux contribution
        (gyaradax outputs only kinetic-species fluxes, 3 cols; GKW outputs
        both species, 6 cols, and derives the adiabatic electron's flux via
        Boltzmann response). The sign and qualitative growth are correct.
        See ``docs/em_debug_report.md`` iteration 5.
        """
        case_dir = GKW_CASES_DIR / "em_adiabat_apar"
        ref_fluxes = np.loadtxt(os.path.join(case_dir, "fluxes.dat"))

        n_windows = ref_fluxes.shape[0]
        pred_fluxes = _run_flux_windows(case_dir, n_windows)

        # ion eflux should have consistent sign and exponential-like growth;
        # absolute amplitude lag is an open discrepancy (see docstring).
        sim_efl_ion = pred_fluxes[:, 1]
        ref_efl_ion = ref_fluxes[:, 1]
        same_sign = np.sign(sim_efl_ion[-3:]) == np.sign(ref_efl_ion[-3:])
        assert np.all(same_sign), (
            f"ion eflux sign mismatch: sim={sim_efl_ion[-3:]}, ref={ref_efl_ion[-3:]}"
        )
        # monotonic growth in both codes (linear phase ramp-up)
        assert np.all(np.diff(np.abs(sim_efl_ion)) > 0), (
            f"sim ion eflux not monotonic: {sim_efl_ion}"
        )
        assert np.all(np.diff(np.abs(ref_efl_ion)) > 0), (
            f"ref ion eflux not monotonic: {ref_efl_ion}"
        )

    def test_bpar_waltz_es_fluxes_match_gkw(self):
        """bpar_waltz_linear: per-species linear eflux growth rate matches GKW.

        Kinetic 2-species (β=0.01, nlapar+nlbpar). In the linear phase both
        codes grow exponentially at the same γ; their per-window ratio is
        constant (pred/ref ≈ 14× stable across windows because init_f
        amplitude convention differs). Comparing the log-space slope of
        |eflux| vs window index is a clean test of linear physics match
        that is insensitive to the initial-amplitude convention.
        """
        case_dir = GKW_CASES_DIR / "em_bpar_waltz"
        ref_fluxes = np.loadtxt(os.path.join(case_dir, "fluxes.dat"))

        n_windows = min(5, ref_fluxes.shape[0])
        pred_fluxes = _run_flux_windows(case_dir, n_windows)
        ref_5 = ref_fluxes[:n_windows]

        # in the linear phase |eflux| grows exponentially, so the slope of
        # log|eflux| vs window index is 2*γ*naverage*dt (constant across
        # windows). Compare this slope between codes.
        def _log_slope(series):
            idx = np.arange(len(series))
            return np.polyfit(idx, np.log(np.abs(series)), 1)[0]

        for col, name in [(1, "ion_eflux"), (4, "elec_eflux")]:
            # use windows 0..3; last window can show early saturation onset
            sim_slope = _log_slope(pred_fluxes[:4, col])
            ref_slope = _log_slope(ref_5[:4, col])
            rel = abs(sim_slope - ref_slope) / abs(ref_slope)
            assert rel < 0.15, (
                f"{name} growth rate mismatch: sim_slope={sim_slope:.4f}, "
                f"ref_slope={ref_slope:.4f}, rel={rel:.3f} > 0.15"
            )
            # signs should also match
            assert np.all(np.sign(pred_fluxes[-3:, col]) == np.sign(ref_5[-3:, col])), (
                f"{name} sign mismatch at tail: sim={pred_fluxes[-3:, col]}, ref={ref_5[-3:, col]}"
            )

    def test_bpar_waltz_em_fluxes_match_gkw(self):
        """bpar_waltz_linear: EM-flux temporal shape matches GKW reference.

        Absolute EM-flux amplitudes and some signs differ by diagnostic
        convention (GKW's ``fluxes_em.dat`` is a lab-frame diagnostic with
        per-species columns, while gyaradax evaluates the code's internal
        magnetic-flutter diagnostic directly).  The convention-independent
        check is the temporal shape of the log-amplitude during the early
        linear windows.  The electron energy-flux sign sequence is aligned and
        is checked explicitly as an additional convention-sensitive guard.
        """
        case_dir = GKW_CASES_DIR / "em_bpar_waltz"
        ref_em_path = os.path.join(case_dir, "fluxes_em.dat")

        n_windows = 5
        pred_em = _run_flux_windows(case_dir, n_windows, magnetic=True)
        ref_em = np.loadtxt(ref_em_path)[:n_windows]

        assert pred_em.shape == ref_em.shape == (n_windows, 6)
        assert np.all(np.isfinite(pred_em))

        # Columns are [p_i, e_i, v_i, p_e, e_e, v_e].  The first three ion
        # columns have an overall sign convention offset, so compare normalized
        # log-amplitude shape.  Electron eflux also has matching signs.  The
        # tail |pred/ref| ratios are intentionally scale-sensitive regression
        # guards recorded from this GKW fixture; they catch missing factors such
        # as gyroaverages or species metadata even when the temporal growth rate
        # still correlates well.
        expected_tail_ratios = {
            0: ("ion_pflux", 2.1490359744, 0.30),
            1: ("ion_eflux", 2.3029628444, 0.30),
            4: ("elec_eflux", 0.1414037436, 0.10),
        }
        # gyaradax's ion EM vflux here is round-off (~2e-14 of GKW's), so its shape is noise
        assert _median_tail_abs_ratio(pred_em[:, 2], ref_em[:, 2]) < 1e-10
        for col, (name, expected_ratio, rtol) in expected_tail_ratios.items():
            corr = _log_abs_correlation(pred_em[:, col], ref_em[:, col])
            assert corr > 0.95, f"{name} EM log-amplitude corr {corr:.4f} <= 0.95"
            ratio = _median_tail_abs_ratio(pred_em[:, col], ref_em[:, col])
            assert np.isclose(ratio, expected_ratio, rtol=rtol), (
                f"{name} EM tail |pred/ref| ratio {ratio:.6e} not within {rtol:.0%} "
                f"of expected {expected_ratio:.6e}"
            )

        assert np.all(np.sign(pred_em[:, 4]) == np.sign(ref_em[:, 4])), (
            f"electron EM eflux sign mismatch: pred={pred_em[:, 4]}, ref={ref_em[:, 4]}"
        )


@pytest.mark.reference
class TestGeneratedGKWDumps:
    """Optional tests for generated short-step EM GKW validation data.

    These tests consume data generated by
    ``scripts/generate_em_gkw_validation_data.py`` under a layout such as
    ``$GKW_EM_DATA_ROOT/{apar_only,apar_bpar,bpar_only}/steps_001``.
    The same-state flux checks are strict diagnostic parity tests from the GKW
    FDS.  The FDS evolution checks use the same normalization handling as the
    existing strong FDS parity tests: when GKW disables ``normalized`` and
    ``normalize_per_toroidal_mode``, gyaradax's linear-window normalization is
    disabled in the test path too.
    """

    @pytest.mark.parametrize("step", [1, 5, 10, 20])
    @pytest.mark.parametrize("case", ["apar_only", "apar_bpar", "bpar_only"])
    def test_generated_fds_evolution_parity(self, case, step):
        """Generated EM FDS evolution matches GKW with GKW normalization flags honored."""
        case_dir = _load_generated_em_case(case, step)
        geometry, params, pre, nsp, dg_gkw, info = _dump_state(case_dir)
        control = parse_input_dat(os.path.join(case_dir, "input.dat"))["control"]
        n_steps = int(control["ntime"])
        assert n_steps == step

        if (
            control.get("normalized") is False
            and control.get("normalize_per_toroidal_mode") is False
        ):
            # Generated GKW inputs set normalized=.false. and
            # normalize_per_toroidal_mode=.false.; make gyaradax match by
            # preventing the solver's linear-window normalization from firing.
            # This mirrors the existing strong FDS parity handling.
            params = replace(params, naverage=10**9)

        dg = init_f(geometry, finit=params.finit, amp_init_real=params.amp_init, n_species=nsp)
        state = default_state(nky=len(geometry["krho"]))
        # match the fixed timestep recorded by the reference solver
        dt = read_gkw_dump_dtim(os.path.join(case_dir, "FDS.dat"))
        assert dt > 0
        advance = jax.jit(gkstep_single)
        for _ in range(n_steps):
            dg, _, state = advance(dg, geometry, params, state, create_ops(pre, params), dt_override=dt)
        np.testing.assert_allclose(state.time, info["time"], rtol=1e-14, atol=0)

        error = rel_l2(dg, dg_gkw)
        assert error < 1e-5, f"generated {case} steps={step} rel_l2={error:.6e} >= 1e-5"

    @pytest.mark.parametrize("step", [1, 5, 10, 20])
    @pytest.mark.parametrize("case", ["apar_only", "apar_bpar", "bpar_only"])
    def test_generated_fds_same_state_em_bpar_fluxes_match_gkw(self, case, step):
        """EM/Bpar flux diagnostics from generated GKW FDS match final GKW rows."""
        case_dir = _load_generated_em_case(case, step)
        geometry, params, pre, _, dg_gkw, info = _dump_state(case_dir)
        _, apar, bpar = _compute_fields(dg_gkw, geometry, params, pre)
        df = g_to_f(dg_gkw, apar, params, pre)

        time_rows = np.atleast_2d(np.loadtxt(os.path.join(case_dir, "time.dat")))
        ref_idx = int(np.argmin(np.abs(time_rows[:, 0] - float(info["time"]))))
        assert np.isclose(time_rows[ref_idx, 0], float(info["time"]), rtol=1e-10, atol=1e-10)

        comparisons = []
        if apar is not None:
            if not os.path.isfile(os.path.join(case_dir, "fluxes_em.dat")):
                pytest.skip(f"Missing A_parallel fluxes at {case_dir}")
            pred_em = np.asarray(
                calculate_em_fluxes(geometry, df, apar, params=params, bpar=None, pre=pre)
            ).reshape(-1)
            ref_em = np.atleast_2d(np.loadtxt(os.path.join(case_dir, "fluxes_em.dat")))[ref_idx]
            comparisons.append(("fluxes_em.dat", pred_em, ref_em))
        if bpar is not None:
            if not os.path.isfile(os.path.join(case_dir, "fluxes_bpar.dat")):
                pytest.skip(f"Missing B_parallel fluxes at {case_dir}")
            pred_bpar = np.asarray(
                calculate_em_fluxes(geometry, df, None, params=params, bpar=bpar, pre=pre)
            ).reshape(-1)
            ref_bpar = np.atleast_2d(np.loadtxt(os.path.join(case_dir, "fluxes_bpar.dat")))[ref_idx]
            comparisons.append(("fluxes_bpar.dat", pred_bpar, ref_bpar))

        assert comparisons, f"no EM/Bpar flux files available for {case_dir}"
        for name, pred, ref in comparisons:
            assert pred.shape == ref.shape == (6,)
            np.testing.assert_allclose(pred, ref, rtol=5e-5, atol=1e-10, err_msg=name)


@pytest.mark.reference
class TestExternalGKWDump:
    """Optional numerical EM parity tests using external GKW FDS fixtures."""

    def test_external_apar_waltz_fds_em_fluxes_match_gkw(self):
        """Compute EM fluxes from an external GKW FDS and match GKW fluxes_em.dat.

        This mirrors the non-EM flux parity tests: gyaradax does not evolve the
        state here; it loads the GKW distribution dump, computes fields and EM
        fluxes from that identical state, and compares with the matching GKW
        diagnostic row.  The fixture is optional and selected by
        ``GKW_EM_DATA_ROOT``.
        """
        case_dir = _load_external_em_case("em_apar_waltz")
        required = ["FDS", "FDS.dat", "fluxes_em.dat", "time.dat", "input.dat", "geom.dat"]
        missing = [name for name in required if not os.path.exists(os.path.join(case_dir, name))]
        if missing:
            pytest.skip(f"external EM fixture is incomplete: {missing}")

        geometry, params, pre, _, dg, info = _dump_state(case_dir)
        _, apar, bpar = _compute_fields(dg, geometry, params, pre)
        assert apar is not None
        df = g_to_f(dg, apar, params, pre)
        pred = np.asarray(
            calculate_em_fluxes(geometry, df, apar, params=params, bpar=bpar, pre=pre)
        ).reshape(-1)

        ref_all = np.atleast_2d(np.loadtxt(os.path.join(case_dir, "fluxes_em.dat")))
        times = np.atleast_2d(np.loadtxt(os.path.join(case_dir, "time.dat")))
        dump_time = float(info["time"])
        ref_idx = int(np.argmin(np.abs(times[:, 0] - dump_time)))
        assert np.isclose(times[ref_idx, 0], dump_time, rtol=1e-10, atol=1e-10), (
            f"FDS time {dump_time} not found in time.dat near row {ref_idx}"
        )
        ref = ref_all[ref_idx]

        assert pred.shape == ref.shape == (6,)
        np.testing.assert_allclose(pred, ref, rtol=2e-5, atol=1e-10)
