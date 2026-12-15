"""Cross-code comparison of gyaradax against the reference runs of gerkone/gyaradax-tests.

Provides quantitative metrics for spectra, growth rates, flux averages,
and stationarity to complement the qualitative visual comparisons. References
are the ``nonlinear.json`` / ``linear.json`` diagnostics of the dataset, runs are
gyaradax output directories.
"""

import warnings

import numpy as np
from scipy import stats

from gyaradax.io.rundir import load_run, window_mask

# ---------------------------------------------------------------------------
# Stationarity tests (on potential energy or flux time series)
# ---------------------------------------------------------------------------


def integrated_autocorrelation_time(x, max_lag=None):
    """Estimate integrated autocorrelation time tau_int.

    tau_int = 1 + 2 * sum_{k=1}^{M} acf(k)

    where M is truncated when acf drops below a threshold or at max_lag.
    Returns tau_int (>= 1). The effective sample size is N / (2 * tau_int).
    """
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    if n < 10:
        return 1.0

    if max_lag is None:
        max_lag = min(n // 3, 500)

    xm = x - np.mean(x)
    var = np.var(x)
    if var < 1e-30:
        return 1.0

    tau = 1.0
    for k in range(1, max_lag + 1):
        acf_k = np.mean(xm[: n - k] * xm[k:]) / var
        if acf_k < 0.05:
            break
        tau += 2.0 * acf_k

    return max(tau, 1.0)


def standard_error(x):
    """Standard error of the mean with autocorrelation correction.

    Returns (mean, se, tau_int, n_eff).
    """
    x = np.asarray(x, dtype=np.float64)
    n = len(x)
    mu = float(np.mean(x))
    sigma = float(np.std(x, ddof=1)) if n > 1 else 0.0

    if n < 2 or sigma < 1e-30:
        return mu, 0.0, 1.0, float(n)

    tau = integrated_autocorrelation_time(x)
    n_eff = n / (2.0 * tau)
    se = sigma / np.sqrt(max(n_eff, 1.0))
    return mu, float(se), float(tau), float(n_eff)


def stationarity_test(x):
    """Test stationarity using ADF and KPSS.

    Returns dict with adf_stat, adf_pval, kpss_stat, kpss_pval, is_stationary.
    A series is deemed stationary if ADF rejects (p < 0.05) AND KPSS does not reject.
    """
    x = np.asarray(x, dtype=np.float64)
    if len(x) < 20:
        return {
            "adf_stat": np.nan,
            "adf_pval": np.nan,
            "kpss_stat": np.nan,
            "kpss_pval": np.nan,
            "is_stationary": False,
        }

    try:
        from statsmodels.tsa.stattools import adfuller
        from statsmodels.tsa.stattools import kpss as kpss_test
    except ImportError:
        return {
            "adf_stat": np.nan,
            "adf_pval": np.nan,
            "kpss_stat": np.nan,
            "kpss_pval": np.nan,
            "is_stationary": None,
            "note": "statsmodels not installed; install for ADF/KPSS tests",
        }

    try:
        adf_result = adfuller(x, autolag="AIC")
        adf_stat, adf_p = float(adf_result[0]), float(adf_result[1])
    except Exception:
        adf_stat, adf_p = np.nan, np.nan

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # p-value capped at the table edge
            kpss_result = kpss_test(x, regression="c", nlags="auto")
        kpss_stat, kpss_p = float(kpss_result[0]), float(kpss_result[1])
    except Exception:
        kpss_stat, kpss_p = np.nan, np.nan

    # stationary if ADF rejects non-stationarity AND KPSS does not reject stationarity
    is_stationary = not np.isnan(adf_p) and adf_p < 0.05 and not np.isnan(kpss_p) and kpss_p > 0.05

    return {
        "adf_stat": adf_stat,
        "adf_pval": adf_p,
        "kpss_stat": kpss_stat,
        "kpss_pval": kpss_p,
        "is_stationary": is_stationary,
    }


# ---------------------------------------------------------------------------
# Spectra metrics
# ---------------------------------------------------------------------------


def log_relative_l2(sim, ref, floor=1e-30):
    """Relative L2 error in log10-space, appropriate for log-scale quantities.

    ||log10(sim) - log10(ref)||_2 / ||log10(ref)||_2

    Spectra span orders of magnitude, so linear L2 is dominated by the peak.
    Log-space L2 weights all decades equally, matching visual perception on
    log-scale plots.
    """
    s = np.maximum(np.asarray(sim, dtype=np.float64), floor)
    r = np.maximum(np.asarray(ref, dtype=np.float64), floor)
    log_s = np.log10(s)
    log_r = np.log10(r)
    ref_norm = np.linalg.norm(log_r)
    if ref_norm < 1e-30:
        return np.nan
    return float(np.linalg.norm(log_s - log_r) / ref_norm)


def pearson_corr(sim, ref):
    """Pearson correlation between two spectral vectors.

    Returns (r, p_value).
    """
    if len(sim) < 3 or np.std(sim) < 1e-30 or np.std(ref) < 1e-30:
        return np.nan, np.nan
    r, p = stats.pearsonr(sim, ref)
    return float(r), float(p)


def ks_test_spectra(sim_spec, ref_spec):
    """KS statistic on normalized spectra (treated as discrete CDFs).

    Normalizes both spectra to sum to 1, constructs CDFs, and returns
    the max absolute CDF difference. No p-value: with discrete k-grids
    the asymptotic KS p-value is not meaningful; the statistic itself
    is a [0,1] distance metric (0 = identical shapes).

    Returns ks_statistic (float).
    """
    s = np.asarray(sim_spec, dtype=np.float64).copy()
    r = np.asarray(ref_spec, dtype=np.float64).copy()
    s = np.maximum(s, 0.0)
    r = np.maximum(r, 0.0)

    s_sum, r_sum = s.sum(), r.sum()
    if s_sum < 1e-30 or r_sum < 1e-30:
        return np.nan

    cdf_sim = np.cumsum(s / s_sum)
    cdf_ref = np.cumsum(r / r_sum)
    return float(np.max(np.abs(cdf_sim - cdf_ref)))


# ---------------------------------------------------------------------------
# Growth rate metrics
# ---------------------------------------------------------------------------


def growth_rate_stats(
    sim_growth_2d,
    ref_growth_2d,
    sim_ky_spec=None,
    ref_ky_spec=None,
    avg_window_sim=80,
    avg_window_ref=240,
):
    """Compute mean +/- std of time-averaged growth rate profiles.

    Scalar summaries are energy-weighted over ky modes (excluding zonal ky=0)
    to avoid noisy high-ky modes near the noise floor dominating the average.

    Parameters
    ----------
    sim_growth_2d : (n_runs, n_time, nky) or (n_time, nky) array
        Simulation growth rates.
    ref_growth_2d : (n_time, nky) array or None
        Reference growth rates.
    sim_ky_spec : (nky,) array or None
        Time-averaged ky spectrum from sim, used as energy weights.
    ref_ky_spec : (nky,) array or None
        Time-averaged ky spectrum from ref, used as energy weights.
    avg_window_sim, avg_window_ref : int
        Number of trailing windows to average over.

    Returns
    -------
    dict with sim_mean, sim_std (per-ky), ref_mean, ref_std (per-ky),
    and energy-weighted scalar summaries.
    """
    sim = np.asarray(sim_growth_2d)
    if sim.ndim == 2:
        sim = sim[np.newaxis]  # (1, n_time, nky)

    n_runs, n_time, nky = sim.shape
    w_sim = min(avg_window_sim, n_time)

    # per-run time average -> (n_runs, nky), then stats across runs
    per_run = np.mean(sim[:, -w_sim:, :], axis=1)  # (n_runs, nky)
    sim_mean = np.mean(per_run, axis=0)  # (nky,)
    sim_std = np.std(per_run, axis=0) if n_runs > 1 else np.std(sim[0, -w_sim:, :], axis=0)

    # energy-weighted scalar summary (skip ky=0 zonal mode)
    def _weighted_scalar(profile, weights):
        w = np.asarray(weights).copy()
        w[0] = 0.0  # exclude zonal mode
        w_sum = w.sum()
        if w_sum < 1e-30:
            return float(np.mean(profile[1:]))
        return float(np.average(profile, weights=w))

    sim_weights = sim_ky_spec if sim_ky_spec is not None else np.ones(nky)
    sim_scalar = _weighted_scalar(sim_mean, sim_weights)
    sim_std_scalar = _weighted_scalar(sim_std, sim_weights)

    result = {
        "sim_mean": sim_mean,
        "sim_std": sim_std,
        "sim_scalar_mean": sim_scalar,
        "sim_scalar_std": sim_std_scalar,
    }

    if ref_growth_2d is not None:
        ref = np.asarray(ref_growth_2d)
        w_ref = min(avg_window_ref, ref.shape[0])
        ref_avg = ref[-w_ref:]
        ref_mean = np.mean(ref_avg, axis=0)
        ref_std = np.std(ref_avg, axis=0)

        ref_weights = ref_ky_spec if ref_ky_spec is not None else np.ones(ref_mean.shape[0])
        ref_scalar = _weighted_scalar(ref_mean, ref_weights)
        ref_std_scalar = _weighted_scalar(ref_std, ref_weights)

        result.update(
            {
                "ref_mean": ref_mean,
                "ref_std": ref_std,
                "ref_scalar_mean": ref_scalar,
                "ref_scalar_std": ref_std_scalar,
            }
        )

    return result


# ---------------------------------------------------------------------------
# Flux comparison (with autocorrelation-corrected standard error)
# ---------------------------------------------------------------------------


def flux_comparison(sim_ts, ref_ts):
    """Compare flux time series using autocorrelation-corrected standard error.

    Per time series: compute mu +/- SE (accounting for autocorrelation via
    integrated autocorrelation time). Then Z-test on |mu_sim - mu_ref|.

    Parameters
    ----------
    sim_ts : 1D array — flux time series from simulation (last avg_sim windows).
    ref_ts : 1D array — flux time series from reference (last avg_ref windows).

    Returns
    -------
    dict with sim_mean, sim_se, ref_mean, ref_se, z_score, z_pval, rel_diff.
    """
    sim_mu, sim_se, _, _ = standard_error(sim_ts)
    ref_mu, ref_se, _, _ = standard_error(ref_ts)

    # SE of the difference and Z-test
    se_diff = float(np.sqrt(sim_se**2 + ref_se**2))
    if se_diff > 1e-30:
        z = abs(sim_mu - ref_mu) / se_diff
        z_p = float(2.0 * (1.0 - stats.norm.cdf(z)))  # two-sided
    else:
        z, z_p = 0.0, 1.0

    # relative difference
    denom = max(abs(ref_mu), 1e-30)
    rel_diff = abs(sim_mu - ref_mu) / denom

    return {
        "sim_mean": sim_mu,
        "sim_se": sim_se,
        "ref_mean": ref_mu,
        "ref_se": ref_se,
        "se_diff": se_diff,
        "z_score": float(z),
        "z_pval": float(z_p),
        "rel_diff": float(rel_diff),
    }


# ---------------------------------------------------------------------------
# Per-configuration comparison (master function)
# ---------------------------------------------------------------------------


FLUX_NAMES = ("particle", "heat", "momentum")
FLUX_KEYS = ("pflux", "eflux", "vflux")


def run_window(run_time, ref):
    """Return the physical reference interval only when the run spans it."""
    t0, t1 = ref["average"]["window"]
    t = np.asarray(run_time)
    if (
        t.ndim != 1
        or not t.size
        or not np.isfinite(t).all()
        or np.any(np.diff(t) <= 0)
        or not t0 < t1
        or t[0] > t0 + 1e-6
        or t[-1] < t1 - 1e-6
        or not window_mask(t, (t0, t1)).any()
    ):
        return None
    return t0, t1


def spectrum_scores(sim, ref):
    r, p = pearson_corr(sim, ref)
    return {
        "ks_stat": ks_test_spectra(sim, ref),
        "pearson_r": r,
        "pearson_p": p,
        "log_rel_l2": log_relative_l2(sim, ref),
    }


def compare_config(sim_dirs, ref, species=0):
    """Run all statistical comparisons for one configuration group.

    Parameters
    ----------
    sim_dirs : list of str
        Paths to gyaradax output directories (one or more runs of the same config).
    ref : dict
        Reference ``nonlinear.json`` of the case.
    species : int
        Species index of the flux comparison.

    Returns
    -------
    dict with all comparison results, or None when no run reaches the reference window.
    """
    rt = np.asarray(ref["time"])
    rwin = run_window(rt, ref)
    runs = [
        r
        for r in map(load_run, sim_dirs)
        if "fluxes" in r and run_window(r["time"], ref) is not None
    ]
    if not runs or rwin is None:
        return None
    rmask = window_mask(rt, rwin)
    results = {}

    def samples(key):
        for run in runs:
            if key not in run:
                continue
            t = run.get(key + "_time", run["time"])
            if run_window(t, ref) is not None and len(t) == len(run[key]):
                yield run[key][window_mask(t, rwin)]

    # Test one contiguous spectrum history over the same physical interval as the scores.
    ky = next(samples("ky_spec"), None)
    if ky is not None:
        results["stationarity"] = stationarity_test(np.sum(ky, axis=1))

    def sim_avg(key):
        per_run = [np.mean(values, axis=0) for values in samples(key)]
        return np.mean(per_run, axis=0) if per_run else None

    sim_ky_avg = sim_avg("ky_spec")
    sim_kx_avg = sim_avg("kx_spec")
    ref_ky_spec = np.mean(np.asarray(ref["ky_spectrum"])[rmask], axis=0)
    ref_kx_spec = np.mean(np.asarray(ref["kx_spectrum"])[rmask], axis=0)
    for key, sim_spec, ref_spec in (
        ("ky_spec", sim_ky_avg, ref_ky_spec),
        ("kx_spec", sim_kx_avg, ref_kx_spec),
    ):
        if sim_spec is not None and len(sim_spec) == len(ref_spec):
            results[key] = spectrum_scores(sim_spec, ref_spec)

    growth_runs = list(samples("growth"))
    if growth_runs and "growth" in ref:
        n = min(len(g) for g in growth_runs)
        ref_growth = np.asarray(ref["growth"])[rmask]
        results["growth"] = growth_rate_stats(
            np.stack([g[-n:] for g in growth_runs]),
            ref_growth,
            sim_ky_spec=sim_ky_avg,
            ref_ky_spec=ref_ky_spec,
            avg_window_sim=n,
            avg_window_ref=len(ref_growth),
        )

    sp = ref["species"][species]
    sim_windows = np.concatenate([r["fluxes"][window_mask(r["time"], rwin), species] for r in runs])
    for i, (name, key) in enumerate(zip(FLUX_NAMES, FLUX_KEYS)):
        ref_ts = np.asarray(ref["fluxes"][sp][name])[rmask]
        # zero by construction, e.g. the particle flux with adiabatic electrons
        if np.abs(ref_ts).max() <= 1e-12:
            continue
        results[key] = flux_comparison(sim_windows[:, i], ref_ts)
    return results


def compare_linear(sim_dir, ref, min_fraction=0.25):
    """Growth rates at the end of a linear run against the converged reference, per ky.

    The summary covers the ky whose reference growth rate exceeds ``min_fraction`` of
    the maximum; marginal and damped ky converge slowly and are less well defined.
    """
    run = load_run(sim_dir, ("growth",))
    if "growth" not in run:
        return None
    sim, end = run["growth"][-1], float(run["growth_time"][-1])
    gamma = np.asarray(ref["gamma"])
    mask = gamma > min_fraction * gamma.max()
    rel = np.abs(sim - gamma) / np.maximum(np.abs(gamma), 1e-12)
    return {
        "ky": np.asarray(ref["ky"]),
        "sim_gamma": sim,
        "ref_gamma": gamma,
        "rel_diff": rel,
        "max_rel_diff": float(rel[mask].max()) if mask.any() else float("nan"),
        "t_end": end,
    }
