from dataclasses import asdict

import numpy as np
import pytest

from verification import wave_theory as wt


def test_campaign_plan():
    from verification.wave_run import window
    from workflows.waves import plan

    runs = list(plan())
    assert len({name for name, _, _ in runs}) == len(runs)
    assert {args.case for _, args, _ in runs} == set(wt.CASES)
    groups = {}
    for name, args, steps in runs:
        label, tag = name.split("/")
        groups.setdefault(label, []).append((tag, args, steps))
        if args.case != "N1":
            window(wt.model(args.case, beta=args.beta), {"nvpar": args.nvpar, "vpmax": 4.0})
    for group in groups.values():
        spatial = [
            (a, n) for tag, a, n in group if tag.startswith("s") and not tag.startswith("sub")
        ]
        assert len({(a.nvpar, a.nmu, n) for a, n in spatial}) == 1
        assert len({(a.ns, a.damping, a.strength) for a, _ in spatial}) == 15
        for axis in ("nvpar", "nmu", "substeps"):
            base = next(item for item in group if item[0] == "s24-upwind0.1")
            series = [base] + [item for item in group if item[0].startswith(axis)]
            assert len({n if axis == "substeps" else getattr(a, axis) for _, a, n in series}) == 3
            assert (
                len(
                    {
                        tuple((k, v) for k, v in dict(vars(a), substeps=n).items() if k != axis)
                        for _, a, n in series
                    }
                )
                == 1
            )


def test_campaign_rejects_mismatched_timestep():
    import json

    from verification.wave_run import window
    from workflows.waves import plan, verify

    _, args, n = next(plan())
    meta = {
        "grid": {"ns": args.ns, "nvpar": args.nvpar, "nmu": args.nmu, "vpmax": 4.0},
        "model": json.loads(json.dumps(asdict(wt.model(args.case, beta=args.beta)))),
        "dt": 0.1 / n,
        "substeps": n,
        "parallel_closure": "sbp_4_2_linked",
        "sbp_damping": args.damping,
        "disp_par": args.strength,
        "precision": "fp64",
    }
    start, end, rec = window(wt.model(args.case, beta=args.beta), meta["grid"])
    meta.update(fit_start=start, t_rec=rec, dt=end / 240 / n)
    data = {"meta": meta, "t": np.linspace(0, end, 241)}
    verify(data, args, n)
    meta["linear_dt_limit"] = end / 240 / (n - 0.5) / args.safety
    verify(data, args, None)
    meta["linear_dt_limit"] *= 2
    with pytest.raises(ValueError, match="step count"):
        verify(data, args, None)
    meta["dt"] *= 2
    with pytest.raises(ValueError, match="campaign plan"):
        verify(data, args, n)
    # Internally consistent spacing can still omit half the planned observations.
    data["t"] = data["t"][::2]
    with pytest.raises(ValueError, match="campaign plan"):
        verify(data, args, n)
