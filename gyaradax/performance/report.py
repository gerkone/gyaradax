"""Portable HTML with inline SVG and expandable work breakdowns."""

import json
import math
from html import escape


def _ms(ns):
    return "n/a" if ns is None else f"{ns / 1e6:,.3f}"


def _table(headers, rows):
    head = "".join(f"<th>{escape(key)}</th>" for key in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{escape(str(value))}</td>" for value in row) + "</tr>"
        for row in rows
    )
    return f"<div class=scroll><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


def _roofline(result):
    device = result["device"]
    gpu = device["fp64_tflops"]
    bw = device["hbm_gbs"] / 1000
    data = [
        (
            r["name"],
            r["useful_flops"] / r["unique_bytes"],
            r["useful_flops"] / r["activity_ns"] / 1000,
        )
        for r in result["families"]
        if r.get("activity_ns")
        and r["useful_flops"]
        and r["unique_bytes"]
        and "zolotarev_dmma" not in r["name"]
    ]
    if not data:
        return ""

    def bounds(values):
        return math.floor(math.log10(min(values))) - 1, math.ceil(math.log10(max(values))) + 1

    x0, x1 = bounds([gpu / bw, *[x for _, x, _ in data]])
    y0, y1 = bounds([gpu, bw * 10**x0, *[y for _, _, y in data]])

    def x(v):
        return 64 + 608 * (math.log10(v) - x0) / (x1 - x0)

    def y(v):
        return 256 - 228 * (math.log10(v) - y0) / (y1 - y0)

    chart = ['<svg viewBox="0 0 720 315" role="img" aria-label="FP64 roofline">']
    for i in range(x0, x1 + 1):
        a = x(10**i)
        chart.append(f'<path d="M{a},28V256"/><text x="{a}" y="277">{10**i:g}</text>')
    for i in range(y0, y1 + 1):
        b = y(10**i)
        chart.append(f'<path d="M64,{b}H672"/><text x="34" y="{b + 4}">{10**i:g}</text>')
    chart.append(f'<path class="roof" d="M64,{y(bw * 10**x0)}L{x(gpu / bw)},{y(gpu)}H672"/>')
    for i, (name, intensity, rate) in enumerate(data, 1):
        a, b = x(intensity), y(rate)
        chart.append(
            f"<g><title>{escape(name)} · {intensity:.2f} FLOP/B · {rate:.3f} TFLOP/s</title>"
            f'<circle cx="{a}" cy="{b}" r="8"/><text x="{a}" y="{b + 4}" fill="white">{i}</text></g>'
        )
    chart.append('<text x="366" y="306">Useful FP64 FLOP per unique byte</text></svg>')
    key = " &nbsp; ".join(f"{i} · {escape(name)}" for i, (name, _, _) in enumerate(data, 1))
    return (
        "<h2>Scalar FP64 throughput · TFLOP/s</h2><p>Activity times and logical footprints. "
        "Mixed tensor kernels are excluded. Hover for values.</p>"
        + "".join(chart)
        + f"<p>{key}</p>"
    )


def _details(label, obj):
    return f"<details><summary>{escape(label)}</summary><pre>{escape(json.dumps(obj, indent=2))}</pre></details>"


def _compositions(result):
    study = result["composition"]
    candidates = study["candidates"]
    (active,) = (r for r in candidates if r["current"])
    (sweep,) = active["resources"]
    resources = sweep.get("observed", sweep)
    best = study["best_rk4_ns"]
    out = [
        "<h2>Fusion and residency</h2>",
        (
            f"<p>Candidate launches require at least {study['min_blocks']} resident blocks per SM. "
            f"The current launches outside the update account for {_ms(study['fixed_ns'])} modeled ms. "
            "The vertical bars mark kernel boundaries.</p>"
        ),
    ]
    if study["exclude_spills"]:
        out.append(
            "<p>Known compiler spills exclude a candidate. Uncompiled variants have unknown spills.</p>"
        )
    out.append(
        _table(
            ["Modeled RK4 work", "ms"],
            [
                ["Ideal stage fusion", _ms(result["rk4"]["fused_ns"])],
                ["Lowest estimate passing the filters", _ms(best)],
                ["Current schedule", _ms(result["rk4"]["schedule_ns"])],
            ],
        )
    )
    if best is None:
        out.append("<p>No candidates pass the resource constraints.</p>")
    else:
        out.append(
            "<p><b>Lowest modeled work</b></p><ul>"
            + "".join(f"<li>{escape(name)}</li>" for name in study["best"])
            + "</ul>"
        )
    face = study["face_fusion"]
    if face:
        out.append("<h3>Trace and characteristic response in one block per face</h3>")
        if face["rejected"]:
            out.append(f"<p>{escape(face['rejected'])}</p>")
        else:
            decision = (
                "Included in the lowest estimate." if study["fuse_faces"] else "Kept separate."
            )
            out.append(
                f"<p>{_ms(face['separate_ns'])} ms separate, {_ms(face['combined_ns'])} ms fused. "
                f"The combined block uses {face['dynamic_bytes']:,} shared bytes, "
                f"with an estimated {face['resources']['registers']} registers/thread "
                f"({escape(face['source'])}). {decision} This mapping requires an inverse face map. "
                "The model omits changes to memory coalescing and barrier latency.</p>"
            )
            out.append(_details("Face resource estimates", face))
    out.append("<h3>Volume update</h3>")
    limits = resources["block_limits"]
    out.append(
        f"<p>Current sweep model uses {resources['threads']} threads, {resources['registers']} registers/thread "
        f"and {resources['allocated_shared_bytes']:,} allocated shared bytes per block including reservation. "
        f"Registers allow {limits['registers']} blocks per SM, shared memory allows {limits['shared']}. "
        f"Register headroom at this residency is {resources['register_headroom']} per thread. "
        f"The next block requires at most {resources['next_block_register_cap']} registers/thread "
        "and must also fit all other limits.</p>"
    )
    if sweep["compiler"]:
        code = sweep["compiler"]
        out.append(
            f"<p>ptxas reported {code['spill_store_bytes']} bytes of spill stores and "
            f"{code['spill_load_bytes']} bytes of spill loads. These are static compiler counts. "
            "Dynamic traffic and location inside or outside the loop require separate checks.</p>"
        )
    out.append(
        "<p>Columns below cover the update over four stages. Resources describe its volume "
        "launch. Occupancy filters candidates without scaling peak throughput. Schedule floors "
        "and live values estimate register demand. Only the current launch can use trace data.</p>"
    )
    table = []
    for row in sorted(
        candidates,
        key=lambda r: (
            bool(r["rejected"]),
            r.get("schedule_ns", math.inf),
            r.get("requested_bytes", math.inf),
        ),
    ):
        name = ("Current · " if row["current"] else "") + row["name"]
        if "resources" not in row:
            table.append([name, *(["n/a"] * 10), ", ".join(row["rejected"])])
            continue
        volume = next(r for r in row["resources"] if "volume" in r["operators"])
        r = volume.get("observed", volume)
        source = "trace" if "observed" in volume else volume["source"]
        table.append(
            [
                name,
                row["strips"] or "n/a",
                r["registers"],
                f"{r['dynamic_bytes'] / 1024:.1f}",
                r["resident_blocks"],
                f"{r['occupancy']:.1%}",
                source,
                f"{volume['compiler']['spill_store_bytes']}/{volume['compiler']['spill_load_bytes']}"
                if volume["compiler"]
                else "n/a",
                f"{row['requested_bytes'] / 1e9:.3f}",
                _ms(row["schedule_ns"]),
                _ms(row["uncached_ns"]),
                ", ".join(row["rejected"]) or "Pass",
            ]
        )
    out.append(
        _table(
            [
                "Composition",
                "Strips",
                "Regs",
                "Dynamic KiB",
                "Blocks/SM",
                "Occupancy",
                "Source",
                "Spill store/load B",
                "Requests GB",
                "Schedule ms",
                "No cache ms",
                "Filter",
            ],
            table,
        )
    )
    out.append(
        "<h3>Boundaries that require a different data mapping</h3><ul>"
        + "".join(
            f"<li><b>{escape(name)}</b> &nbsp; {escape(reason)}</li>"
            for name, reason in study["boundaries"].items()
        )
        + "</ul>"
    )
    out.append(_details("Operator dependencies", study["operators"]))
    out.append("<details><summary>Candidate allocations, barriers and buffers</summary>")
    for row in candidates:
        out.append(_details(row["name"], row))
    out.append("</details>")
    return "".join(out)


def render(result, previous=None):
    """Render a study and optionally a compatible reference study."""
    device = result["device"]
    shape = " × ".join(map(str, result["shape"]))
    title = escape(f"{result['scheme'].title()} · {device['name']}")
    fields = "φ" + (" + A∥" if result["apar"] else "") + (" + B∥" if result["bpar"] else "")
    source = "calibration" if result.get("calibration") else "device model"
    out = [
        """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CUDA stencil study</title><style>
body{margin:3em auto;max-width:1060px;padding:0 4%;font:16px/1.5 system-ui;color:#162f44}
h1{font-size:2.4em;margin:.2em 0} h2{margin:1.6em 0 .4em;font-size:1.35em}p,li{color:#455d70}
b{color:#087565}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{text-align:right;border-bottom:1px solid #dfe7ed;font-size:14px;padding:.65em;white-space:nowrap}
th{background:#e8f4f3}th:first-child,td:first-child{text-align:left}
.scroll,pre{overflow:auto}summary{cursor:pointer;color:#06695f;font-weight:600}
details{margin:.5em 0;padding:.6em 1em;background:#f2f6fa}pre{font-size:13px}
svg{max-width:780px;width:100%}svg path{stroke:#dbe4e9;fill:none}svg text{text-anchor:middle;font-size:12px}
svg .roof{stroke:#067463;stroke-width:3}circle{fill:#20568a}g:hover circle{fill:#b8490e}
</style><body><b>GYARADAX &nbsp; / &nbsp; CUDA STENCIL STUDY</b>""",
        (
            f"<h1>{title}</h1><p>{shape} &nbsp; · &nbsp; {fields} &nbsp; · &nbsp; "
            f"{escape(result['manifest']['collisions'])} collisions &nbsp; · &nbsp; linear RK4</p>"
        ),
        (
            f"<p>{device['fp64_tflops']:.3g} TFLOP/s scalar FP64 &nbsp; · &nbsp; "
            f"{device['hbm_gbs']:.4g} GB/s &nbsp; · &nbsp; {source}</p>"
        ),
        "<h2>Modeled work · ms</h2>",
    ]
    rows = [
        [f"Stage {i}", *(_ms(s[k]) for k in result["rk4"])]
        for i, s in enumerate(result["stages"], 1)
    ]
    rows.append(["RK4", *map(_ms, result["rk4"].values())])
    if previous:
        if (
            any(
                result[key] != previous[key]
                for key in ("scheme", "closure", "apar", "bpar", "device", "physics")
            )
            or tuple(result["shape"]) != tuple(previous["shape"])
            or result["manifest"]["collisions"] != previous["manifest"]["collisions"]
        ):
            raise ValueError("Revision comparison needs matching device, scheme, shape and physics")
        rows.append(["Reference", *(_ms(previous["rk4"][k]) for k in result["rk4"])])
    out.append(_table(["Scope", "Ideal fusion", "Per-kernel reuse", "Schedule", "No cache"], rows))
    out.append(
        "<p>These scenarios cover the listed operations. Ideal fusion retains private intermediates. "
        "Schedule assumes one HBM transfer per unique input or output. No cache charges all "
        "counted requests to HBM. Actual transfers depend on cache residency.</p>"
    )
    if "timing" in result:
        out.append(
            f"<p><b>Warmed whole step &nbsp; {_ms(result['timing']['median_ns'])} ms</b></p>"
        )
    out.append(_compositions(result))
    evidence = result["evidence"]
    out.append("<h2>Kernel families per step</h2>")
    if evidence["steps"]:
        out.append(
            f"<p>Mean over {evidence['steps']} traced steps. Gap is activity time minus "
            "the per-kernel reuse estimate. Overlap and omitted work limit interpretation.</p>"
        )
    out.append(
        _table(
            [
                "Family",
                "Unique GB",
                "Requested GB",
                "Reuse ms",
                "Activity ms",
                "Reuse / activity",
                "Gap ms",
            ],
            [
                [
                    r["name"],
                    f"{r['unique_bytes'] / 1e9:.4f}",
                    f"{r['requested_bytes'] / 1e9:.4f}",
                    _ms(r["reuse_ns"]),
                    _ms(r.get("activity_ns")),
                    f"{r['reuse_fraction']:.1%}" if "reuse_fraction" in r else "n/a",
                    _ms(r.get("gap_ns")),
                ]
                for r in result["families"]
            ],
        )
    )
    if previous:
        before = {row["name"]: row for row in previous["families"]}
        current = {row["name"]: row for row in result["families"]}
        comparison = []
        for name in dict.fromkeys([*current, *before]):
            a = before.get(name, {})
            b = current.get(name, {})
            delta = (
                b["activity_ns"] - a["activity_ns"]
                if "activity_ns" in a and "activity_ns" in b
                else None
            )
            comparison.append(
                [
                    name,
                    _ms(a.get("schedule_ns")),
                    _ms(b.get("schedule_ns")),
                    _ms(a.get("activity_ns")),
                    _ms(b.get("activity_ns")),
                    _ms(delta),
                ]
            )
        out.append("<h2>Revision comparison · ms per step</h2>")
        out.append(
            _table(
                ["Family", "Ref. schedule", "Schedule", "Ref. activity", "Activity", "Change"],
                comparison,
            )
        )
    final = evidence["output_field_launches"]
    if final and all(record["duration_ns"] is not None for record in final):
        duration = sum(record["duration_ns"] for record in final) / evidence["steps"]
        out.append(
            f"<p>Native output field moments used {_ms(duration)} ms per step after the fourth sweep. "
            "This time is separate from the four stage estimates.</p>"
        )
    out.append(_roofline(result))
    observed = []
    for row in result["families"]:
        for launch in row.get("observed_launches", ()):
            occupancy = launch.get("theoretical_occupancy")
            observed.append(
                [
                    row["name"],
                    *[
                        launch.get(key, "n/a")
                        for key in (
                            "grid",
                            "block",
                            "registers",
                            "static_shared_bytes",
                            "dynamic_shared_bytes",
                        )
                    ],
                    f"{occupancy:.2%}" if occupancy is not None else "n/a",
                ]
            )
    if observed:
        out.append("<h2>Observed launch variants</h2>")
        out.append(
            _table(
                [
                    "Family",
                    "Grid",
                    "Block",
                    "Regs/thread",
                    "Static B",
                    "Dynamic B",
                    "Theoretical occupancy",
                ],
                observed,
            )
        )
    out.append("<h2>Coverage and assumptions</h2><ul>")
    for note in evidence["warnings"] + result["limitations"]:
        out.append(f"<li>{escape(note)}</li>")
    out.append("</ul>")
    if evidence["counters"]:
        counters = []
        for row in result["families"]:
            if "counter_samples" not in row:
                continue
            values = [row["name"], row["counter_samples"]]
            for metric, scale, unit in (
                ("mean_dram_bytes", 1e-6, ""),
                ("mean_l2_bytes", 1e-6, ""),
                ("dram_bytes_amplification", 1, "×"),
                ("fp64_flops_amplification", 1, "×"),
                ("mean_occupancy", 100, "%"),
                ("mean_registers", 1, ""),
            ):
                values.append(f"{row[metric] * scale:.3g}{unit}" if metric in row else "n/a")
            counters.append(values)
        out.append(
            "<h2>Nsight Compute · launch means</h2><p>Ratios compare replay counters to the modeled "
            "footprint and useful scalar operations. Missing metrics are left blank.</p>"
        )
        out.append(
            _table(
                [
                    "Family",
                    "Samples",
                    "DRAM MB",
                    "L2 MB",
                    "DRAM / unique",
                    "FP64 / useful",
                    "Achieved occupancy",
                    "Regs/thread",
                ],
                counters,
            )
        )
    out.append(_details("Topology and launch manifest", result["manifest"]))
    for i, s in enumerate(result["stages"], 1):
        out.append(
            f"<details><summary>Stage {i} · operators, buffers and limiting resources</summary>"
        )
        for kernel in s["kernels"]:
            out.append(_details(f"{kernel['name']} · {kernel['schedule']['limiting']}", kernel))
        out.append("</details>")
    out.append("</body></html>")
    return "".join(out)
