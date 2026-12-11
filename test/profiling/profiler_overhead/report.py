# Copyright 2020-2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0

"""Merge one or more result dirs (from runner.py run) into report.md, results.csv, bubble.csv and charts.

python report.py results/xpu [results/ref] -o report/
"""

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path

SIZES = "sml"
# Same as in runner.py; report.py must not import runner.py, which needs torch.
ISOLATED = ["s", "m", "l"]
# Categorical slots 1-2 of the dataviz reference palette (validated for CVD separation), by label index.
COLORS = ["#257de0", "#f47230"]
MARKERS = ["o", "s"]


def load(path):
    # One result dir written by runner.py run.
    d = Path(path)
    res = json.loads((d / "results.json").read_text())
    return {
        "dir": str(d),
        "env": json.loads((d / "env.json").read_text()),
        "shapes": json.loads((d / "shapes.json").read_text()),
        **res,
    }


def rows_for(res, label):
    """Flat rows (one per op, scenario and size) with medians over repeats; skipped sizes get a status row."""
    rows = []
    for op, pf in res["plan"].items():
        runs = res["runs"][op]
        pairs = list(zip(runs["cpu_only"], runs["device"]))
        for c, s in pf["sizes"].items():
            if s["status"] != "ok" or not pairs:
                rows.append(
                    {
                        "backend": label,
                        "op": op,
                        "scenario": c,
                        "size": c,
                        "knob": s["knob"],
                        "dtype": pf["dtype"],
                        "status": s["status"] if s["status"] != "ok" else "not run",
                        "notes": s["reason"] if s["status"] != "ok" else "partial run",
                    }
                )
        for scen in pf["scenarios"] if pairs else []:
            wall = [
                d["scenarios"][scen]["wall_per_step_us"]
                - cpu["scenarios"][scen]["wall_per_step_us"]
                for cpu, d in pairs
            ]
            flush = [d["scenarios"][scen]["flush_ms"] for _, d in pairs]
            for c in dict.fromkeys(scen):

                def per(mode_run, field):
                    return mode_run["scenarios"][scen]["per_size"][c][field]

                host_cpu = [per(cpu, "host_total_us") for cpu, _ in pairs]
                host_dev = [per(d, "host_total_us") for _, d in pairs]
                over = [b - a for a, b in zip(host_cpu, host_dev)]
                s = pf["sizes"][c]
                notes = list(s["flags"]) + (
                    ["dtype fallback"] if pf["dtype_fallback"] else []
                )
                med_cpu = statistics.median(host_cpu)
                dev = [
                    per(d, "device_us")
                    for _, d in pairs
                    if per(d, "device_us") is not None
                ]
                device_us = statistics.median(dev) if dev else None
                correlated = min(per(d, "device_correlated") for _, d in pairs)
                if correlated < 0.99:
                    notes.append(
                        f"device time from {100 * correlated:.0f}% of calls (kernel not correlated to op)"
                    )
                lo, hi = res["shapes"]["targets_us"][c]
                if device_us is not None and not lo <= device_us <= hi:
                    notes.append(f"device time outside the {lo}-{hi} us target")
                rows.append(
                    {
                        "backend": label,
                        "op": op,
                        "scenario": scen,
                        "size": c,
                        "knob": s["knob"],
                        "shape": "x".join(map(str, s["shape"])),
                        "dtype": pf["dtype"],
                        "device_us": device_us,
                        "device_correlated": correlated,
                        "host_cpu_only_us": med_cpu,
                        "host_device_us": statistics.median(host_dev),
                        "overhead_us": statistics.median(over),
                        "overhead_pct": 100 * statistics.median(over) / med_cpu,
                        "overhead_min": min(over),
                        "overhead_max": max(over),
                        "wall_overhead_us": statistics.median(wall),
                        "flush_ms": statistics.median(flush),
                        "repeats": len(pairs),
                        "status": "ok",
                        "notes": "; ".join(notes),
                    }
                )
    return rows


def f(x, nd=1):
    # Number format for tables.
    return "n/a" if x is None else f"{x:.{nd}f}"


def table(header, rows):
    # Markdown table.
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(x) for x in r) + " |" for r in rows]
    return "\n".join(out)


def find(rows, backend, op, scen, size):
    return next(
        (
            r
            for r in rows
            if (r["backend"], r["op"], r["scenario"], r["size"])
            == (backend, op, scen, size)
        ),
        None,
    )


def summary(rows, labels, ops):
    # Isolated overhead per op and size, and the largest gap between backends.
    lines, gaps = [], []
    for op in ops:
        parts = []
        for c in SIZES:
            vals = [find(rows, b, op, c, c) for b in labels]
            if not all(v and v["status"] == "ok" for v in vals):
                bad = next((v for v in vals if v and v["status"] != "ok"), None)
                parts.append(f"{c}: {bad['status'] if bad else 'not run'}")
                continue
            over = [v["overhead_us"] for v in vals]
            txt = " vs ".join(f"{o:.1f}" for o in over)
            if len(over) == 2 and over[1] > 0:
                txt += f" ({over[0] / over[1]:.1f}x)"
            gap = abs(over[0] - over[1]) if len(over) == 2 else over[0]
            gaps.append((gap, op, c, vals))
            parts.append(f"{c} {txt}")
        lines.append(
            f"- **{op}** overhead us ({' vs '.join(labels)}): " + ", ".join(parts)
        )
    if gaps:
        _, op, c, vals = max(gaps, key=lambda g: g[0])
        if len(vals) == 1:
            lines.append(
                f"- Largest isolated overhead: {op} size {c}, {vals[0]['overhead_us']:.1f} us per call "
                f"({vals[0]['overhead_pct']:.0f}% of the cpu_only host latency)."
            )
        else:
            lines.append(
                f"- Largest difference: {op} size {c}, {labels[0]} {vals[0]['overhead_us']:.1f} us vs {labels[1]} "
                f"{vals[1]['overhead_us']:.1f} us per call."
            )
    return lines


def setup_section(results, labels):
    # Environments side by side; mismatches that affect comparability become caveats.
    def repeats(res):
        if res.get("complete") is not False:
            return res["args"]["repeats"]
        lists = [
            runs
            for op, modes in res["runs"].items()
            if res["plan"][op]["scenarios"]
            for runs in modes.values()
        ]
        lists += [
            runs
            for bursts in (res.get("bubble") or {}).get("runs", {}).values()
            for modes in bursts.values()
            for runs in modes.values()
        ]
        done = min((len(x) for x in lists), default=0)
        return f"{done} of {res['args']['repeats']} complete"

    def bubble_schedule(res):
        scheds = {
            burst: modes["device"][0]["schedule"]
            for bursts in (res.get("bubble") or {}).get("runs", {}).values()
            for burst, modes in bursts.items()
            if modes["device"]
        }
        return (
            "; ".join(
                f"burst {b}: " + ", ".join(f"{k}={v}" for k, v in sc.items())
                for b, sc in sorted(scheds.items(), key=lambda x: int(x[0]))
            )
            or "n/a"
        )

    def device_runs(res):
        yield from (d for runs in res["runs"].values() for d in runs["device"])
        for bursts in (res.get("bubble") or {}).get("runs", {}).values():
            yield from (d for modes in bursts.values() for d in modes["device"])

    def libs(res):
        return sorted({lib for d in device_runs(res) for lib in d["profiler_libs"]})

    def versions(res):
        return sorted(
            {
                d["profiler_version"]
                for d in device_runs(res)
                if d.get("profiler_version")
            }
        )

    fields = [
        (
            "device",
            lambda r: f"{r['env']['device_name']} (x{r['env']['device_count']})",
        ),
        ("CPU", lambda r: r["env"]["host"]["cpu_model"]),
        ("nproc", lambda r: r["env"]["host"]["nproc"]),
        ("pinning", lambda r: r["pinning"]),
        ("cgroup cpu.max", lambda r: r["env"]["host"]["cgroup_cpu_max"]),
        ("CPU governor", lambda r: r["env"]["host"]["cpu_governor"]),
        ("torch", lambda r: f"{r['env']['torch']} ({r['env']['torch_git'][:12]})"),
        ("driver", lambda r: r["env"]["driver"]),
        ("profiling library", lambda r: ", ".join(versions(r)) or "n/a"),
        ("profiler libs", lambda r: "<br>".join(libs(r))),
        ("shapes calibrated on", lambda r: r["shapes"]["calibrated_on"]["device_name"]),
        ("match", lambda r: r["args"]["match"]),
        ("schedule", lambda r: ", ".join(f"{k}={v}" for k, v in r["schedule"].items())),
        ("bubble schedule", bubble_schedule),
        ("repeats", repeats),
    ]
    vals = {name: [str(fn(r)) for r in results] for name, fn in fields}
    out = [table(["", *labels], [[name, *v] for name, v in vals.items()])]
    caveats = []
    if len(results) > 1:
        for name in [
            "CPU",
            "nproc",
            "CPU governor",
            "pinning",
            "torch",
            "schedule",
            "repeats",
            "match",
        ]:
            if len(set(vals[name])) > 1:
                caveats.append(
                    f"{name} differs: "
                    + " vs ".join(f"{b}={v}" for b, v in zip(labels, vals[name]))
                )
    for b, r in zip(labels, results):
        quota = r["env"]["host"]["cgroup_cpu_max"]
        if quota and not quota.startswith("max"):
            caveats.append(
                f"{b}: CPU quota {quota} (throttling can inflate host latency)"
            )
        if r["args"].get("quick"):
            caveats.append(f"{b}: --quick schedule, not the full active=10200")
    if caveats:
        out.append("\n**Caveats**\n\n" + "\n".join(f"- {c}" for c in caveats))
    return "\n".join(out)


def isolated_section(rows):
    # One row per backend, op and size for the isolated scenarios.
    header = [
        "backend",
        "op",
        "size",
        "shape",
        "device time (us)",
        "host lat cpu_only (us)",
        "host lat device (us)",
        "overhead (us)",
        "overhead (%)",
        "spread (us)",
        "wall/step overhead (us)",
        "flush (ms)",
        "notes",
    ]
    body = []
    for r in sorted(
        (r for r in rows if r["scenario"] in ISOLATED),
        key=lambda r: (r["backend"], r["op"], SIZES.index(r["size"])),
    ):
        if r["status"] != "ok":
            body.append(
                [
                    r["backend"],
                    r["op"],
                    r["size"],
                    f"knob {r['knob']}",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    f"**{r['status']}**: {r['notes']}",
                ]
            )
            continue
        body.append(
            [
                r["backend"],
                r["op"],
                r["size"],
                f"{r['shape']} {r['dtype']}",
                f(r["device_us"], 2),
                f(r["host_cpu_only_us"]),
                f(r["host_device_us"]),
                f(r["overhead_us"]),
                f(r["overhead_pct"], 0),
                f"{f(r['overhead_min'])}-{f(r['overhead_max'])}",
                f(r["wall_overhead_us"]),
                f(r["flush_ms"], 0),
                r["notes"],
            ]
        )
    return table(header, body)


def ordering_section(rows, labels, ops):
    # Per-size overhead in each ordering vs isolated.
    out = []
    for b in labels:
        for op in ops:
            scens = list(
                dict.fromkeys(
                    r["scenario"]
                    for r in rows
                    if r["backend"] == b
                    and r["op"] == op
                    and r["status"] == "ok"
                    and r["scenario"] not in ISOLATED
                )
            )
            if not scens:
                continue
            iso = {c: find(rows, b, op, c, c) for c in SIZES}
            body = [
                [
                    "isolated",
                    *(
                        f(iso[c]["overhead_us"])
                        if iso[c] and iso[c]["status"] == "ok"
                        else ""
                        for c in SIZES
                    ),
                ]
            ]
            for scen in scens:
                cells = []
                for c in SIZES:
                    r = find(rows, b, op, scen, c)
                    if not r:
                        cells.append("")
                        continue
                    i = iso[c]
                    spread = i["overhead_max"] - i["overhead_min"]
                    cell = f(r["overhead_us"])
                    differs = (
                        i["repeats"] > 1
                        and abs(r["overhead_us"] - i["overhead_us"]) > 2 * spread
                    )
                    cells.append(f"**{cell}**" if differs else cell)
                body.append([scen, *cells])
            out.append(
                f"**{b} {op}**: overhead (us) per size; bold = differs from isolated by more than 2x the isolated "
                "spread (needs >1 repeat)\n\n" + table(["order", *SIZES], body)
            )
    return "\n\n".join(out)


def compare_section(rows, labels):
    # Matched cases (same op, scenario, size) of the two backends next to each other.
    a, b = labels
    body = []
    for r in rows:
        if r["backend"] != a or r["status"] != "ok":
            continue
        o = find(rows, b, r["op"], r["scenario"], r["size"])
        if not o or o["status"] != "ok":
            continue
        ratio = (
            f"{r['overhead_us'] / o['overhead_us']:.2f}" if o["overhead_us"] > 0 else ""
        )
        shape = (
            r["shape"]
            if r["shape"] == o["shape"]
            else f"{r['shape']} vs {o['shape']} (differs)"
        )
        if r["dtype"] != o["dtype"]:
            shape += f", {r['dtype']} vs {o['dtype']} (differs)"
        body.append(
            [
                r["op"],
                r["scenario"],
                r["size"],
                shape,
                f(r["device_us"], 2),
                f(o["device_us"], 2),
                f(r["overhead_us"]),
                f(o["overhead_us"]),
                ratio,
            ]
        )
    return table(
        [
            "op",
            "order",
            "size",
            "shape",
            f"{a} device (us)",
            f"{b} device (us)",
            f"{a} overhead (us)",
            f"{b} overhead (us)",
            f"ratio {a}/{b}",
        ],
        body,
    )


def bubble_rows(results, labels):
    """Per backend and burst length: medians over repeats of the bubble metrics."""
    rows = []
    for res, b in zip(results, labels):
        bub = res.get("bubble") or {}
        for variant, burst, modes in (
            (v, b_, m) for v, bs in bub.get("runs", {}).items() for b_, m in bs.items()
        ):
            if not all(modes.values()):
                rows.append(
                    {
                        "backend": b,
                        "variant": variant,
                        "burst": int(burst),
                        "ops": ",".join(bub["ops"]),
                        "not_run": True,
                    }
                )
                continue
            # A partial run can leave modes with different repeat counts.
            k = min(len(runs) for runs in modes.values())
            modes = {m: runs[:k] for m, runs in modes.items()}
            dev = modes["device"]
            tr = {
                k: statistics.median(d["trace"][k] for d in modes["device"])
                for k in modes["device"][0]["trace"]
            }
            n = tr["kernels_per_step"]
            old = any(
                (d.get("bubble_version") or 1) < 2
                for runs in modes.values()
                for d in runs
            )
            row = {
                "backend": b,
                "variant": variant,
                "burst": int(burst),
                "ops": ",".join(bub["ops"]),
                "queued_frac": min(
                    (
                        d["queued_frac"]
                        for runs in modes.values()
                        for d in runs
                        if d["queued_frac"] is not None
                    ),
                    default=None,
                ),
                "old_version": old,
                **tr,
            }
            for m, runs in modes.items():
                row[f"launch_{m}_us"] = statistics.median(d["launch_us"] for d in runs)
                # Kernel plus gap per kernel, from device events only.
                row[f"slot_{m}_us"] = statistics.median(
                    d["span_us"] / (n - 1) for d in runs
                )
                row[f"span_p90_{m}_us"] = statistics.median(
                    d["span_p90_us"] for d in runs
                )
                # Real gap: device span of the burst minus its kernel time, paired per repeat
                # with the device-mode trace; the span holds the n-1 gaps between its kernels.
                row[f"gap_{m}_us"] = statistics.median(
                    (d["span_us"] - t["trace"]["busy_us"]) / (n - 1)
                    for d, t in zip(runs, dev)
                )
            row["added_device_us"] = row["slot_device_us"] - row["slot_cpu_only_us"]
            row["added_total_us"] = row["slot_device_us"] - row["slot_off_us"]
            rows.append(row)
    return rows


def bubble_section(brows, labels):
    not_run = [r for r in brows if r.get("not_run")]
    brows = [r for r in brows if not r.get("not_run")]
    if not brows and not not_run:
        return ["No kernel bubble results.", ""]
    md = [
        "Every step launches a burst of tiny kernels back-to-back (no sync in between), then syncs once. "
        "`launch`: the burst starts on an idle device, so each kernel waits for the host to launch it and the "
        "gap follows the host launch cost. `queued`: a long GEMM runs first, the host enqueues the whole burst "
        "meanwhile and the kernels run straight from the queue, so only gaps made on the device side remain. "
        "Slot = device-event span from the end of the burst's first kernel to the end of its last, "
        "/ (kernels - 1): kernel plus gap per kernel, from device events only, so slot(device) - slot(cpu_only) "
        "is what recording device activity adds per kernel and slot(device) - slot(off) what the whole "
        "profiler adds (device activity plus CPU-side op recording). Real gap = slot minus the mean kernel time from "
        "the device-mode trace of the same repeat (assumes the profiler does not change kernel durations). "
        "Trace gap = the burst's mean gap in the device-mode trace, per step (median over steps), and its "
        "p90 over all gaps. Trace error = (device-event span - trace span) / (kernels - 1), per step: "
        "how much time per gap the trace leaves out (negative: the trace shows more); shown for `queued` "
        "only, because in `launch` the events complete when the host submits them, not when the "
        "neighboring kernels end. `queued` rows use only the steps where the host got ahead. "
        "Launch = host time per launch in the burst loop. Medians over repeats.",
        "",
        table(
            [
                "backend",
                "variant",
                "burst",
                "ops",
                "kernel (us)",
                "launch off / cpu_only / device (us)",
                "slot off / cpu_only / device (us)",
                "real gap off / cpu_only / device (us)",
                "trace gap / p90 (us)",
                "trace error (us)",
                "notes",
            ],
            [
                [
                    r["backend"],
                    r["variant"],
                    r["burst"],
                    r["ops"],
                    f(r["kernel_us"], 2),
                    " / ".join(
                        f(r[f"launch_{m}_us"]) for m in ("off", "cpu_only", "device")
                    ),
                    " / ".join(
                        f(r[f"slot_{m}_us"], 2) for m in ("off", "cpu_only", "device")
                    ),
                    " / ".join(
                        f(r[f"gap_{m}_us"], 2) for m in ("off", "cpu_only", "device")
                    ),
                    f"{f(r.get('gap_step_us'), 2)} / {f(r['gap_p90_us'], 2)}",
                    f(r.get("error_us"), 2) if r["variant"] == "queued" else "n/a",
                    "; ".join(
                        (
                            [
                                "no step was queued, so these are launch-bound numbers over all steps; raise "
                                "--head-us-per-kernel"
                            ]
                            if r["variant"] == "queued" and r["queued_frac"] == 0
                            else [
                                f"host ahead in only {r['queued_frac']:.0%} of steps (metrics use those steps); "
                                "raise --head-us-per-kernel"
                            ]
                            if r["variant"] == "queued"
                            and r["queued_frac"] is not None
                            and r["queued_frac"] < 1
                            else []
                        )
                        + (
                            [
                                "measured by an older version of the scenario; not comparable"
                            ]
                            if r["old_version"]
                            else []
                        )
                    ),
                ]
                for r in brows
            ],
        ),
        "",
    ]
    if len(labels) == 2:
        for variant, burst in sorted({(r["variant"], r["burst"]) for r in brows}):
            a, b = (
                next(
                    (
                        r
                        for r in brows
                        if (r["backend"], r["variant"], r["burst"])
                        == (x, variant, burst)
                    ),
                    None,
                )
                for x in labels
            )
            if a and b:
                md.append(
                    f"- {variant}, burst {burst}: time per kernel added by device activity (device - cpu_only) "
                    f"{labels[0]} {f(a['added_device_us'], 2)} us vs {labels[1]} {f(b['added_device_us'], 2)} us; "
                    f"by the whole profiler (device - off) {f(a['added_total_us'], 2)} vs "
                    f"{f(b['added_total_us'], 2)} us"
                    + (
                        f"; trace error {f(a.get('error_us'), 2)} vs {f(b.get('error_us'), 2)} us"
                        if variant == "queued"
                        else ""
                    )
                )
        md.append("")
    if not_run:
        md += [
            "Not run (partial run): "
            + ", ".join(f"{r['backend']} {r['variant']} {r['burst']}" for r in not_run),
            "",
        ]
    return md


def charts(rows, labels, ops, out_dir):
    # Overhead vs device time per op; skipped if matplotlib is missing.
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.ticker
    except ImportError:
        return None
    fig, axes = plt.subplots(1, len(ops), figsize=(4 * len(ops), 3.6), squeeze=False)
    for ax, op in zip(axes[0], ops):
        for i, b in enumerate(labels):
            pts = [
                r
                for r in rows
                if r["backend"] == b
                and r["op"] == op
                and r["scenario"] in ISOLATED
                and r["status"] == "ok"
                and r["device_us"] is not None
            ]
            if not pts:
                continue
            x = [r["device_us"] for r in pts]
            y = [r["overhead_us"] for r in pts]
            err = [
                [r["overhead_us"] - r["overhead_min"] for r in pts],
                [r["overhead_max"] - r["overhead_us"] for r in pts],
            ]
            color = COLORS[i]
            ax.errorbar(
                x,
                y,
                yerr=err,
                color=color,
                marker=MARKERS[i],
                markersize=7,
                linewidth=2,
                capsize=3,
                label=b,
            )
            for r in pts:
                ax.annotate(
                    r["size"],
                    (r["device_us"], r["overhead_us"]),
                    textcoords="offset points",
                    xytext=(6, 4),
                    fontsize=9,
                    color="#191919",
                )
        ax.set_xscale("log")
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.axhline(0, color="#999999", linewidth=0.8)
        ax.set_title(op, color="#191919")
        ax.set_xlabel("device time per call (us)", color="#666666")
        ax.grid(True, color="#e6e6e6", linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
    axes[0][0].set_ylabel("profiler overhead per call (us)", color="#666666")
    handles = {}
    for ax in axes[0]:
        handles.update(zip(*reversed(ax.get_legend_handles_labels())))
    fig.legend(handles.values(), handles.keys(), frameon=False, loc="upper right")
    fig.tight_layout(rect=(0, 0, 0.93, 1))
    path = out_dir / "overhead_vs_device_time.png"
    fig.savefig(path, dpi=150)
    return path.name


def main():
    p = argparse.ArgumentParser()
    p.add_argument("dirs", nargs="+")
    p.add_argument("-o", "--out", required=True)
    args = p.parse_args()
    if len(args.dirs) > 2:
        sys.exit("pass one or two result dirs")
    results = [load(d) for d in args.dirs]
    labels = [r["env"]["device_type"] for r in results]
    if len(set(labels)) != len(labels):
        labels = [Path(r["dir"]).name for r in results]
    if len(set(labels)) != len(labels):
        labels = [r["dir"] for r in results]
    ops = list(dict.fromkeys(op for r in results for op in r["plan"]))
    rows = [row for r, b in zip(results, labels) for row in rows_for(r, b)]

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(out / "results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    chart = charts(rows, labels, ops, out)
    brows = bubble_rows(results, labels)
    done = [r for r in brows if not r.get("not_run")]
    if done:
        with open(out / "bubble.csv", "w", newline="") as fh:
            w = csv.DictWriter(
                fh, fieldnames=list(dict.fromkeys(k for r in done for k in r))
            )
            w.writeheader()
            w.writerows(done)

    md = [
        f"# Profiler overhead: {' vs '.join(labels)}",
        "",
        "## Setup",
        "",
        setup_section(results, labels),
        "",
        *(
            f"- **{b}: partial run**, stopped at `{r['failed']['process'] or 'start'}` "
            f"({r['failed'].get('reason', 'failed')})"
            if r.get("failed")
            else f"- **{b}: partial run** (did not finish)"
            for r, b in zip(results, labels)
            if r.get("complete") is False
        ),
        "",
        "## Summary",
        "",
        *summary(rows, labels, ops),
        "",
    ]
    md += [
        "Overhead = host latency per call of the op with device activity profiling minus with CPU-only profiling "
        "(mean `cpu_time_total` of the op's events in `prof.events()`, per input size, median over repeats; for "
        "isolated scenarios this equals `cpu_time_total / count` from `key_averages()`). Spread = min-max over "
        "repeats. "
        "Wall/step overhead = difference in wall clock per profiler step (catches cost outside op ranges; "
        "it includes device time, so kernel-time noise between the two modes shows up here); "
        "flush = time of the `prof.step()` that stops the trace in device mode. "
        "Device time = kernel time per call from the profiler, over the calls whose kernel was correlated to the op. "
        "Every step syncs the device after its calls (outside the op ranges), so launches never wait on a full queue.",
        "",
        "## Isolated kernels",
        "",
        isolated_section(rows),
        "",
        "## Ordering effects",
        "",
        ordering_section(rows, labels, ops),
        "",
    ]
    if len(labels) == 2:
        md += [f"## {labels[0]} vs {labels[1]}", "", compare_section(rows, labels), ""]
    md += ["## Kernel bubbles", "", *bubble_section(brows, labels)]
    md += ["## Charts", ""]
    md += (
        [f"![overhead vs device time]({chart})", ""]
        if chart
        else ["matplotlib not installed; charts skipped.", ""]
    )
    md += ["## How to reproduce", ""]
    for b, r in zip(labels, results):
        cal = r["shapes"].get("argv")
        md += [
            f"{b}:",
            "```",
            *(["python " + " ".join(cal)] if cal and cal != r["argv"] else []),
            "python " + " ".join(r["argv"]),
            "```",
        ]
    md += ["report:", "```", "python " + " ".join(sys.argv), "```", ""]
    (out / "report.md").write_text("\n".join(md))
    print(f"wrote {out / 'report.md'}")


if __name__ == "__main__":
    main()
