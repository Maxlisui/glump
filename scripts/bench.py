#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import argparse
import html
import json
import os
import re
import statistics
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

try:
    import plotly.graph_objects as go
    import plotly.io as pio
except ImportError:
    sys.exit(
        "plotly is required to generate benchmark reports. "
        "Install the dependencies with: pip install -r requirements.txt"
    )


REPO_ROOT = Path(__file__).resolve().parent.parent
UNIT_TO_NS = {"ns": 1.0, "us": 1_000.0, "ms": 1_000_000.0, "s": 1_000_000_000.0}
TIMER_SUFFIXES = {"real_time", "manual_time", "cpu_time"}
PALETTE = [
    "#4C78A8",
    "#F58518",
    "#54A24B",
    "#E45756",
    "#72B7B2",
    "#B279A2",
    "#FF9DA6",
    "#9D755D",
]

HOST_VARIANTS = {
    "glump": "Glump",
    "vector": "std::vector",
    "raw": "raw pointer",
    "memcpy": "memcpy",
    "min_element": "std::min_element",
    "max_element": "std::max_element",
    "glump_at": "Glump at(i)",
    "glump_for_each": "Glump for_each",
    "glump_rc": "Glump at(row, col)",
    "glump_pos": "Glump at(pos)",
}
HOST_TITLES = {
    "construct": "Host buffer construction",
    "fill": "Host fill",
    "copy_from": "Host copy_from",
    "copy_into": "Host copy_into",
    "copy_buffer": "Host buffer-to-buffer copy",
    "reduce_min": "Host min_value reduction",
    "reduce_max": "Host max_value reduction",
    "index_1d": "Host 1D indexing",
    "index_2d": "Host 2D indexing",
}
CPU_VARIANTS = {
    "glump": "Glump parallel_for",
    "direct": "direct loop",
    "nested": "nested loop",
    "flat": "flat loop",
    "direct_call": "direct call",
    "execute": "execute + wait",
    "single_task": "single_task",
}
SYCL_VARIANTS = {"glump": "Glump", "raw": "raw SYCL"}
SYCL_TITLES = {
    "fill_1d": "SYCL 1D fill",
    "transform_1d": "SYCL 1D transform",
    "transform_2d": "SYCL 2D transform",
    "reduce_min_1d": "SYCL 1D min_value reduction",
    "reduce_max_1d": "SYCL 1D max_value reduction",
}


@dataclass(frozen=True)
class BenchmarkClass:
    group_key: str
    group_title: str
    group_note: str
    backend: str
    variant: str
    variant_label: str
    size: int | None


@dataclass
class BenchmarkGroup:
    key: str
    title: str
    note: str
    backend: str
    variants: dict[str, dict[int | None, list[float]]] = field(
        default_factory=dict
    )
    labels: dict[str, str] = field(default_factory=dict)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Glump benchmark binaries and build an HTML report."
    )
    parser.add_argument(
        "--preset",
        default="bench",
        help="CMake preset whose build directory is used (default: bench).",
    )
    parser.add_argument(
        "--build-dir",
        type=Path,
        help="Explicit build directory. Overrides --preset.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Report output path (default: <build-dir>/benchmark-report.html).",
    )
    parser.add_argument(
        "--filter",
        help="Regular expression passed to Google Benchmark's benchmark filter.",
    )
    parser.add_argument(
        "--min-time",
        help="Value passed to Google Benchmark's --benchmark_min_time.",
    )
    parser.add_argument(
        "--repetitions",
        type=int,
        default=1,
        help="Number of benchmark repetitions (default: 1).",
    )
    args = parser.parse_args()

    if args.repetitions < 1:
        parser.error("--repetitions must be at least 1")

    if args.build_dir is None:
        args.build_dir = REPO_ROOT / "preset-builds" / args.preset
    elif not args.build_dir.is_absolute():
        args.build_dir = (REPO_ROOT / args.build_dir).resolve()

    if args.output is None:
        args.output = args.build_dir / "benchmark-report.html"
    elif not args.output.is_absolute():
        args.output = (REPO_ROOT / args.output).resolve()

    return args


def find_benchmark_binaries(build_dir: Path) -> list[Path]:
    benchmark_dir = build_dir / "benchmarks"
    binaries = [
        path
        for path in benchmark_dir.glob("glump_*_benchmarks")
        if path.is_file() and os.access(path, os.X_OK)
    ]
    priority = {
        "glump_host_benchmarks": 0,
        "glump_cpu_benchmarks": 1,
        "glump_sycl_benchmarks": 2,
    }
    binaries.sort(key=lambda path: (priority.get(path.name, 99), path.name))
    if not binaries:
        sys.exit(
            f"No benchmark executables found in {benchmark_dir}. "
            "Build the benchmark preset first."
        )
    return binaries


def display_path(path: Path) -> str:
    try:
        return str(path.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def run_benchmark_binary(
    binary: Path, args: argparse.Namespace, temp_dir: Path
) -> dict | None:
    output_file = temp_dir / f"{binary.name}.json"
    command = [
        str(binary),
        f"--benchmark_out={output_file}",
        "--benchmark_out_format=json",
    ]
    if args.filter:
        command.append(f"--benchmark_filter={args.filter}")
    if args.min_time:
        command.append(f"--benchmark_min_time={args.min_time}")
    if args.repetitions > 1:
        command.append(f"--benchmark_repetitions={args.repetitions}")

    print(f"Running {display_path(binary)} ...", flush=True)
    result = subprocess.run(
        command, cwd=REPO_ROOT, capture_output=True, text=True, check=False
    )
    if result.returncode != 0:
        if result.stdout:
            print(result.stdout, file=sys.stderr)
        if result.stderr:
            print(result.stderr, file=sys.stderr)
        sys.exit(
            f"Benchmark {display_path(binary)} failed with exit code "
            f"{result.returncode}"
        )

    if not output_file.exists() or output_file.stat().st_size == 0:
        print("  no matching benchmarks")
        return None

    try:
        return json.loads(output_file.read_text())
    except json.JSONDecodeError as error:
        sys.exit(f"Failed to parse benchmark output {output_file}: {error}")


def split_benchmark_name(run_name: str) -> tuple[str, int | None]:
    parts = [part for part in run_name.split("/") if part]
    if parts and parts[-1] in TIMER_SUFFIXES:
        parts.pop()

    numeric_args: list[int] = []
    while parts and parts[-1].isdigit():
        numeric_args.insert(0, int(parts.pop()))

    base = "/".join(parts)
    return base, numeric_args[0] if numeric_args else None


def classify_benchmark(run_name: str) -> BenchmarkClass:
    base, argument = split_benchmark_name(run_name)

    host_match = re.match(
        r"^host_(construct|fill|copy_from|copy_into|copy_buffer|reduce_min|"
        r"reduce_max|index_1d|index_2d)_(.+)$",
        base,
    )
    if host_match:
        operation = host_match.group(1)
        variant = host_match.group(2)
        size = (
            argument * argument
            if operation == "index_2d" and argument is not None
            else argument
        )
        return BenchmarkClass(
            group_key=f"host_{operation}",
            group_title=HOST_TITLES[operation],
            group_note="Lower is better.",
            backend="Host",
            variant=variant,
            variant_label=HOST_VARIANTS.get(variant, variant.replace("_", " ")),
            size=size,
        )

    if base in {"cpu_direct_call", "cpu_execute", "cpu_single_task"}:
        variant = base.removeprefix("cpu_")
        return BenchmarkClass(
            group_key="cpu_task",
            group_title="CPU executor task overhead",
            group_note="Cost of one task through the CPU executor abstraction.",
            backend="CPU",
            variant=variant,
            variant_label=CPU_VARIANTS[variant],
            size=None,
        )

    cpu_match = re.match(
        r"^cpu_parallel_for_(1d|2d|3d)_(glump|direct|nested|flat)$", base
    )
    if cpu_match:
        dimension = cpu_match.group(1)
        variant = cpu_match.group(2)
        size = argument
        if argument is not None:
            size = argument ** int(dimension[0])
        return BenchmarkClass(
            group_key=f"cpu_parallel_for_{dimension}",
            group_title=f"CPU parallel_for ({dimension.upper()})",
            group_note="Lower is better.",
            backend="CPU",
            variant=variant,
            variant_label=CPU_VARIANTS.get(variant, variant.replace("_", " ")),
            size=size,
        )

    cpu_reduce_match = re.match(
        r"^cpu_reduce_(min|max)_(glump|direct)$", base
    )
    if cpu_reduce_match:
        operation = cpu_reduce_match.group(1)
        variant = cpu_reduce_match.group(2)
        label = (
            f"Glump {operation}_value"
            if variant == "glump"
            else "direct loop"
        )
        return BenchmarkClass(
            group_key=f"cpu_reduce_{operation}",
            group_title=f"CPU {operation}_value reduction",
            group_note="Lower is better.",
            backend="CPU",
            variant=variant,
            variant_label=label,
            size=argument,
        )

    sycl_match = re.match(
        r"^sycl_(fill_1d|transform_1d|transform_2d|reduce_min_1d|"
        r"reduce_max_1d)_(glump|raw)_(e2e|kernel)$",
        base,
    )
    if sycl_match:
        operation = sycl_match.group(1)
        implementation = sycl_match.group(2)
        mode = sycl_match.group(3)
        size = (
            argument * argument
            if operation == "transform_2d" and argument is not None
            else argument
        )
        if mode == "e2e":
            timing = "end-to-end"
            note = "Submit-to-completion wall time, including launch overhead."
        else:
            timing = "kernel-only"
            note = "Event-profiled device kernel duration."
        return BenchmarkClass(
            group_key=f"sycl_{operation}_{mode}",
            group_title=f"{SYCL_TITLES[operation]} ({timing})",
            group_note=note,
            backend="SYCL",
            variant=implementation,
            variant_label=SYCL_VARIANTS[implementation],
            size=size,
        )

    fallback_title = base.replace("_", " ").strip().title() or run_name
    return BenchmarkClass(
        group_key=f"other_{base}",
        group_title=fallback_title,
        group_note="",
        backend="Other",
        variant="benchmark",
        variant_label=fallback_title,
        size=argument,
    )


def aggregate_results(
    runs: list[tuple[Path, dict]],
) -> dict[str, BenchmarkGroup]:
    groups: dict[str, BenchmarkGroup] = {}
    for _, data in runs:
        for entry in data.get("benchmarks", []):
            if entry.get("run_type", "iteration") != "iteration":
                continue
            if "real_time" not in entry:
                continue

            run_name = entry.get("run_name") or entry["name"]
            benchmark = classify_benchmark(run_name)
            unit = entry.get("time_unit", "ns")
            time_ns = float(entry["real_time"]) * UNIT_TO_NS[unit]

            group = groups.setdefault(
                benchmark.group_key,
                BenchmarkGroup(
                    key=benchmark.group_key,
                    title=benchmark.group_title,
                    note=benchmark.group_note,
                    backend=benchmark.backend,
                ),
            )
            group.labels[benchmark.variant] = benchmark.variant_label
            variant_values = group.variants.setdefault(benchmark.variant, {})
            variant_values.setdefault(benchmark.size, []).append(time_ns)

    for group in groups.values():
        for variant_values in group.variants.values():
            for size, samples in variant_values.items():
                variant_values[size] = statistics.median(samples)

    return groups


def variant_color(label: str, colors: dict[str, str]) -> str:
    if label not in colors:
        colors[label] = PALETTE[len(colors) % len(PALETTE)]
    return colors[label]


def make_time_figure(group: BenchmarkGroup, colors: dict[str, str]) -> go.Figure:
    figure = go.Figure()
    all_times: list[float] = []
    all_sizes: set[int] = set()

    for variant, variant_values in group.variants.items():
        points = sorted(
            (size, value)
            for size, value in variant_values.items()
            if size is not None
        )
        if not points:
            continue
        label = group.labels.get(variant, variant)
        xs = [size for size, _ in points]
        ys = [value for _, value in points]
        all_sizes.update(xs)
        all_times.extend(ys)
        figure.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines+markers",
                name=label,
                line={"color": variant_color(label, colors), "width": 2},
                marker={"size": 7},
                hovertemplate=(
                    "%{x:,.0f} elements<br>%{y:.4g} ns"
                    "<extra>%{fullData.name}</extra>"
                ),
            )
        )

    figure.update_layout(
        template="plotly_white",
        height=430,
        margin={"l": 70, "r": 30, "t": 20, "b": 60},
        hovermode="closest",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02},
    )
    figure.update_xaxes(
        title_text="Problem size (elements)",
        type="log" if len(all_sizes) > 1 and min(all_sizes) > 0 else "linear",
    )
    if all_times and max(all_times) / max(min(all_times), 1e-30) > 10:
        figure.update_yaxes(title_text="Time per operation (ns)", type="log")
    else:
        figure.update_yaxes(title_text="Time per operation (ns)")
    return figure


def make_ratio_figure(group: BenchmarkGroup, colors: dict[str, str]) -> go.Figure:
    figure = go.Figure()
    sizes = sorted(
        {
            size
            for variant_values in group.variants.values()
            for size in variant_values
            if size is not None
        }
    )
    fastest_by_size: dict[int, float] = {}
    for size in sizes:
        values = [
            variant_values[size]
            for variant_values in group.variants.values()
            if size in variant_values
        ]
        fastest_by_size[size] = min(values)

    all_ratios: list[float] = []
    for variant, variant_values in group.variants.items():
        points = [
            (size, variant_values[size] / fastest_by_size[size])
            for size in sizes
            if size in variant_values
        ]
        if not points:
            continue
        label = group.labels.get(variant, variant)
        xs = [size for size, _ in points]
        ys = [ratio for _, ratio in points]
        all_ratios.extend(ys)
        figure.add_trace(
            go.Scatter(
                x=xs,
                y=ys,
                mode="lines+markers",
                name=label,
                line={"color": variant_color(label, colors), "width": 2},
                marker={"size": 7},
                hovertemplate=(
                    "%{x:,.0f} elements<br>%{y:.3f}x fastest"
                    "<extra>%{fullData.name}</extra>"
                ),
            )
        )

    figure.update_layout(
        template="plotly_white",
        height=430,
        margin={"l": 70, "r": 30, "t": 20, "b": 60},
        hovermode="closest",
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02},
    )
    figure.update_xaxes(
        title_text="Problem size (elements)",
        type="log" if len(sizes) > 1 and min(sizes) > 0 else "linear",
    )
    use_log_y = bool(all_ratios) and max(all_ratios) > 5
    figure.update_yaxes(
        title_text="Time relative to fastest (x)",
        **({"type": "log"} if use_log_y else {}),
    )
    return figure


def make_task_figure(
    group: BenchmarkGroup, colors: dict[str, str]
) -> go.Figure:
    labels: list[str] = []
    times: list[float] = []
    for variant, variant_values in group.variants.items():
        value = variant_values.get(None)
        if value is None:
            continue
        labels.append(group.labels.get(variant, variant))
        times.append(float(value))

    figure = go.Figure(
        go.Bar(
            x=labels,
            y=times,
            marker_color=[variant_color(label, colors) for label in labels],
            text=[f"{value:.4g} ns" for value in times],
            textposition="outside",
            hovertemplate="%{x}<br>%{y:.4g} ns<extra></extra>",
        )
    )
    figure.update_layout(
        template="plotly_white",
        height=430,
        margin={"l": 70, "r": 30, "t": 30, "b": 60},
        showlegend=False,
    )
    figure.update_yaxes(title_text="Time per task (ns)")
    return figure


def figure_to_html(
    figure: go.Figure, *, include_plotlyjs: bool
) -> str:
    return pio.to_html(
        figure,
        full_html=False,
        include_plotlyjs=include_plotlyjs,
        config={"displaylogo": False, "responsive": True},
    )


def git_description() -> str:
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return f"{commit} (dirty)" if status else commit


def build_html_report(
    groups: dict[str, BenchmarkGroup], metadata: list[tuple[str, str]]
) -> str:
    colors: dict[str, str] = {}
    first_figure = True
    sections: list[str] = []

    for group in groups.values():
        has_sizes = any(
            size is not None
            for variant_values in group.variants.values()
            for size in variant_values
        )
        charts: list[tuple[str, go.Figure]] = []
        if has_sizes:
            charts.append(("Time per operation", make_time_figure(group, colors)))
            if len(group.variants) > 1:
                charts.append(
                    (
                        "Relative to fastest variant at the same size",
                        make_ratio_figure(group, colors),
                    )
                )
        else:
            charts.append(("Time per task", make_task_figure(group, colors)))

        chart_html: list[str] = []
        for subtitle, figure in charts:
            figure_html = figure_to_html(
                figure, include_plotlyjs=first_figure
            )
            first_figure = False
            chart_html.append(
                f'<div class="chart"><h3>{html.escape(subtitle)}</h3>'
                f"{figure_html}</div>"
            )

        note_html = (
            f'<p class="note">{html.escape(group.note)}</p>'
            if group.note
            else ""
        )
        sections.append(
            f'<section class="group"><h2>{html.escape(group.title)}</h2>'
            f"{note_html}"
            f'<div class="charts{" single" if len(charts) == 1 else ""}">'
            f'{"".join(chart_html)}</div></section>'
        )

    metadata_html = "".join(
        f"<dt>{html.escape(key)}</dt><dd>{html.escape(value)}</dd>"
        for key, value in metadata
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Glump benchmark report</title>
  <style>
    :root {{ color-scheme: light; }}
    body {{
      margin: 0 auto;
      max-width: 1500px;
      padding: 2rem 1.5rem 3rem;
      font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI",
        sans-serif;
      color: #1f2933;
      background: #f5f7fa;
      line-height: 1.45;
    }}
    h1 {{ margin: 0 0 0.5rem; }}
    .intro {{ max-width: 900px; color: #3e4c59; }}
    .metadata {{
      display: grid;
      grid-template-columns: max-content 1fr;
      gap: 0.35rem 1rem;
      background: #fff;
      border: 1px solid #d9e2ec;
      border-radius: 8px;
      padding: 1rem 1.25rem;
      margin: 1.5rem 0 2rem;
    }}
    .metadata dt {{ font-weight: 600; color: #52606d; }}
    .metadata dd {{ margin: 0; }}
    .group {{
      margin: 2.5rem 0;
    }}
    .group h2 {{
      margin-bottom: 0.25rem;
    }}
    .note {{ margin: 0 0 1rem; color: #52606d; }}
    .charts {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 1rem;
    }}
    .charts.single {{
      grid-template-columns: minmax(0, 1fr);
    }}
    .chart {{
      background: #fff;
      border: 1px solid #d9e2ec;
      border-radius: 8px;
      padding: 0.75rem 0.75rem 0.25rem;
      min-width: 0;
      box-sizing: border-box;
    }}
    .chart h3 {{
      margin: 0 0 0.25rem;
      font-size: 0.95rem;
      font-weight: 600;
      color: #52606d;
    }}
    @media (max-width: 1040px) {{
      .charts {{ grid-template-columns: minmax(0, 1fr); }}
      .metadata {{ grid-template-columns: 1fr; }}
    }}
  </style>
</head>
<body>
  <h1>Glump benchmark report</h1>
  <p class="intro">
    Each chart shows the median time per benchmark iteration. For 2D and 3D
    kernels the x-axis is the total number of elements. Relative charts divide
    each variant's time by the fastest variant at the same problem size
    (1x is fastest). Lower is better.
  </p>
  <dl class="metadata">{metadata_html}</dl>
  {"".join(sections)}
</body>
</html>
"""


def main() -> None:
    args = parse_args()
    binaries = find_benchmark_binaries(args.build_dir)

    runs: list[tuple[Path, dict]] = []
    with tempfile.TemporaryDirectory(prefix="glump-bench-") as temp_name:
        temp_dir = Path(temp_name)
        for binary in binaries:
            data = run_benchmark_binary(binary, args, temp_dir)
            if data is not None:
                runs.append((binary, data))

    if not runs:
        sys.exit("No benchmark results were collected. Check --filter.")

    groups = aggregate_results(runs)
    metadata = [
        (
            "Generated",
            datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z"),
        ),
        ("Preset", args.preset),
        ("Build directory", display_path(args.build_dir)),
        ("Benchmark binaries", ", ".join(path.name for path, _ in runs)),
        ("Filter", args.filter if args.filter else "(all benchmarks)"),
        ("Repetitions", str(args.repetitions)),
        ("Git revision", git_description()),
    ]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(build_html_report(groups, metadata), encoding="utf-8")
    print(f"Wrote report to {display_path(args.output)}")


if __name__ == "__main__":
    main()
