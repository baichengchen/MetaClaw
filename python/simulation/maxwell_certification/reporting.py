"""Deterministic publication-figure generation for experiment reports."""

from __future__ import annotations

from metaclaw_core import yaml_io
from . import data_protocol as data
from pathlib import Path
import tempfile
from typing import Any, Mapping, Sequence


def _load_pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _atomic_figure(figure: Any, path: Path) -> None:
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        prefix=f".{path.stem}.", suffix=path.suffix, dir=path.parent, delete=False
    ) as stream:
        temporary = Path(stream.name)
    try:
        figure.savefig(temporary, dpi=180, bbox_inches="tight", metadata={"Software": "MetaClaw"})
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def write_experiment_figures(
    report: Mapping[str, Any], output_dir: Path | str
) -> list[Path]:
    """Write the three standard experiment figures and return their paths."""

    rows = report.get("records")
    if not isinstance(rows, list) or not rows:
        raise ValueError("report has no experiment records")
    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    plt = _load_pyplot()
    written: list[Path] = []

    methods = list(report["methods"])
    method_summary = report["aggregates"]["by_method"]
    coverage = [float(method_summary[name]["coverage"] or 0.0) for name in methods]
    false_acceptance = [
        float(method_summary[name]["false_acceptance_rate"] or 0.0) for name in methods
    ]
    figure, axis = plt.subplots(figsize=(9.5, 5.6))
    for index, method in enumerate(methods):
        marker = "*" if method == "certified_projection_correction" else "o"
        size = 180 if marker == "*" else 70
        axis.scatter(coverage[index], false_acceptance[index], marker=marker, s=size, label=method)
        axis.annotate(str(index + 1), (coverage[index], false_acceptance[index]), xytext=(4, 3), textcoords="offset points", fontsize=8)
    axis.set_xlabel("Accepted without native solve (coverage)")
    axis.set_ylabel("False-acceptance rate among accepted candidates")
    axis.set_xlim(-0.03, 1.03)
    axis.set_ylim(-0.03, 1.03)
    axis.grid(alpha=0.25)
    axis.set_title("Coverage–safety trade-off")
    legend_text = "\n".join(f"{i + 1}. {name}" for i, name in enumerate(methods))
    axis.text(1.04, 1.0, legend_text, transform=axis.transAxes, va="top", fontsize=7.5)
    figure.tight_layout(rect=(0, 0, 0.78, 1))
    path = root / "coverage_vs_false_acceptance.png"
    _atomic_figure(figure, path)
    plt.close(figure)
    written.append(path)

    full_method = "certified_projection_correction"
    sources = sorted(report["candidate_sources"])
    source_values = [
        [
            max(float(row["evaluated"]["true_qoi_relative_error"]), 1e-16)
            for row in rows
            if row["method"] == full_method and row["candidate_source"] == source
        ]
        for source in sources
    ]
    figure, axis = plt.subplots(figsize=(10.5, 5.8))
    axis.boxplot(source_values, tick_labels=sources, showfliers=True)
    axis.set_yscale("log")
    axis.axhline(float(report["policy"]["qoi_relative_tolerance"]), color="red", linestyle="--", linewidth=1.2, label="declared tolerance")
    axis.set_ylabel("True QoI relative error before escalation")
    axis.set_title("Certified correction method by candidate source")
    axis.tick_params(axis="x", rotation=28)
    axis.grid(axis="y", which="both", alpha=0.22)
    axis.legend()
    figure.tight_layout()
    path = root / "qoi_error_by_candidate_source.png"
    _atomic_figure(figure, path)
    plt.close(figure)
    written.append(path)

    families = sorted(report["families"])
    matrix = []
    for family in families:
        values = []
        for source in sources:
            subset = [
                row
                for row in rows
                if row["method"] == full_method
                and row["family"] == family
                and row["candidate_source"] == source
            ]
            values.append(
                sum(bool(row["accepted_without_native"]) for row in subset) / len(subset)
                if subset
                else 0.0
            )
        matrix.append(values)
    figure, axis = plt.subplots(figsize=(10.2, 5.3))
    image = axis.imshow(matrix, cmap="viridis", vmin=0.0, vmax=1.0, aspect="auto")
    axis.set_xticks(range(len(sources)), labels=sources, rotation=28, ha="right")
    axis.set_yticks(range(len(families)), labels=families)
    axis.set_title("Certificate coverage by family and candidate source")
    for row_index, row_values in enumerate(matrix):
        for column_index, value in enumerate(row_values):
            axis.text(column_index, row_index, f"{value:.0%}", ha="center", va="center", color="white" if value < 0.55 else "black", fontsize=8)
    figure.colorbar(image, ax=axis, label="Coverage")
    figure.tight_layout()
    path = root / "coverage_heatmap.png"
    _atomic_figure(figure, path)
    plt.close(figure)
    written.append(path)
    return written


def write_figures_from_report(report_path: Path | str, output_dir: Path | str) -> list[Path]:
    report = yaml_io.read_yaml(report_path)
    return write_experiment_figures(report, output_dir)

