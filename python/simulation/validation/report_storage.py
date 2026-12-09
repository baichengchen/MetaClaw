"""Versioned storage for owned validation reports, separate from native seals."""
from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from metaclaw_core.yaml_io import read_yaml, write_yaml

FORMAT = "metaclaw.validation-report/yaml/1"
REPORT_STEMS = frozenset({
    "hfss_live_smoke_latest",
    "motion_snapshot_batch_latest", "hfss_dynamic_scene_live_gate_latest",
    "hfss_stackup_terminal_smoke_latest", "hfss_stackup_terminal_smoke_history",
    "hfss_stackup_terminal_retry_latest", "hfss_generated_runner_matrix_latest",
    "hfss_generated_runner_matrix_summary_latest", "hfss_generated_runner_matrix_summary_validation_latest",
    "hfss_generated_runner_matrix_live_history", "hfss_generated_runner_matrix_retry_latest",
    "design_iteration_app_refresh_latest", "cross_solver_latest",
})


def is_report_path(path):
    return Path(path).stem in REPORT_STEMS


def canonical_report_path(path):
    path = Path(path)
    if path.suffix.lower() in {".yaml", ".yml"}:
        return path
    if path.suffix.lower() == ".json":
        return path.with_suffix(".yaml")
    raise ValueError("Validation report must name YAML or an explicit legacy JSON alias.")


def preferred_report_path(path):
    current = canonical_report_path(path)
    alternate = current.with_suffix(".yml" if current.suffix.lower() == ".yaml" else ".yaml")
    for candidate in (current, alternate):
        if candidate.exists() or candidate.is_symlink():
            return candidate
    legacy = current.with_suffix(".json")
    return legacy if legacy.exists() or legacy.is_symlink() else current


def read_report(path):
    """Read YAML first, or original JSON only when current YAML is absent."""
    selected = preferred_report_path(path)
    if not selected.exists() and not selected.is_symlink():
        return {}
    try:
        document = read_yaml(selected)
    except FileNotFoundError:
        return {}
    if not isinstance(document, Mapping):
        raise ValueError("Validation report must contain a mapping.")
    if selected.suffix.lower() == ".json":
        if "storage_format" in document:
            raise ValueError("Historical report contains a mixed storage format.")
        return dict(document)
    if set(document) != {"storage_format", "report"} or document["storage_format"] != FORMAT:
        raise ValueError("Unknown or malformed validation report storage format.")
    if not isinstance(document["report"], Mapping):
        raise ValueError("Validation report payload must be a mapping.")
    return dict(document["report"])


def write_report(path, report):
    """Publish new YAML atomically; never overwrite the old JSON evidence."""
    if not isinstance(report, Mapping):
        raise ValueError("Validation report payload must be a mapping.")
    target = canonical_report_path(path)
    write_yaml(target, {"storage_format": FORMAT, "report": dict(report)}, overwrite=True)
    return target
