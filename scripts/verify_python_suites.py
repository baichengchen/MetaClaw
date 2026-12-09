"""Run and statically audit MetaClaw's runtime-isolated Python test lanes.

The repository contains both Intel-MKL scientific packages and PyTorch-backed
research components. On supported Windows environments those stacks must not
be collected into one pytest process because independently bundled OpenMP
runtimes can abort the interpreter before pytest can report a failure. Each
lane below therefore starts a fresh process with the exact current interpreter.

The coverage audit is deliberately standard-library-only and import-free. It
discovers pytest-named source files without importing or collecting them,
requires at most one lane owner, and permits an unowned file only when it has
an exact reviewed exclusion or is explicitly invoked by a reviewed specialized
npm gate. Specialized gates may intentionally re-run lane-owned subsets; they
are not additional runtime lanes and therefore do not create collector overlap.
"""

from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass
import fnmatch
import hashlib
try:
    from scripts.yaml_data import YamlError, dumps, loads, read_yaml
except ImportError:
    from yaml_data import YamlError, dumps, loads, read_yaml
import os
from pathlib import Path
from pathlib import PurePosixPath
import re
import subprocess
import sys
import tempfile
from typing import Any, Sequence


REPOSITORY_ROOT = Path(__file__).resolve().parent.parent
COVERAGE_SCHEMA = "metaclaw.python-verification-lane-coverage/1.0"

# The audit walks repository source, not dependencies, caches, retained output,
# or scratch trees. Directory symlinks are never followed. Exact generated
# result storage is excluded even when a checkout happens to contain files.
SKIPPED_DIRECTORY_NAMES = frozenset(
    {
        ".git",
        ".metaclaw",
        ".mypy_cache",
        ".next",
        ".pytest_cache",
        ".ruff_cache",
        ".tox",
        ".venv",
        "__pycache__",
        "build",
        "dist",
        "dist-bundle",
        "env",
        "node_modules",
        "output",
        "site-packages",
        "tmp",
        "venv",
    }
)
# Private local material that .gitignore keeps out of the repository. A clean
# checkout or release export does not contain it, so no lane may own it and the
# audit does not discover it: the Python HARP porting reference (HARP-033, the
# solver is Rust), the ISCA 2027 records and the private HFSS reconstruction
# with its tests, which need reverse-engineering tools outside the runtime
# lock. Only tracked files reach a lane; scripts/tests checks that no tracked
# pytest file sits under these paths, so they cannot hide repository tests.
LOCAL_PRIVATE_REPOSITORY_PATHS = (
    "paperSubmission/isca2027-records",
    "python/metaclaw_solvers/harp",
    "research/hfss-native-reconstruction",
)
LOCAL_PRIVATE_FILE_GLOBS = ("research/tests/test_hf3d_*.py",)
# Installed optional dependencies belong to the exact checkout-root runtime,
# not to any source component that happens to use the same directory name.
# Retained campaign source copies are evidence, never live lane tests. Each
# prefix is anchored at the checkout root so active source stays lane-owned.
SKIPPED_REPOSITORY_PATHS = frozenset(
    {
        "python/results",
        "hfss-runtime",
        "research/artifacts",
        "research/filter_platform",
        "docs/roadmap/evidence/2026-09-24/rfic60-goal-first/source-snapshot",
        "rust/target",
        *LOCAL_PRIVATE_REPOSITORY_PATHS,
    }
)
MAX_SCANNED_DIRECTORIES = 50_000
MAX_SCANNED_FILES = 500_000
MAX_DISCOVERED_TEST_FILES = 10_000

# These commands intentionally re-run bounded contract or scientific subsets
# in their own process for stronger, domain-specific architecture or release
# gates. The audit verifies that every
# pytest path named by them exists and is either lane-owned or explicitly
# specialized-only. Adding another raw-pytest npm command requires review here.
REVIEWED_SPECIALIZED_NPM_GATES = (
    "verify:skill-mirror-contract",
    "verify:hfss-catalog-aedt-plan",
    "verify:maxwell-certification",
    "verify:native-maxwell-study",
    "verify:observability-study",
    "verify:research-kernels",
)


@dataclass(frozen=True)
class VerificationLane:
    name: str
    description: str
    pytest_args: tuple[str, ...]


@dataclass(frozen=True)
class ReviewedPathExclusion:
    path: str
    reason: str
    owner: str
    role: str | None = None
    archive_only: bool = False


# Historical prompt-evaluation entrypoints use pytest's filename convention but
# contain no pytest tests. They call a local Ollama HTTP endpoint when executed
# as scripts, so automatic collection would add a network/runtime dependency.
# Exact paths keep the exception visible and prevent future test files elsewhere
# in the directory from being silently excluded.
REVIEWED_PATH_EXCLUSIONS = (
    ReviewedPathExclusion(
        "python/promptTraining/test_llm_complex.py",
        "historical local-Ollama experiment entrypoint; not a pytest test module",
        "manual prompt-training experiment",
    ),
    ReviewedPathExclusion(
        "python/promptTraining/test_multistage.py",
        "historical local-Ollama experiment entrypoint; not a pytest test module",
        "manual prompt-training experiment",
    ),
    ReviewedPathExclusion(
        "python/promptTraining/test_multistage_v2.py",
        "historical local-Ollama experiment entrypoint; not a pytest test module",
        "manual prompt-training experiment",
    ),
    ReviewedPathExclusion(
        "python/promptTraining/test_multistage_v3.py",
        "historical local-Ollama experiment entrypoint; not a pytest test module",
        "manual prompt-training experiment",
    ),
    ReviewedPathExclusion(
        "python/promptTraining/test_multistage_v4.py",
        "historical local-Ollama experiment entrypoint; not a pytest test module",
        "manual prompt-training experiment",
    ),
    *(ReviewedPathExclusion(
        snapshot,
        f"retained ANT-064 evidence source snapshot; live regression is {canonical}",
        "flexible-antenna qualification evidence",
        archive_only=not snapshot.endswith("/test_response_lifecycle.py"),
    ) for snapshot, canonical in (
        ("research/flexible-antenna/harp-response-lifecycle-20261005/test_response_lifecycle.py",
         "python/metaclaw_solvers/harp/tests/test_response_lifecycle.py until HARP-033 archived the Python HARP solver"),
        ("research/flexible-antenna/sphere-fv05-20261005/reference-source/test_mie_reference.py",
         "python/metaclaw_solvers/flexible_antenna/tests/test_mie_reference.py"),
        ("research/flexible-antenna/surface-fv04-20261005/source-snapshot/test_surface_adaptive.py",
         "python/metaclaw_solvers/flexible_antenna/tests/test_surface_adaptive.py"),
        ("research/flexible-antenna/surface-fv11-20261005/source/test_surface.py",
         "python/metaclaw_solvers/flexible_antenna/tests/test_surface.py"),
        ("research/flexible-antenna/surface-fv11-20261005/source/test_surface_io.py",
         "python/metaclaw_solvers/flexible_antenna/tests/test_surface_io.py"),
        ("research/flexible-antenna/surface-fv11-20261005/source/test_surface_qualification.py",
         "python/metaclaw_solvers/flexible_antenna/tests/test_surface_qualification.py"),
    )),
    *(ReviewedPathExclusion(
        snapshot,
        "retained ANT-064 delivery-helper snapshot; original configured-interpreter invocation and test output are recorded in its verification receipt",
        "flexible-antenna installed delivery verification",
        archive_only=True,
    ) for snapshot in (
        "research/flexible-antenna/delivery-pipeline-20261005/prepared-installed-reconstruction/test_installed_printed_readback.py",
        "research/flexible-antenna/delivery-pipeline-20261005/prepared-installed-reconstruction/test_installed_surface_reconstruction.py",
        "research/flexible-antenna/delivery-pipeline-20261005/prepared-installed-fresh/test_installed_printed_fresh.py",
        "research/flexible-antenna/delivery-pipeline-20261005/prepared-installed-lifecycle/test_installed_printed_fresh.py",
        "research/flexible-antenna/delivery-pipeline-20261005/prepared-installed-lifecycle/test_installed_printed_readback.py",
        "research/flexible-antenna/delivery-pipeline-20261005/prepared-installed-lifecycle/test_installed_printed_lifecycle.py",
        "research/flexible-antenna/surface-operator-recovery-20261005/test_operator_capture_control.py",
    )),
    *(ReviewedPathExclusion(
        snapshot,
        f"retained dated delivery-control test source, not a live production suite; original execution evidence: {evidence}",
        "flexible-antenna retained delivery verification",
        archive_only=True,
    ) for snapshot, evidence in (
        ("research/flexible-antenna/delivery-pipeline-20261005/installed-lifecycle-after-save-20261006/control/test_installed_app_lifecycle.py",
         "research/flexible-antenna/delivery-pipeline-20261005/installed-lifecycle-after-save-20261006/control/installed-lifecycle-race-tests.xml"),
        ("research/flexible-antenna/frequency-sweep-runtime-20261006/preparation/test_installed_frequency_lifecycle.py",
         "research/flexible-antenna/frequency-sweep-runtime-20261006/preparation/installed-frequency-supplement-lifecycle-guards-final2.xml"),
        ("research/flexible-antenna/frequency-sweep-runtime-20261006/preparation/test_installed_frequency_supplement.py",
         "research/flexible-antenna/frequency-sweep-runtime-20261006/preparation/installed-frequency-supplement-lifecycle-guards-final2.xml"),
        ("research/flexible-antenna/public-job-cancellation-20261005/test_public_flexible_job_witness.py",
         "research/flexible-antenna/public-job-cancellation-20261005/public-job-witness-tests.xml"),
        ("research/flexible-antenna/public-job-cancellation-20261005/test_public_flexible_job_witness-v2.py",
         "research/flexible-antenna/public-job-cancellation-20261005/public-job-witness-tests-v2.xml"),
        ("research/flexible-antenna/surface-reference-retry-20261005/test_reference_monitor_terminal.py",
         "research/flexible-antenna/surface-reference-retry-20261005/README.md"),
    )),
    *(ReviewedPathExclusion(
        f"docs/rfic-studio/whitebox-v2/specification/reference/tests/{name}",
        "user-supplied white-box specification's standalone portable reference checks; not shipped runtime imports or production scientific qualification",
        "repository_scripts reference-package scope review",
    ) for name in (
        "test_audit.py", "test_connectivity.py", "test_gates.py", "test_io.py", "test_topology.py",
    )),
    # Explicit CLI diagnostics keep their own argparse/build/native authorization
    # prerequisites; the import-free standalone_cli guard forbids test drift.
    *(ReviewedPathExclusion(
        path,
        "standalone diagnostic CLI, not a pytest suite; its source docstring and "
        "argparse arguments define the separate execution gate and prerequisites",
        "Rust tools CLI acceptance (separate explicit execution required)",
        role="standalone_cli",
    ) for path in (
        'rust/tools/test_ado_http.py',
        'rust/tools/test_amplifier_runtime.py',
        'rust/tools/test_aot_fallback.py',
        'rust/tools/test_distant_focus_runtime.py',
        'rust/tools/test_distant_lens_runtime.py',
        'rust/tools/test_evaluation_requests_http.py',
        'rust/tools/test_filter_http.py',
        'rust/tools/test_filter_service_store.py',
        'rust/tools/test_finite_window_runtime.py',
        'rust/tools/test_hemisphere_contract.py',
        'rust/tools/test_hemisphere_evaluator.py',
        'rust/tools/test_hfss_canonical_http.py',
        'rust/tools/test_hfss_canonical_original.py',
        'rust/tools/test_hfss_far_field_http.py',
        'rust/tools/test_hfss_finite_power_http.py',
        'rust/tools/test_hfss_fresh_http.py',
        'rust/tools/test_hfss_generic_geometry_original.py',
        'rust/tools/test_hfss_grid_http.py',
        'rust/tools/test_hfss_http.py',
        'rust/tools/test_hfss_network_http.py',
        'rust/tools/test_hfss_patch_simir_http.py',
        'rust/tools/test_hfss_power_http.py',
        'rust/tools/test_hfss_prepare_http.py',
        'rust/tools/test_hfss_resource_journal_original.py',
        'rust/tools/test_hfss_resources_http.py',
        'rust/tools/test_hfss_resources_original.py',
        'rust/tools/test_hfss_source_controls_original.py',
        'rust/tools/test_hfss_unit_cell_builder.py',
        'rust/tools/test_hfss_unit_cell_retained.py',
        'rust/tools/test_hosted_runtime.py',
        'rust/tools/test_installed_finite_window.py',
        'rust/tools/test_installed_identity_http.py',
        'rust/tools/test_installed_scene.py',
        'rust/tools/test_lens_runtime.py',
        'rust/tools/test_planar_lens_runtime.py',
        'rust/tools/test_planar_search_runtime.py',
        'rust/tools/test_pngf_lens_runtime.py',
        'rust/tools/test_radome_runtime.py',
        'rust/tools/test_radome_search_runtime.py',
        'rust/tools/test_rfic_runtime.py',
        'rust/tools/test_scene_reopen.py',
        'rust/tools/test_scene_runtime.py',
        'rust/tools/test_studio_host_failures.py',
        'rust/tools/test_suite_installed.py',
        'rust/tools/test_suite_product_entry.py',
        'rust/tools/test_suite_runtime.py',
        'rust/tools/test_t1_runtime.py',
        'rust/tools/test_whole_device_runtime.py',
    )),
)


LANES = (
    # Python tooling contracts only; HARP numerical crate tests stay in Cargo.
    VerificationLane(
        "rust-tools",
        "Rust/controller contracts and owned Windows fixtures; no automatic CLI/native/GPU dispatch",
        (
            '--import-mode=prepend',
            '--confcutdir=rust',
            'rust/metaclaw-harp/tools/test_hybrid_gpu_oracle_admission.py',
            'rust/tools/metamaterial_family_compare_test.py',
            'rust/tools/test_admit_private_preview.py',
            'rust/tools/test_harp_free_lens.py',
            'rust/tools/test_measure_installed_session.py',
            'rust/tools/test_prepare_suite_bindings.py',
            'rust/tools/test_suite_activation.py',
            'rust/tools/test_suite_bindings.py',
            'rust/tools/test_suite_launcher.py',
            'rust/tools/test_suite_stale_hfss_lease.py',
            'rust/tools/test_suite_startup.py',
            'rust/tools/test_suite_tray.py',
            'rust/tools/tests/test_distant_focus_comparison.py',
            'rust/tools/tests/test_board_hybrid_run.py',
            'rust/tools/tests/test_e2e_timing_benchmark.py',
            'rust/tools/tests/test_harp_comb_poll_proposals.py',
            'rust/tools/tests/test_harp_comb_proposals.py',
            'rust/tools/tests/test_harp_comb_snapshots.py',
            'rust/tools/tests/test_harp_floquet_budget_pre_context.py',
            'rust/tools/tests/test_harp_floquet_budget_retirement.py',
            'rust/tools/tests/test_harp_floquet_campaign_snapshot_race.py',
            'rust/tools/tests/test_harp_floquet_continuation.py',
            'rust/tools/tests/test_harp_floquet_execute_current.py',
            'rust/tools/tests/test_harp_floquet_geometry_supplement.py',
            'rust/tools/tests/test_harp_floquet_initial_sequence_cache.py',
            'rust/tools/tests/test_harp_floquet_modal_export.py',
            'rust/tools/tests/test_harp_floquet_observer_qualification.py',
            'rust/tools/tests/test_harp_floquet_observer_sweep.py',
            'rust/tools/tests/test_harp_floquet_outcomes.py',
            'rust/tools/tests/test_harp_floquet_outcomes_refresh.py',
            'rust/tools/tests/test_harp_floquet_outcomes_sweep.py',
            'rust/tools/tests/test_harp_floquet_refined_source_grid_qualification.py',
            'rust/tools/tests/test_harp_floquet_remote.py',
            'rust/tools/tests/test_harp_floquet_remote_observer_qualification.py',
            'rust/tools/tests/test_harp_floquet_report_outcomes.py',
            'rust/tools/tests/test_harp_floquet_report_plots.py',
            'rust/tools/tests/test_harp_floquet_source_grid_qualification.py',
            'rust/tools/tests/test_harp_floquet_sweep_execution_scope.py',
            'rust/tools/tests/test_harp_floquet_sweep_lineage.py',
            'rust/tools/tests/test_harp_floquet_sweep_queue_snapshot_race.py',
            'rust/tools/tests/test_harp_floquet_uniform_coverage.py',
            'rust/tools/tests/test_harp_floquet_uniform_coverage_supplements.py',
            'rust/tools/tests/test_harp_floquet_uniform_qualification.py',
            'rust/tools/tests/test_harp_floquet_uniform_sweep.py',
            'rust/tools/tests/test_harp_floquet_windows_resources.py',
            'rust/tools/tests/test_harp_triband_campaign.py',
            'rust/tools/tests/test_harp_triband_center_proposals.py',
            'rust/tools/tests/test_harp_triband_proposals.py',
            'rust/tools/tests/test_harp_triband_replay_inputs.py',
            'rust/tools/tests/test_harp_triband_report.py',
            'rust/tools/tests/test_installed_finite_window_timing.py',
            'rust/tools/tests/test_layout_em_hfss_reference.py',
            'rust/tools/tests/test_private_finite_window_package.py',
            'rust/tools/tests/test_private_lens_package.py',
            'rust/tools/tests/test_report_migration_current.py',
        ),
    ),
    VerificationLane(
        "core",
        "Fast repository Python infrastructure contracts",
        (
            "scripts/tests",
            "scripts/test_download_mobile_papers.py",
            "scripts/test_simulation_platform.py",
            "--ignore=scripts/tests/test_package_path_manifest.py",
            "--ignore=scripts/tests/test_system_model.py",
        ),
    ),
    VerificationLane(
        "extended",
        "Extended numerical, native-adjacent, and repository-state Python contracts",
        (
            "python/hfss_designer/tests",
            "python/metaclaw_board/tests",
            "python/metaclaw_core/aedt_edit/tests",
            "python/metaclaw_core/stl_inspection/tests",
            "python/metaclaw_core/geometry/tests",
            "python/metaclaw_core/unit_cell/tests",
            "python/metaclaw_core/ado/tests",
            "python/metaclaw_core/materials/tests",
            "python/metaclaw_core/rfdesign/tests",
            "python/metaclaw_core/rfic_control/tests",
            "python/metaclaw_core/tests",
            "python/tests",
            "python/tmm",
            "scripts/tests/test_package_path_manifest.py",
            "scripts/tests/test_system_model.py",
        ),
    ),
    VerificationLane(
        "simulation",
        "Python server, integration, and solver-service contracts without ML collectors",
        (
            "python/simulation",
            "--ignore=python/simulation/distillation",
            "--ignore=python/simulation/test_local_hf_checkpoint.py",
            "--ignore=python/simulation/test_multiphysics_cli.py",
        ),
    ),
    VerificationLane(
        "local-ml",
        "local model checkpoint and multiphysics CLI contracts",
        (
            "python/simulation/test_local_hf_checkpoint.py",
            "python/simulation/test_multiphysics_cli.py",
        ),
    ),
    VerificationLane(
        "distillation",
        "PyTorch multiphysics distillation package",
        ("python/simulation/distillation/tests",),
    ),
    VerificationLane(
        "metaclaw-hfss",
        "HFSS project tools, native batch, campaign planning, geometry, ingestion, filter pairs, isolated runtime and unit-cell workflows",
        (
            "--confcutdir=python/metaclaw_hfss",
            "python/metaclaw_hfss/tests",
            "python/metaclaw_hfss/batch/tests",
            "python/metaclaw_hfss/campaign/tests",
            "python/metaclaw_hfss/geometry/tests",
            "python/metaclaw_hfss/ingest/tests",
            "python/metaclaw_hfss/filter_pair/tests",
            "python/metaclaw_hfss/runtime/tests",
            "python/metaclaw_hfss/unit_cell_campaign/tests",
            "python/metaclaw_hfss/unit_cell_labels/tests",
        ),
    ),
    VerificationLane(
        "solvers",
        "Source-only numerical solvers, PNGF matrix store and CPU verification",
        (
            "--import-mode=importlib",
            "--confcutdir=python/metaclaw_solvers",
            "python/metaclaw_solvers",
            "--ignore=python/metaclaw_solvers/pngf_gpu",
            # Git-ignored local porting reference (LOCAL_PRIVATE_REPOSITORY_PATHS).
            "--ignore=python/metaclaw_solvers/harp",
        ),
    ),
    # HARP-033: Rust is the only HARP solver. The Python HARP lane was removed
    # with the archived Python solver; Rust crate tests run through cargo
    # (rust/README.md and rust/tools/verify.py), not through these pytest lanes.
    VerificationLane(
        "solvers-gpu",
        "Torch PNGF algebra in a process isolated from the NumPy/MKL solver lane",
        (
            "--import-mode=importlib",
            "--confcutdir=python/metaclaw_solvers/pngf_gpu",
            "python/metaclaw_solvers/pngf_gpu",
        ),
    ),
    VerificationLane(
        "demos",
        "User-facing demonstration geometry, solver, and evidence-contract tests",
        ("demos",),
    ),
    VerificationLane(
        "support",
        "Offline desktop preflight and bounded document utility contracts",
        (
            "python/overlay/tests",
            "python/utils/tests",
            "imgs/tests",
            "skills/hfss-desktop-pyaedt/scripts",
            "scripts/altium_verify/tests",
            "scripts/altium_verify/models3d/tests",
            'skills/aedt-project-only/scripts/test_aedt_file.py',
            'skills/reverse-engineer-anything/scripts/test_native_inspect.py',
        ),
    ),
    VerificationLane(
        "videogen",
        "Offline video generation deployment and service contracts without model or GPU execution",
        (
            "--confcutdir=videoGen",
            "--basetemp=videoGen/tmp/repository-pytest",
            "--override-ini=cache_dir=videoGen/tmp/pytest-cache",
            "videoGen/tests",
            'videoGen/native_aedt/test_compare_source.py',
            'videoGen/native_aedt/test_handoff_lifecycle.py',
            'videoGen/native_aedt/test_pure.py',
            'videoGen/native_aedt/test_recording.py',
        ),
    ),
    VerificationLane(
        "filterforge",
        "FilterForge specification, evidence, render, and campaign gates",
        ("FilterForge/tests",),
    ),
    VerificationLane(
        "scenes",
        "Scene-family structural validation and admission-boundary inventory",
        ("scenes/tests",),
    ),
    VerificationLane(
        "papers",
        "Paper-library byte identity and provenance-review boundary",
        ("papers/tests",),
    ),
    VerificationLane(
        "provenance",
        "Prompt-dataset and research-ingestion provenance contracts",
        (
            "python/promptTraining/tests",
            "research/ingestion/tests",
            "research/tests",
            # Git-ignored private reconstruction tests (LOCAL_PRIVATE_FILE_GLOBS).
            "--ignore-glob=research/tests/test_hf3d_*.py",
        ),
    ),
)


class CoverageAuditError(ValueError):
    """Raised for malformed or unsafe coverage-audit inputs."""


def _load_yaml(path: Path) -> tuple[dict[str, Any], str]:
    if path.is_symlink() or not path.is_file():
        raise CoverageAuditError(f"required regular file is missing or linked: {path}")
    if path.stat().st_size > 16 * 1024 * 1024:
        raise CoverageAuditError(f"YAML file exceeds byte limit: {path}")
    raw = path.read_bytes()
    try:
        decoded = loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, YamlError) as exc:
        raise CoverageAuditError(f"invalid YAML file {path}: {exc}") from exc
    if not isinstance(decoded, dict):
        raise CoverageAuditError(f"YAML root must be a mapping: {path}")
    return decoded, hashlib.sha256(raw).hexdigest()


def _normalize_relative_path(value: str, *, allow_root: bool = False) -> str:
    if not isinstance(value, str) or not value.strip():
        raise CoverageAuditError("repository-relative path must be a non-empty string")
    normalized_text = value.replace("\\", "/")
    if re.match(r"^[A-Za-z]:", normalized_text) or normalized_text.startswith("/"):
        raise CoverageAuditError(f"absolute path is forbidden: {value}")
    pure = PurePosixPath(normalized_text)
    if any(part in {"", ".", ".."} for part in pure.parts):
        if allow_root and normalized_text == ".":
            return "."
        raise CoverageAuditError(f"non-canonical repository path: {value}")
    canonical = pure.as_posix()
    if canonical != normalized_text:
        raise CoverageAuditError(f"non-canonical repository path: {value}")
    return canonical


def _path_matches(candidate: str, parent: str) -> bool:
    return parent == "." or candidate == parent or candidate.startswith(parent + "/")


def _has_linked_segment(repository_root: Path, relative_path: str) -> bool:
    current = repository_root
    if relative_path == ".":
        return current.is_symlink()
    for part in PurePosixPath(relative_path).parts:
        current = current / part
        if current.is_symlink():
            return True
    return False


def _require_safe_existing_path(repository_root: Path, relative_path: str) -> Path:
    if _has_linked_segment(repository_root, relative_path):
        raise CoverageAuditError(f"linked path is forbidden: {relative_path}")
    path = repository_root if relative_path == "." else repository_root / relative_path
    if not path.exists():
        raise CoverageAuditError(f"declared path does not exist: {relative_path}")
    return path


def _is_pytest_filename(name: str) -> bool:
    return fnmatch.fnmatchcase(name, "test_*.py") or fnmatch.fnmatchcase(
        name, "*_test.py"
    )


def _is_skipped_relative_directory(relative_path: str) -> bool:
    return any(
        _path_matches(relative_path, skipped)
        for skipped in SKIPPED_REPOSITORY_PATHS
    )


def _is_local_private_file(relative_path: str) -> bool:
    return any(
        fnmatch.fnmatchcase(relative_path, pattern)
        for pattern in LOCAL_PRIVATE_FILE_GLOBS
    )


def _discover_pytest_files(repository_root: Path) -> dict[str, Any]:
    tests: list[str] = []
    linked_test_paths: list[str] = []
    skipped_link_count = 0
    directory_count = 0
    file_count = 0
    stack: list[tuple[str, Path]] = [("", repository_root)]

    while stack:
        relative_directory, directory = stack.pop()
        directory_count += 1
        if directory_count > MAX_SCANNED_DIRECTORIES:
            raise CoverageAuditError(
                f"directory scan limit exceeded: {MAX_SCANNED_DIRECTORIES}"
            )
        try:
            with os.scandir(directory) as iterator:
                entries = sorted(
                    iterator, key=lambda item: (item.name.casefold(), item.name)
                )
        except OSError as exc:
            display = relative_directory or "."
            raise CoverageAuditError(f"cannot scan repository directory {display}: {exc}") from exc

        child_directories: list[tuple[str, Path]] = []
        for entry in entries:
            relative = (
                f"{relative_directory}/{entry.name}"
                if relative_directory
                else entry.name
            )
            if entry.is_symlink():
                skipped_link_count += 1
                if _is_pytest_filename(entry.name):
                    linked_test_paths.append(relative)
                continue
            try:
                is_directory = entry.is_dir(follow_symlinks=False)
                is_file = entry.is_file(follow_symlinks=False)
            except OSError as exc:
                raise CoverageAuditError(f"cannot inspect repository path {relative}: {exc}") from exc
            if is_directory:
                if (
                    entry.name in SKIPPED_DIRECTORY_NAMES
                    or _is_skipped_relative_directory(relative)
                ):
                    continue
                child_directories.append((relative, Path(entry.path)))
                continue
            if not is_file:
                continue
            file_count += 1
            if file_count > MAX_SCANNED_FILES:
                raise CoverageAuditError(f"file scan limit exceeded: {MAX_SCANNED_FILES}")
            if _is_pytest_filename(entry.name) and not _is_local_private_file(relative):
                tests.append(relative.replace("\\", "/"))
                if len(tests) > MAX_DISCOVERED_TEST_FILES:
                    raise CoverageAuditError(
                        f"pytest-file scan limit exceeded: {MAX_DISCOVERED_TEST_FILES}"
                    )

        # Reverse the sorted children because this is a LIFO stack. The final
        # public file list is sorted again, but deterministic traversal keeps
        # limit failures stable as well.
        stack.extend(reversed(child_directories))

    return {
        "directory_count": directory_count,
        "file_count": file_count,
        "pytest_files": sorted(tests, key=lambda value: (value.casefold(), value)),
        "skipped_link_count": skipped_link_count,
        "linked_test_paths": sorted(
            linked_test_paths, key=lambda value: (value.casefold(), value)
        ),
    }


def _load_components(repository_root: Path) -> tuple[list[dict[str, str]], str]:
    registry_path = repository_root / "docs/capabilities/registry.yaml"
    if registry_path.is_symlink() or not registry_path.is_file():
        raise CoverageAuditError('Capability registry must be a regular file')
    raw = registry_path.read_bytes()
    document = loads(raw, max_bytes=4 * 1024 * 1024)
    digest = hashlib.sha256(raw).hexdigest()
    raw_components = document.get("components")
    if not isinstance(raw_components, list) or not raw_components:
        raise CoverageAuditError("capability registry components must be a non-empty list")

    components: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    seen_paths: set[str] = set()
    for index, raw in enumerate(raw_components):
        if not isinstance(raw, dict):
            raise CoverageAuditError(f"registry component {index} must be an object")
        component_id = raw.get("id")
        component_path = raw.get("path")
        if not isinstance(component_id, str) or not component_id:
            raise CoverageAuditError(f"registry component {index} has an invalid id")
        if component_id in seen_ids:
            raise CoverageAuditError(f"duplicate registry component id: {component_id}")
        normalized_path = _normalize_relative_path(component_path, allow_root=True)
        if normalized_path in seen_paths:
            raise CoverageAuditError(f"duplicate registry component path: {normalized_path}")
        path = repository_root / normalized_path
        private = any(_path_matches(normalized_path, root) for root in LOCAL_PRIVATE_REPOSITORY_PATHS)
        # Private component records describe the developer checkout as well as release archives.
        # Their sources may be absent from an archive. Reject links and non-directories when present.
        absent_private = private and not path.exists() and not _has_linked_segment(repository_root, normalized_path)
        if not absent_private and not _require_safe_existing_path(repository_root, normalized_path).is_dir():
            raise CoverageAuditError(
                f"registry component path is not a directory: {normalized_path}"
            )
        seen_ids.add(component_id)
        seen_paths.add(normalized_path)
        components.append({"id": component_id, "path": normalized_path})
    return components, digest


def _component_owner(
    relative_path: str, components: Sequence[dict[str, str]]
) -> dict[str, str] | None:
    matches = [
        component for component in components if _path_matches(relative_path, component["path"])
    ]
    if not matches:
        return None
    return max(
        matches,
        key=lambda component: (
            len(PurePosixPath(component["path"]).parts),
            component["path"],
        ),
    )


def _lane_paths(
    repository_root: Path, lane: VerificationLane
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    includes: list[str] = []
    ignores: list[str] = []
    for argument in lane.pytest_args:
        if argument.startswith("--ignore="):
            raw_path = argument.partition("=")[2]
            normalized = _normalize_relative_path(raw_path)
            _require_safe_existing_path(repository_root, normalized)
            ignores.append(normalized)
        elif argument.startswith("--ignore-glob="):
            # A glob can hide any file, so a lane may name only the reviewed
            # private-file patterns that discovery skips as well.
            pattern = argument.partition("=")[2]
            if pattern not in LOCAL_PRIVATE_FILE_GLOBS:
                raise CoverageAuditError(
                    f"lane {lane.name} uses an unreviewed ignore glob: {pattern}"
                )
        elif argument.startswith("-"):
            continue
        else:
            normalized = _normalize_relative_path(argument)
            _require_safe_existing_path(repository_root, normalized)
            includes.append(normalized)
    if not includes:
        raise CoverageAuditError(f"verification lane has no source paths: {lane.name}")
    for ignored in ignores:
        if not any(_path_matches(ignored, included) for included in includes):
            raise CoverageAuditError(
                f"lane {lane.name} ignore is outside every include: {ignored}"
            )
    return tuple(includes), tuple(ignores)


def _lane_owns_path(
    relative_path: str, includes: Sequence[str], ignores: Sequence[str]
) -> bool:
    return any(_path_matches(relative_path, included) for included in includes) and not any(
        _path_matches(relative_path, ignored) for ignored in ignores
    )


_PYTHON_TEST_TOKEN = re.compile(r"(?<![^\s'\"])([^\s'\"]+\.py)(?=$|[\s'\"])")
_RAW_PYTEST = re.compile(r"(?:^|\s)-m\s+pytest(?:\s|$)")


def _specialized_gate_tests(
    repository_root: Path,
    reviewed_gate_names: Sequence[str],
) -> tuple[dict[str, tuple[str, ...]], list[str]]:
    package_document, _ = _load_yaml(repository_root / "package.yaml")
    scripts = package_document.get("scripts")
    if not isinstance(scripts, dict):
        raise CoverageAuditError("package.yaml scripts must be an object")

    reviewed = set(reviewed_gate_names)
    if len(reviewed) != len(reviewed_gate_names):
        raise CoverageAuditError("duplicate reviewed specialized npm gate name")
    unknown_raw_pytest = sorted(
        name
        for name, command in scripts.items()
        if isinstance(name, str)
        and isinstance(command, str)
        and _RAW_PYTEST.search(command)
        and name not in reviewed
    )
    results: dict[str, tuple[str, ...]] = {}
    for name in reviewed_gate_names:
        command = scripts.get(name)
        if not isinstance(command, str) or not _RAW_PYTEST.search(command):
            raise CoverageAuditError(
                f"reviewed specialized npm gate is missing raw pytest invocation: {name}"
            )
        paths: set[str] = set()
        for match in _PYTHON_TEST_TOKEN.finditer(command):
            raw_path = match.group(1).replace("\\", "/")
            if not _is_pytest_filename(PurePosixPath(raw_path).name):
                continue
            normalized = _normalize_relative_path(raw_path)
            path = _require_safe_existing_path(repository_root, normalized)
            if not path.is_file():
                raise CoverageAuditError(
                    f"specialized gate path is not a file: {name}: {normalized}"
                )
            paths.add(normalized)
        if not paths:
            raise CoverageAuditError(
                f"reviewed specialized npm gate names no pytest files: {name}"
            )
        results[name] = tuple(sorted(paths, key=lambda value: (value.casefold(), value)))
    return results, unknown_raw_pytest


def _validate_standalone_cli(path: Path) -> None:
    """Refuse test/collection drift without importing or executing a diagnostic."""
    if not path.is_file() or path.stat().st_size > 4 * 1024 * 1024:
        raise CoverageAuditError("standalone CLI must be a bounded regular source file")
    try:
        tree = ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    except (OSError, UnicodeError, SyntaxError, ValueError, RecursionError) as exc:
        raise CoverageAuditError(f"standalone CLI cannot be parsed: {exc}") from exc

    # Conservatively refuse all test-like definitions and collection hooks,
    # including nested/unittest methods and aliases exported under test names.
    for node in ast.walk(tree):
        names: list[str] = []
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.append(node.name)
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            names.append(node.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            modules = ([node.module or ""] if isinstance(node, ast.ImportFrom)
                       else [alias.name for alias in node.names])
            if any(module.split(".")[0] in {"pytest", "unittest"} for module in modules):
                raise CoverageAuditError("standalone CLI imports a test collection framework")
            names.extend(alias.asname or alias.name.split(".")[0] for alias in node.names)
        if any(name.startswith(("test", "Test", "pytest_")) or name in
               {"load_tests", "__test__"} for name in names):
            raise CoverageAuditError("standalone CLI contains test definitions or collection hooks")
        if isinstance(node, ast.ClassDef) and any(
            isinstance(base, ast.Name) and base.id.endswith("TestCase") or
            isinstance(base, ast.Attribute) and base.attr.endswith("TestCase")
            for base in node.bases
        ):
            raise CoverageAuditError("standalone CLI contains a unittest test class")

    has_main = any(isinstance(node, ast.FunctionDef) and node.name == "main"
                   for node in tree.body)
    def is_main_guard(node: ast.stmt) -> bool:
        if not isinstance(node, ast.If) or not isinstance(node.test, ast.Compare):
            return False
        comparison = node.test
        if (len(comparison.ops) != 1 or not isinstance(comparison.ops[0], ast.Eq)
                or len(comparison.comparators) != 1):
            return False
        operands = (comparison.left, comparison.comparators[0])
        if not (any(isinstance(value, ast.Name) and value.id == "__name__" for value in operands)
                and any(isinstance(value, ast.Constant) and value.value == "__main__"
                        for value in operands)):
            return False
        # Accept direct main(), raise SystemExit(main()), and sys.exit(main()).
        # A nested conditional/function mentioning main is not an entrypoint.
        def calls_main(value: ast.expr | None) -> bool:
            if not isinstance(value, ast.Call):
                return False
            if isinstance(value.func, ast.Name) and value.func.id == "main":
                return True
            is_exit = (isinstance(value.func, ast.Name) and value.func.id == "SystemExit"
                       or isinstance(value.func, ast.Attribute) and value.func.attr == "exit"
                       and isinstance(value.func.value, ast.Name) and value.func.value.id == "sys")
            return bool(is_exit and len(value.args) == 1 and not value.keywords
                        and isinstance(value.args[0], ast.Call)
                        and isinstance(value.args[0].func, ast.Name)
                        and value.args[0].func.id == "main")
        return any(calls_main(statement.value if isinstance(statement, ast.Expr) else statement.exc)
                   for statement in node.body if isinstance(statement, (ast.Expr, ast.Raise)))
    if not has_main or not any(is_main_guard(node) for node in tree.body):
        raise CoverageAuditError("standalone CLI requires main and an explicit __main__ entrypoint")


def build_coverage_report(
    repository_root: Path = REPOSITORY_ROOT,
    *,
    lanes: Sequence[VerificationLane] = LANES,
    reviewed_path_exclusions: Sequence[ReviewedPathExclusion] = REVIEWED_PATH_EXCLUSIONS,
    reviewed_specialized_npm_gates: Sequence[str] = REVIEWED_SPECIALIZED_NPM_GATES,
) -> dict[str, Any]:
    """Build a deterministic lane-coverage report without importing test code."""

    repository_root = Path(repository_root)
    if repository_root.is_symlink() or not repository_root.is_dir():
        raise CoverageAuditError("repository root must be an existing non-linked directory")

    components, registry_sha256 = _load_components(repository_root)
    discovery = _discover_pytest_files(repository_root)
    discovered_files = tuple(discovery["pytest_files"])
    discovered_set = set(discovered_files)

    lane_names: set[str] = set()
    lane_specs: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {}
    for lane in lanes:
        if lane.name in lane_names:
            raise CoverageAuditError(f"duplicate verification lane name: {lane.name}")
        lane_names.add(lane.name)
        lane_specs[lane.name] = _lane_paths(repository_root, lane)

    lane_files: dict[str, list[str]] = {lane.name: [] for lane in lanes}
    owners_by_file: dict[str, list[str]] = {path: [] for path in discovered_files}
    for relative_path in discovered_files:
        for lane in lanes:
            includes, ignores = lane_specs[lane.name]
            if _lane_owns_path(relative_path, includes, ignores):
                lane_files[lane.name].append(relative_path)
                owners_by_file[relative_path].append(lane.name)

    duplicate_lane_owners = {
        path: owners
        for path, owners in owners_by_file.items()
        if len(owners) > 1
    }

    specialized_gates, unknown_raw_pytest_commands = _specialized_gate_tests(
        repository_root, reviewed_specialized_npm_gates
    )
    specialized_owners: dict[str, list[str]] = {}
    missing_specialized_paths: list[str] = []
    for gate_name, paths in specialized_gates.items():
        for path in paths:
            specialized_owners.setdefault(path, []).append(gate_name)
            if path not in discovered_set:
                missing_specialized_paths.append(f"{gate_name}:{path}")

    exclusion_by_path: dict[str, ReviewedPathExclusion] = {}
    exclusion_errors: list[str] = []
    for exclusion in reviewed_path_exclusions:
        normalized = _normalize_relative_path(exclusion.path)
        if exclusion.archive_only and not (repository_root / normalized).exists() and not _has_linked_segment(repository_root, normalized):
            continue
        source_path = _require_safe_existing_path(repository_root, normalized)
        if exclusion.role is not None:
            if exclusion.role != "standalone_cli":
                exclusion_errors.append(f"unknown reviewed exclusion role:{normalized}:{exclusion.role}")
            else:
                try:
                    _validate_standalone_cli(source_path)
                except CoverageAuditError as exc:
                    exclusion_errors.append(f"invalid standalone CLI classification:{normalized}:{exc}")
        if normalized in exclusion_by_path:
            exclusion_errors.append(f"duplicate reviewed path exclusion:{normalized}")
            continue
        if not exclusion.reason.strip() or not exclusion.owner.strip():
            exclusion_errors.append(f"incomplete reviewed path exclusion:{normalized}")
        if normalized not in discovered_set:
            exclusion_errors.append(f"reviewed exclusion is not a discovered pytest file:{normalized}")
        if owners_by_file.get(normalized):
            exclusion_errors.append(f"reviewed exclusion is already lane-owned:{normalized}")
        exclusion_by_path[normalized] = exclusion

    reviewed_exclusions: list[dict[str, Any]] = []
    uncovered_paths: list[str] = []
    lane_owned_paths: list[str] = []
    for path in discovered_files:
        lane_owners = owners_by_file[path]
        if lane_owners:
            lane_owned_paths.append(path)
            continue
        if path in exclusion_by_path:
            exclusion = exclusion_by_path[path]
            reviewed_exclusions.append(
                {
                    "path": path,
                    "owner_kind": "reviewed_path_exclusion",
                    "owners": [exclusion.owner],
                    "reason": exclusion.reason,
                    **({"role": exclusion.role} if exclusion.role is not None else {}),
                }
            )
            continue
        if path in specialized_owners:
            reviewed_exclusions.append(
                {
                    "path": path,
                    "owner_kind": "specialized_npm_gate",
                    "owners": sorted(specialized_owners[path]),
                    "reason": "intentionally invoked only by reviewed specialized npm gate(s)",
                }
            )
            continue
        uncovered_paths.append(path)

    component_counts: dict[str, dict[str, Any]] = {
        component["id"]: {
            "component_id": component["id"],
            "path": component["path"],
            "discovered_pytest_file_count": 0,
            "lane_owned_file_count": 0,
            "reviewed_exclusion_count": 0,
            "uncovered_file_count": 0,
        }
        for component in components
    }
    ownerless_component_paths: list[str] = []
    exclusion_paths = {entry["path"] for entry in reviewed_exclusions}
    lane_owned_set = set(lane_owned_paths)
    uncovered_set = set(uncovered_paths)
    for path in discovered_files:
        component = _component_owner(path, components)
        if component is None:
            ownerless_component_paths.append(path)
            continue
        counts = component_counts[component["id"]]
        counts["discovered_pytest_file_count"] += 1
        if path in lane_owned_set:
            counts["lane_owned_file_count"] += 1
        elif path in exclusion_paths:
            counts["reviewed_exclusion_count"] += 1
        elif path in uncovered_set:
            counts["uncovered_file_count"] += 1

    errors = sorted(
        [
            *(f"linked pytest path:{path}" for path in discovery["linked_test_paths"]),
            *(f"duplicate lane ownership:{path}:{','.join(owners)}" for path, owners in duplicate_lane_owners.items()),
            *(f"uncovered pytest file:{path}" for path in uncovered_paths),
            *(f"pytest file has no registered component:{path}" for path in ownerless_component_paths),
            *(f"specialized gate path was not discovered:{path}" for path in missing_specialized_paths),
            *(f"unreviewed raw-pytest npm command:{name}" for name in unknown_raw_pytest_commands),
            *exclusion_errors,
        ]
    )

    unique_specialized_paths = sorted(
        specialized_owners, key=lambda value: (value.casefold(), value)
    )
    report = {
        "schema": COVERAGE_SCHEMA,
        "valid": not errors,
        "registry": {
            "path": "docs/capabilities/registry.yaml",
            "sha256": registry_sha256,
            "component_count": len(components),
        },
        "discovery": {
            "patterns": ["test_*.py", "*_test.py"],
            "directory_count": discovery["directory_count"],
            "regular_file_count": discovery["file_count"],
            "pytest_file_count": len(discovered_files),
            "skipped_link_count": discovery["skipped_link_count"],
            "linked_test_paths": discovery["linked_test_paths"],
            "limits": {
                "max_directories": MAX_SCANNED_DIRECTORIES,
                "max_regular_files": MAX_SCANNED_FILES,
                "max_pytest_files": MAX_DISCOVERED_TEST_FILES,
            },
        },
        "summary": {
            "lane_count": len(lanes),
            "lane_owned_file_count": len(lane_owned_paths),
            "reviewed_exclusion_count": len(reviewed_exclusions),
            "uncovered_file_count": len(uncovered_paths),
            "duplicate_lane_file_count": len(duplicate_lane_owners),
            "specialized_npm_gate_count": len(specialized_gates),
            "specialized_npm_unique_test_file_count": len(unique_specialized_paths),
            "specialized_npm_lane_reexecution_count": sum(
                1 for path in unique_specialized_paths if owners_by_file.get(path)
            ),
            "specialized_npm_only_exclusion_count": sum(
                1 for entry in reviewed_exclusions if entry["owner_kind"] == "specialized_npm_gate"
            ),
        },
        "lanes": [
            {
                "name": lane.name,
                "description": lane.description,
                "file_count": len(lane_files[lane.name]),
                "files": lane_files[lane.name],
            }
            for lane in lanes
        ],
        "reviewed_exclusions": sorted(
            reviewed_exclusions, key=lambda entry: (entry["path"].casefold(), entry["path"])
        ),
        "specialized_npm_gates": [
            {
                "name": name,
                "test_file_count": len(paths),
                "test_files": list(paths),
            }
            for name, paths in specialized_gates.items()
        ],
        "components": list(component_counts.values()),
        "uncovered_paths": uncovered_paths,
        "duplicate_lane_owners": duplicate_lane_owners,
        "errors": errors,
    }
    return report


def _print_coverage_summary(report: dict[str, Any]) -> None:
    summary = report["summary"]
    registry = report["registry"]
    discovery = report["discovery"]
    status = "passed" if report["valid"] else "failed"
    print(
        "Python lane coverage "
        f"{status}: {registry['component_count']} registered component(s), "
        f"{discovery['pytest_file_count']} pytest file(s), "
        f"{summary['lane_owned_file_count']} lane-owned, "
        f"{summary['reviewed_exclusion_count']} reviewed exclusion(s), "
        f"{summary['uncovered_file_count']} uncovered, "
        f"{summary['duplicate_lane_file_count']} duplicate-lane owner(s)."
    )
    print(
        f"Reviewed specialized npm gates: {summary['specialized_npm_gate_count']} "
        f"gate(s), {summary['specialized_npm_unique_test_file_count']} unique test file(s), "
        f"{summary['specialized_npm_lane_reexecution_count']} lane re-execution(s), "
        f"{summary['specialized_npm_only_exclusion_count']} specialized-only exclusion(s)."
    )
    for error in report["errors"]:
        print(f"coverage error: {error}", file=sys.stderr)


def _selected_lanes(names: Sequence[str]) -> tuple[VerificationLane, ...]:
    if not names:
        return LANES
    requested = set(names)
    return tuple(lane for lane in LANES if lane.name in requested)


def _verification_environment(root: Path) -> dict[str, str]:
    """Expose canonical checkout packages to pytest and its contained children.

    Pytest's pythonpath option changes only its own sys.path. Native/contained
    workers launched with ``python -m`` need the same roots in their inherited
    environment. Preserve explicitly provisioned dependency paths after source.
    """
    environment = os.environ.copy()
    roots = [str(root.resolve() / "python"), str(root.resolve())]
    inherited = environment.get("PYTHONPATH", "")
    environment["PYTHONPATH"] = os.pathsep.join(roots + ([inherited] if inherited else []))
    return environment


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--lane",
        action="append",
        choices=[lane.name for lane in LANES],
        default=[],
        help="run only this lane; repeat to select multiple lanes",
    )
    parser.add_argument("--list", action="store_true", help="list lanes without running pytest")
    parser.add_argument(
        "--release-acceptance", action="store_true",
        help="run every test but accept only the exact owner-forfeited TEST-006 failures for release",
    )
    coverage_group = parser.add_mutually_exclusive_group()
    coverage_group.add_argument(
        "--check-coverage",
        action="store_true",
        help="fail unless every discovered pytest file has one lane or a reviewed exclusion",
    )
    coverage_group.add_argument(
        "--describe-coverage",
        action="store_true",
        help="print the deterministic import-free coverage report as YAML",
    )
    args = parser.parse_args(argv)

    if (args.check_coverage or args.describe_coverage) and (args.lane or args.list or args.release_acceptance):
        parser.error("coverage auditing cannot be combined with --lane or --list")
    if args.check_coverage or args.describe_coverage:
        try:
            report = build_coverage_report()
        except CoverageAuditError as exc:
            print(f"Python lane coverage configuration error: {exc}", file=sys.stderr)
            return 2
        if args.describe_coverage:
            print(dumps(report, sort_keys=True))
        else:
            _print_coverage_summary(report)
        return 0 if report["valid"] else 1

    selected = _selected_lanes(args.lane)
    if args.list:
        for lane in selected:
            print(f"{lane.name}: {lane.description}")
        return 0

    report_directory = None
    if args.release_acceptance:
        scratch = REPOSITORY_ROOT / "tmp"
        scratch.mkdir(exist_ok=True)
        report_directory = Path(tempfile.mkdtemp(prefix="python-release-acceptance-", dir=scratch))
        print(f"Release acceptance reports: {report_directory}", flush=True)

    for index, lane in enumerate(selected, start=1):
        print(
            f"[MetaClaw Python verification {index}/{len(selected)}] "
            f"{lane.name}: {lane.description}",
            flush=True,
        )
        release_args = () if report_directory is None else (
            "-p", "scripts.pytest_release_acceptance",
            "--metaclaw-release-policy", str(REPOSITORY_ROOT / "scripts/release-test-acceptance.yaml"),
            "--metaclaw-release-lane", lane.name,
            "--metaclaw-release-report", str(report_directory / f"{lane.name}.yaml"),
        )
        command = (sys.executable, "-m", "pytest", "-q", *release_args, *lane.pytest_args)
        environment = _verification_environment(REPOSITORY_ROOT)
        completed = subprocess.run(
            command,
            cwd=REPOSITORY_ROOT,
            env=environment,
            check=False,
            shell=False,
        )
        if completed.returncode != 0:
            print(f"Python verification lane failed: {lane.name}", file=sys.stderr)
            return completed.returncode or 1
        if report_directory is not None:
            try:
                report = read_yaml(report_directory / f"{lane.name}.yaml")
                if (report["schema"] != "metaclaw.release-test-acceptance/1" or report["lane"] != lane.name
                        or report["release_exit_code"] != 0
                        or report["status"] not in {"passed", "accepted_with_known_failures"}):
                    raise ValueError("unexpected release acceptance result")
            except (OSError, ValueError, KeyError, TypeError) as exc:
                print(f"Missing or invalid release acceptance report for {lane.name}: {exc}", file=sys.stderr)
                return 1

    if report_directory is None:
        print(f"Python verification passed: {len(selected)} isolated lane(s).")
    else:
        print(f"Python release verification accepted: {len(selected)} isolated lane(s). Reports: {report_directory}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
