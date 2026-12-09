#!/usr/bin/env python3
"""Fail-closed gate for the retained native-Maxwell reassembly pilot.

The default path verifies the reviewed directory byte-for-byte and replays the
output-level benchmark from its retained adapted runs.  It does not reread raw
port traces and it does not claim independent evaluator attestation.  The
expensive coordinator resume (all 216 raw native reports) is opt-in and is
guarded so that it cannot launch a new solver execution.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import hashlib
import hmac
import json as original_json  # Exact original study inspection only.
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence


ROOT = Path(__file__).resolve().parents[1]
PYTHON_ROOT = ROOT / "python"
SIMULATION_ROOT = ROOT / "python" / "simulation"
for _path in (ROOT, SIMULATION_ROOT, PYTHON_ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from metaclaw_core import yaml_io  # noqa: E402
from canonical_jcs import jcs_json, sha256_jcs  # noqa: E402
from scientific_compiler import native_maxwell_external_handoff as handoff  # noqa: E402
from scientific_compiler.native_maxwell_reassembly_benchmark import (  # noqa: E402
    FAMILIES,
    ROLES,
)
import scripts.run_native_maxwell_reassembly_study as coordinator  # noqa: E402


class NativeMaxwellStudyVerificationError(RuntimeError):
    """Raised when retained native-Maxwell evidence fails closed."""


def replay_native_maxwell_reassembly(
    report: Mapping[str, Any],
    study_spec: Mapping[str, Any],
    declarations: Mapping[str, Any],
    runs: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Replay through the existing hash-pinned, clone-portable benchmark path."""

    return handoff._portable_benchmark_replay(
        report, study_spec, declarations, runs
    )


DEFAULT_ARTIFACT_DIR = (
    ROOT / "research" / "artifacts" / "native_maxwell_reassembly_study_2026-08-14-v2"
)

TREE_DOMAIN = b"metaclaw.native-maxwell-study-tree/1.0\0"
REVIEWED_TREE_SHA256 = (
    "364ac00347208482571e539699fa71cce153d113a01cd5f587bfda34e214a9b0"
)
REVIEWED_TREE_FILE_COUNT = 4_327
REVIEWED_TREE_SIZE_BYTES = 91_071_745

TOP_LEVEL_FILE_SHA256 = {
    "native-maxwell-benchmark-report.json": (
        "30adbc46c21a7f394ac970b23a97a0efa19fc358184982ce3a9cc63b8b1d42bf"
    ),
    "native-maxwell-mesh-robustness.json": (
        "0a3407e787d05386c00b085eecce662ad56e9c3c918174af05ff5062f2439b31"
    ),
    "native-maxwell-study-manifest.json": (
        "0e508d484a79483ed1b63e2f0f8ef8e07c7bde02a813b45a61e534c283e4eb86"
    ),
    "native-run-requests.json": (
        "601e351da65fb63219c6904d29f31ca509699130d0d273abc47a168b9abcae80"
    ),
    "native-study-precommit.json": (
        "226576c5238e7bf31a94eca345acdae62c6d05ba06ee37bbb86b12d1dda9a128"
    ),
    "participant-declarations.json": (
        "9178da07f7d8f8dd29ea9c6ef3d4b50ff8979dc2d14a75e109ef3e26bd0c66ec"
    ),
    "study-spec.json": (
        "fbb8752e2b4bf6923a68eea2281bb0b40d0b530da033ea0625d32b4cccdc7ef3"
    ),
}

STUDY_SPEC_SHA256 = "50cd8b467142fe7cf31cee247aa0df9e3e8b6f71690e832914fb04b75395113d"
DECLARATIONS_BODY_SHA256 = (
    "50a0f0f3f48aec8588514b61908e201b94e3fc5ad98bc7e4f8cc81ab8d32d508"
)
REQUEST_SET_SHA256 = "f0266fd14d61b25d49c6e1e037732aba4df9bfdd14b9a27a1806c97753dfce3e"
PRECOMMIT_SHA256 = "cc285cc9473891f906558f3fb2992b29dc40114f5fae65503020b1bff6074fcd"
SOURCE_MANIFEST_SHA256 = (
    "f158f067a4ac0a84ec19499a69ccec7dc09faac985e5d231f3646a0d365b5ccb"
)
RUNTIME_MANIFEST_SHA256 = (
    "f4aace3fb9ead9a3ff0e8ac0313b94486e195cc22d8f7ea52943f7e12b598033"
)
STUDY_MANIFEST_SHA256 = (
    "629f145df212d0826d6e4fab9f206aa0bf431d5e1b01cf7479fb010e989b0175"
)
BENCHMARK_REPORT_SHA256 = (
    "b887510475f227ed2ed5c1d7b4edab1e79243b65389737529137b58da293ccfe"
)
MESH_ROBUSTNESS_REPORT_SHA256 = (
    "8cb23cac1cde994b57ddb58e9be014c1fa10104d1b216d3fc3fcc1979e0be7cd"
)
POLICY_SHA256 = "e6b6a5cf02be971ce84136de9fd7a5ef765a226c45cc41854accb3a199102b19"

SOURCE_IDENTITIES = {
    "benchmark": (
        "python/simulation/scientific_compiler/native_maxwell_reassembly_benchmark.py",
        "88db7abdce49e2ce7abb7c124a71ac01aa87296b409c8d9c92d4f2ebcecee5d2",
    ),
    "broker": (
        "python/simulation/scientific_compiler/native_maxwell_reassembly.py",
        "b60c196890633348e4d4f99e9b6f2885188abae3b9693b74e738d548d66b5048",
    ),
    "coordinator": (
        "scripts/run_native_maxwell_reassembly_study.py",
        "caf7f7123256ec6c22a0a5f0d75425982dfe1affd6340fee8525db2c0bcaaf73",
    ),
    "evaluator_mapper": (
        "scripts/native_maxwell_evaluator_mapper.py",
        "105cb4b8381b0afb5cc231c2c9824905faa60d8a467350533f23221fd50b1f6c",
    ),
    "native_worker": (
        "scripts/native_maxwell_openems_evaluator.py",
        "1aa9d30c33b6f27f30bb1fbda63ee6ef281b4c28a0c2d4bb7c24082daf77611a",
    ),
    "participant_compiler": (
        "scripts/compile_native_maxwell_participant.py",
        "cb84ea9298fda8262e8db6fa407f99fb8392d9e47c95b9264cfe0e64fbc1f8a6",
    ),
    "sut_mapper": (
        "scripts/native_maxwell_sut_mapper.py",
        "2de4676dfcc7367d4243ae7b6ce39713fec97ab694f9677bec6904140ecb5b7f",
    ),
}

LOCAL_SCOPE = {
    "frequency_bins_counted_as_independent_cases": False,
    "independent_evaluator_attestation": False,
    "local_native_separate_path_pilot": True,
    "mesh_levels_counted_as_independent_cases": False,
    "native_uniform_B2_certificate": False,
    "operator_matrices_exported": False,
    "performance_claim_authorized": False,
    "publication_authorized": False,
}

BENCHMARK_CLAIMS = {
    "fault_arrays_derived_from_clean": False,
    "frequency_bins_counted_as_independent_cases": False,
    "independent_evaluator_attestation": False,
    "native_uniform_B2_certificate": False,
    "operator_matrices_exported": False,
    "participant_declarations_semantically_replayed_from_bound_source": True,
    "performance_claim_authorized": False,
    "physical_fault_models_executed_natively": True,
    "publication_authorized": False,
    "raw_sparameters_independently_recomputed": True,
    "sut_and_evaluator_parameter_mapping_sources_distinct": True,
}

BENCHMARK_LIMITATIONS = [
    "same_team_local_execution_is_not_independent_evaluator_attestation",
    "native_evidence_is_output_level_and_does_not_export_A_D_C",
    "case_catalog_is_fixed_and_not_a_sampled_population",
    "frequency_and_signed_endpoint_measurements_are_repeated_measures",
    "shared_native_backend_does_not_prove_disjoint_implementation_ancestry",
    "run_authorization_requires_separate_broker_artifact_replay",
    "signed_half_step_is_a_preregistered_conformance_amplitude_not_an_independent_case",
    "no_solver_run_reduction_or_performance_claim",
]

MANIFEST_LIMITATIONS = [
    "same_team_local_execution_is_not_independent_evaluator_attestation",
    "production_openems_translator_is_outside_this_research_pilot",
    "native_evidence_is_output_level_and_does_not_export_A_D_C",
    "case_catalog_is_fixed_and_not_a_sampled_population",
    "frequency_signed_endpoint_and_mesh_measurements_are_repeated_measures",
    "shared_openems_backend_does_not_prove_disjoint_implementation_ancestry",
    "no_solver_run_reduction_or_performance_claim",
]

MESH_LIMITATIONS = [
    "mesh_levels_are_repeated_measures_not_independent_cases",
    "frequency_bins_are_repeated_measures_not_independent_cases",
    "one_fixed_case_per_family_is_not_a_population_sample",
    "no_performance_or_solver_speedup_claim",
]

EXPECTED_SUMMARY = {
    "case_pass_count": 18,
    "correct_declaration_accept_count": 18,
    "correct_sut_control_pass_count": 18,
    "cross_reassembly_wrong_reject_count": 18,
    "evaluator_assembly_source_sha256": [SOURCE_IDENTITIES["evaluator_mapper"][1]],
    "physical_case_count": 18,
    "physical_solver_execution_count": 162,
    "pristine_control_pass_count": 18,
    "self_affine_wrong_false_accept_count": 18,
    "sut_and_evaluator_assembly_sources_distinct": True,
    "sut_assembly_source_sha256": [SOURCE_IDENTITIES["sut_mapper"][1]],
    "sut_nominal_control_pass_count": 18,
    "unique_execution_count": 162,
}

EXPECTED_COHORT_COUNTS = {
    "primary-cppw30": 162,
    "mesh-robustness-cppw20": 18,
    "mesh-robustness-cppw30": 18,
    "mesh-robustness-cppw40": 18,
}


@dataclass(frozen=True)
class TreeIdentity:
    sha256: str
    file_count: int
    size_bytes: int


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise NativeMaxwellStudyVerificationError(message)


def _is_reparse(path: Path) -> bool:
    try:
        metadata = path.lstat()
    except OSError:
        return False
    return path.is_symlink() or bool(getattr(metadata, "st_file_attributes", 0) & 0x400)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    try:
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
    except OSError as error:
        raise NativeMaxwellStudyVerificationError(
            f"could not hash retained file {path}: {error}"
        ) from error
    return digest.hexdigest()


def _sha256_json(value: Any) -> str:
    try:
        return sha256_jcs(value, max_bytes=64_000_000)[1]
    except (TypeError, ValueError) as error:
        raise NativeMaxwellStudyVerificationError(
            f"non-canonical JSON value: {error}"
        ) from error


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise NativeMaxwellStudyVerificationError(
                f"duplicate JSON object key is forbidden: {key}"
            )
        result[key] = value
    return result


def _reject_nonfinite(token: str) -> None:
    raise NativeMaxwellStudyVerificationError(
        f"non-finite JSON token is forbidden: {token}"
    )


def _load_json_object(path: Path, label: str = "JSON artifact") -> dict[str, Any]:
    try:
        _require(not _is_reparse(path), f"{label} must not be a link or reparse point")
        resolved = path.resolve(strict=True)
        _require(resolved.is_file(), f"{label} is not a regular file")
        value = original_json.loads(
            resolved.read_text(encoding="utf-8"),
            object_pairs_hook=_unique_object,
            parse_constant=_reject_nonfinite,
        )
    except NativeMaxwellStudyVerificationError:
        raise
    except (OSError, UnicodeError, original_json.JSONDecodeError) as error:
        raise NativeMaxwellStudyVerificationError(
            f"could not load {label}: {error}"
        ) from error
    _require(isinstance(value, dict), f"{label} must be a JSON object")
    return value


def _tree_identity(root: Path) -> TreeIdentity:
    root = Path(root)
    _require(root.exists(), "native-Maxwell artifact directory does not exist")
    _require(root.is_dir(), "native-Maxwell artifact path is not a directory")
    _require(not _is_reparse(root), "artifact directory cannot be a reparse point")
    files: list[tuple[str, Path]] = []
    try:
        for entry in root.rglob("*"):
            _require(
                not _is_reparse(entry),
                f"artifact tree contains a link or reparse point: {entry}",
            )
            if entry.is_file():
                files.append((entry.relative_to(root).as_posix(), entry))
            else:
                _require(entry.is_dir(), f"artifact tree has a special entry: {entry}")
    except OSError as error:
        raise NativeMaxwellStudyVerificationError(
            f"could not enumerate artifact tree: {error}"
        ) from error
    files.sort(key=lambda item: item[0])
    digest = hashlib.sha256(TREE_DOMAIN)
    total_size = 0
    for relative, path in files:
        try:
            before = path.stat()
            _require(before.st_size >= 0, f"invalid artifact size: {relative}")
            file_digest = hashlib.sha256()
            size = 0
            with path.open("rb") as handle:
                for block in iter(lambda: handle.read(1024 * 1024), b""):
                    size += len(block)
                    file_digest.update(block)
            after = path.stat()
        except OSError as error:
            raise NativeMaxwellStudyVerificationError(
                f"could not read artifact tree entry {relative}: {error}"
            ) from error
        _require(
            size == before.st_size == after.st_size,
            f"artifact changed while hashing: {relative}",
        )
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(size.to_bytes(8, "big"))
        digest.update(file_digest.digest())
        total_size += size
    return TreeIdentity(digest.hexdigest(), len(files), total_size)


def _verify_tree_identity(
    root: Path,
    *,
    expected_sha256: str = REVIEWED_TREE_SHA256,
    expected_file_count: int = REVIEWED_TREE_FILE_COUNT,
    expected_size_bytes: int = REVIEWED_TREE_SIZE_BYTES,
) -> TreeIdentity:
    identity = _tree_identity(root)
    _require(
        hmac.compare_digest(identity.sha256, expected_sha256),
        "native-Maxwell artifact tree SHA-256 is not the reviewed value",
    )
    _require(
        identity.file_count == expected_file_count,
        "native-Maxwell artifact tree file count drifted",
    )
    _require(
        identity.size_bytes == expected_size_bytes,
        "native-Maxwell artifact tree byte count drifted",
    )
    return identity


def _load_strict_json_tree(root: Path) -> dict[str, dict[str, Any]]:
    loaded: dict[str, dict[str, Any]] = {}
    for path in sorted(
        root.rglob("*.json"), key=lambda item: item.relative_to(root).as_posix()
    ):
        relative = path.relative_to(root).as_posix()
        loaded[relative] = _load_json_object(path, relative)
    return loaded


def _verify_top_level_hashes(root: Path) -> None:
    for name, expected in TOP_LEVEL_FILE_SHA256.items():
        actual = _sha256_file(root / name)
        _require(
            hmac.compare_digest(actual, expected),
            f"reviewed top-level file SHA-256 drifted: {name}",
        )


def _verify_digest(
    value: Mapping[str, Any], field: str, expected: str, label: str
) -> None:
    body = dict(value)
    claimed = body.pop(field, None)
    _require(claimed == expected, f"{label} reviewed {field} drifted")
    _require(claimed == _sha256_json(body), f"{label} internal {field} mismatch")


def _verify_internal_commitments(files: Mapping[str, Mapping[str, Any]]) -> None:
    spec = files["study-spec.json"]
    declarations = files["participant-declarations.json"]
    requests = files["native-run-requests.json"]
    precommit = files["native-study-precommit.json"]
    report = files["native-maxwell-benchmark-report.json"]
    mesh = files["native-maxwell-mesh-robustness.json"]
    manifest = files["native-maxwell-study-manifest.json"]

    _require(_sha256_json(spec) == STUDY_SPEC_SHA256, "study-spec identity drifted")
    _verify_digest(
        declarations,
        "body_sha256",
        DECLARATIONS_BODY_SHA256,
        "participant declarations",
    )
    _verify_digest(requests, "request_set_sha256", REQUEST_SET_SHA256, "request set")
    _verify_digest(precommit, "precommit_sha256", PRECOMMIT_SHA256, "precommit")
    _verify_digest(report, "report_sha256", BENCHMARK_REPORT_SHA256, "benchmark")
    _verify_digest(
        mesh,
        "report_sha256",
        MESH_ROBUSTNESS_REPORT_SHA256,
        "mesh robustness",
    )
    _verify_digest(manifest, "manifest_sha256", STUDY_MANIFEST_SHA256, "study manifest")

    _require(
        _sha256_json(precommit.get("source_manifest")) == SOURCE_MANIFEST_SHA256
        and precommit.get("source_manifest_sha256") == SOURCE_MANIFEST_SHA256,
        "source-manifest commitment mismatch",
    )
    _require(
        _sha256_json(precommit.get("runtime_manifest")) == RUNTIME_MANIFEST_SHA256
        and precommit.get("runtime_manifest_sha256") == RUNTIME_MANIFEST_SHA256,
        "runtime-manifest commitment mismatch",
    )
    _require(
        precommit.get("study_spec_sha256") == STUDY_SPEC_SHA256
        and precommit.get("participant_declarations_sha256") == DECLARATIONS_BODY_SHA256
        and precommit.get("request_set_sha256") == REQUEST_SET_SHA256,
        "precommit cross-file commitment mismatch",
    )
    _require(
        report.get("study_spec_sha256") == STUDY_SPEC_SHA256
        and _sha256_json(report.get("study_spec")) == STUDY_SPEC_SHA256
        and report.get("policy_sha256") == POLICY_SHA256
        and _sha256_json(report.get("policy")) == POLICY_SHA256,
        "benchmark study/policy commitment mismatch",
    )
    _require(
        manifest.get("source_manifest_sha256") == SOURCE_MANIFEST_SHA256
        and manifest.get("runtime_manifest_sha256") == RUNTIME_MANIFEST_SHA256,
        "study-manifest source/runtime commitment mismatch",
    )


def _verify_claim_scope(
    report: Mapping[str, Any],
    manifest: Mapping[str, Any],
    mesh: Mapping[str, Any],
    precommit: Mapping[str, Any],
) -> None:
    _require(report.get("claims") == BENCHMARK_CLAIMS, "benchmark claims drifted")
    _require(
        report.get("limitations") == BENCHMARK_LIMITATIONS,
        "benchmark limitations drifted",
    )
    _require(report.get("summary") == EXPECTED_SUMMARY, "benchmark summary drifted")
    _require(
        report.get("terminal") == "local_native_separate_path_pilot",
        "benchmark terminal drifted",
    )
    for label, value in (
        ("precommit", precommit),
        ("study manifest", manifest),
        ("mesh robustness", mesh),
    ):
        _require(value.get("scope") == LOCAL_SCOPE, f"{label} scope drifted")
    _require(
        manifest.get("terminal") == "local_native_separate_path_pilot"
        and manifest.get("limitations") == MANIFEST_LIMITATIONS,
        "study-manifest terminal or limitations drifted",
    )
    _require(
        mesh.get("terminal") == "local_native_mesh_robustness_pilot"
        and mesh.get("limitations") == MESH_LIMITATIONS,
        "mesh terminal or limitations drifted",
    )
    _require(
        mesh.get("design")
        == {
            "families": list(FAMILIES),
            "fixed_case_per_family": "case-006",
            "fixed_port_plane_increment_across_mesh": True,
            "mesh_cells_per_wavelength": [20, 30, 40],
            "one_factor_at_a_time_mesh_only": True,
            "physical_solver_execution_count": 54,
            "roles": [role for role in ROLES if role.startswith("evaluator_")],
        },
        "mesh robustness design drifted",
    )


def _verify_source_manifest(precommit: Mapping[str, Any]) -> dict[str, str]:
    source_manifest = precommit.get("source_manifest")
    _require(isinstance(source_manifest, Mapping), "source manifest is missing")
    _require(set(source_manifest) == set(SOURCE_IDENTITIES), "source inventory drifted")
    verified: dict[str, str] = {}
    for component, (relative, expected) in SOURCE_IDENTITIES.items():
        entry = source_manifest[component]
        _require(isinstance(entry, Mapping), f"source entry is invalid: {component}")
        _require(
            set(entry) == {"path", "sha256", "size_bytes"},
            f"source entry fields drifted: {component}",
        )
        retained_path = str(entry.get("path", "")).replace("\\", "/").lower()
        _require(
            retained_path.endswith("/" + relative.lower()),
            f"source path binding drifted: {component}",
        )
        _require(entry.get("sha256") == expected, f"source hash drifted: {component}")
        current = ROOT / relative
        actual = _sha256_file(current)
        _require(
            hmac.compare_digest(actual, expected),
            f"current native-Maxwell source hash drift: {relative}",
        )
        _require(
            entry.get("size_bytes") == current.stat().st_size,
            f"current native-Maxwell source size drift: {relative}",
        )
        verified[relative] = actual
    return verified


def _artifact_reference(
    root: Path,
    reference: Any,
    label: str,
    *,
    expected_relative: str | None = None,
) -> Path:
    _require(isinstance(reference, Mapping), f"{label} reference is invalid")
    _require(
        set(reference) == {"path", "sha256", "size_bytes"},
        f"{label} reference fields drifted",
    )
    raw_relative = reference.get("path")
    _require(isinstance(raw_relative, str) and raw_relative, f"{label} path is invalid")
    relative = Path(raw_relative)
    _require(not relative.is_absolute(), f"{label} path must be relative")
    normalized = relative.as_posix()
    _require(
        normalized not in {".", ".."}
        and not normalized.startswith("../")
        and "/../" not in f"/{normalized}/",
        f"{label} path escapes the artifact root",
    )
    if expected_relative is not None:
        _require(normalized == expected_relative, f"{label} path binding drifted")
    root_resolved = root.resolve(strict=True)
    path = (root / relative).resolve(strict=True)
    _require(path.is_relative_to(root_resolved), f"{label} path escapes artifact root")
    _require(not _is_reparse(path) and path.is_file(), f"{label} is not a regular file")
    size = path.stat().st_size
    _require(reference.get("size_bytes") == size, f"{label} size mismatch")
    actual = _sha256_file(path)
    _require(
        isinstance(reference.get("sha256"), str)
        and hmac.compare_digest(str(reference["sha256"]), actual),
        f"{label} SHA-256 mismatch",
    )
    return path


def _expected_run_keys(spec: Mapping[str, Any]) -> set[tuple[str, str, str]]:
    points = spec.get("operating_points")
    _require(isinstance(points, list) and len(points) == 18, "case catalog drifted")
    identifiers = [str(point.get("operating_point_id")) for point in points]
    _require(len(set(identifiers)) == 18, "case IDs are not unique")
    keys = {
        ("primary-cppw30", identifier, role)
        for identifier in identifiers
        for role in ROLES
    }
    fixed_ids = {f"{family}-006" for family in FAMILIES}
    evaluator_roles = [role for role in ROLES if role.startswith("evaluator_")]
    keys.update(
        (f"mesh-robustness-cppw{mesh}", identifier, role)
        for mesh in (20, 30, 40)
        for identifier in fixed_ids
        for role in evaluator_roles
    )
    return keys


def _verify_manifest_run_inventory_shape(
    manifest: Mapping[str, Any], spec: Mapping[str, Any]
) -> set[tuple[str, str, str]]:
    entries = manifest.get("run_entries")
    _require(
        isinstance(entries, list) and len(entries) == 216, "run inventory is not 216"
    )
    _require(
        manifest.get("mode") == "full"
        and manifest.get("primary_study_completed") is True
        and manifest.get("primary_physical_case_count") == 18
        and manifest.get("primary_physical_solver_execution_count") == 162
        and manifest.get("mesh_robustness_physical_solver_execution_count") == 54
        and manifest.get("total_physical_solver_execution_count") == 216,
        "study-manifest execution counts drifted",
    )
    keys: list[tuple[str, str, str]] = []
    execution_ids: list[str] = []
    worker_hashes: list[str] = []
    adapted_paths: list[str] = []
    for entry in entries:
        _require(isinstance(entry, Mapping), "run entry is not an object")
        _require(
            set(entry)
            == {
                "adapted_report",
                "cohort",
                "execution_id",
                "operating_point_id",
                "role",
                "worker_report_sha256",
            },
            "run entry fields drifted",
        )
        key = (
            str(entry.get("cohort")),
            str(entry.get("operating_point_id")),
            str(entry.get("role")),
        )
        keys.append(key)
        execution_ids.append(str(entry.get("execution_id")))
        worker_hashes.append(str(entry.get("worker_report_sha256")))
        reference = entry.get("adapted_report")
        _require(isinstance(reference, Mapping), "adapted report reference is invalid")
        adapted_paths.append(str(reference.get("path")))
    _require(
        set(keys) == _expected_run_keys(spec), "run cohort/case/role inventory drifted"
    )
    _require(len(set(keys)) == 216, "run cohort/case/role keys are not unique")
    _require(len(set(execution_ids)) == 216, "native execution IDs are not unique")
    _require(
        all(
            len(value) == 32
            and all(character in "0123456789abcdef" for character in value)
            for value in execution_ids
        ),
        "native execution ID format is invalid",
    )
    _require(len(set(worker_hashes)) == 216, "worker report hashes are not unique")
    _require(len(set(adapted_paths)) == 216, "adapted report paths are not unique")
    _require(
        Counter(key[0] for key in keys) == Counter(EXPECTED_COHORT_COUNTS),
        "run cohort counts drifted",
    )
    return set(keys)


def _verify_requests(
    requests: Mapping[str, Any], spec: Mapping[str, Any]
) -> dict[tuple[str, str, str], Mapping[str, Any]]:
    _require(
        requests.get("schema") == "metaclaw.native-maxwell-study-request-set/1.0"
        and requests.get("mode") == "full"
        and requests.get("include_mesh_robustness") is True
        and requests.get("primary_mesh_cells_per_wavelength") == 30,
        "request-set envelope drifted",
    )
    entries = requests.get("entries")
    _require(
        isinstance(entries, list) and len(entries) == 216, "request count is not 216"
    )
    by_key: dict[tuple[str, str, str], Mapping[str, Any]] = {}
    for entry in entries:
        _require(isinstance(entry, Mapping), "request entry is invalid")
        _require(
            set(entry) == {"cohort", "request", "worker_case", "worker_case_sha256"},
            "request entry fields drifted",
        )
        request = entry.get("request")
        worker_case = entry.get("worker_case")
        _require(isinstance(request, Mapping), "native request is invalid")
        _require(isinstance(worker_case, Mapping), "native worker case is invalid")
        request_body = dict(request)
        request_hash = request_body.pop("request_sha256", None)
        _require(
            isinstance(request_hash, str)
            and request_hash == _sha256_json(request_body),
            "native request SHA-256 mismatch",
        )
        _require(
            entry.get("worker_case_sha256") == _sha256_json(worker_case),
            "worker-case SHA-256 mismatch",
        )
        point = request.get("operating_point")
        _require(isinstance(point, Mapping), "request operating point is invalid")
        key = (
            str(entry.get("cohort")),
            str(point.get("operating_point_id")),
            str(request.get("role")),
        )
        _require(key not in by_key, "duplicate native request key")
        by_key[key] = request
    _require(set(by_key) == _expected_run_keys(spec), "request inventory drifted")
    try:
        expected_tasks = coordinator._tasks_for(spec, "full", True)
        expected = coordinator._request_set("full", True, expected_tasks)
    except Exception as error:
        raise NativeMaxwellStudyVerificationError(
            f"request semantic replay failed: {error}"
        ) from error
    _require(
        jcs_json(expected) == jcs_json(requests), "request semantic replay mismatch"
    )
    return by_key


def _verify_retained_runs(
    root: Path,
    json_files: Mapping[str, Mapping[str, Any]],
    manifest: Mapping[str, Any],
    requests: Mapping[str, Any],
    spec: Mapping[str, Any],
) -> tuple[list[dict[str, Any]], dict[tuple[str, str, str], dict[str, Any]]]:
    _verify_manifest_run_inventory_shape(manifest, spec)
    request_by_key = _verify_requests(requests, spec)
    adapted_by_key: dict[tuple[str, str, str], dict[str, Any]] = {}
    execution_ids: set[str] = set()
    artifact_manifests: set[str] = set()
    for entry in manifest["run_entries"]:
        cohort = str(entry["cohort"])
        case_id = str(entry["operating_point_id"])
        role = str(entry["role"])
        key = (cohort, case_id, role)
        expected_relative = f"runs/{cohort}/{case_id}/{role}/benchmark-run.json"
        adapted_path = _artifact_reference(
            root,
            entry["adapted_report"],
            f"adapted report {key}",
            expected_relative=expected_relative,
        )
        adapted = dict(json_files[adapted_path.relative_to(root).as_posix()])
        adapted_body = dict(adapted)
        adapted_hash = adapted_body.pop("report_sha256", None)
        _require(
            isinstance(adapted_hash, str)
            and adapted_hash == _sha256_json(adapted_body),
            f"adapted report internal SHA-256 mismatch: {key}",
        )
        _require(
            adapted.get("execution_id") == entry["execution_id"]
            and adapted.get("operating_point_id") == case_id
            and adapted.get("role") == role,
            f"adapted report manifest binding mismatch: {key}",
        )
        request = request_by_key[key]
        _require(
            adapted.get("request_sha256") == request.get("request_sha256"),
            f"adapted report request binding mismatch: {key}",
        )
        expected_source = (
            SOURCE_IDENTITIES["evaluator_mapper"][1]
            if role.startswith("evaluator_")
            else SOURCE_IDENTITIES["sut_mapper"][1]
        )
        _require(
            adapted.get("assembly_source_sha256") == expected_source,
            f"adapted assembly source binding mismatch: {key}",
        )
        for field, expected in (
            ("native_execution_verified", True),
            ("raw_sparameters_independently_recomputed", True),
            ("fault_arrays_derived_from_clean", False),
            ("operator_matrices_exported", False),
            ("native_uniform_B2_certificate", False),
            ("performance_claim_authorized", False),
        ):
            _require(
                adapted.get(field) is expected, f"adapted scope drift: {key}.{field}"
            )
        execution_ids.add(str(adapted["execution_id"]))
        artifact_manifests.add(str(adapted.get("artifact_manifest_sha256")))

        raw_relative = (
            f"runs/{cohort}/{case_id}/{role}/solver/native-maxwell-report.json"
        )
        raw = json_files.get(raw_relative)
        _require(isinstance(raw, Mapping), f"worker report is missing: {key}")
        _require(
            raw.get("report_sha256") == entry["worker_report_sha256"]
            and raw.get("execution_id") == entry["execution_id"],
            f"worker report manifest binding mismatch: {key}",
        )
        adapted_by_key[key] = adapted
    _require(len(execution_ids) == 216, "adapted execution IDs are not unique")
    _require(
        len(artifact_manifests) == 216,
        "adapted artifact-manifest commitments are not unique",
    )

    primary = [
        adapted_by_key[key]
        for key in sorted(adapted_by_key)
        if key[0] == "primary-cppw30"
    ]
    _require(len(primary) == 162, "primary adapted-run count is not 162")
    return primary, adapted_by_key


def _verify_manifest_artifact_references(
    root: Path, manifest: Mapping[str, Any]
) -> None:
    expected = {
        "precommit": "native-study-precommit.json",
        "study_spec": "study-spec.json",
        "participant_declarations": "participant-declarations.json",
        "request_set": "native-run-requests.json",
        "benchmark_report": "native-maxwell-benchmark-report.json",
        "mesh_robustness_report": "native-maxwell-mesh-robustness.json",
    }
    for key, relative in expected.items():
        _artifact_reference(
            root,
            manifest.get(key),
            f"study manifest {key}",
            expected_relative=relative,
        )


def _fast_output_semantic_replay(
    report: Mapping[str, Any],
    mesh_report: Mapping[str, Any],
    spec: Mapping[str, Any],
    declarations: Mapping[str, Any],
    primary_runs: Sequence[Mapping[str, Any]],
    adapted_by_key: Mapping[tuple[str, str, str], Mapping[str, Any]],
) -> dict[str, Any]:
    try:
        replay = replay_native_maxwell_reassembly(
            report, spec, declarations, primary_runs
        )
        rebuilt_mesh = coordinator._mesh_robustness_report(declarations, adapted_by_key)
    except Exception as error:
        raise NativeMaxwellStudyVerificationError(
            f"retained output semantic replay failed: {error}"
        ) from error
    _require(replay.get("valid") is True, "benchmark semantic replay was not valid")
    _require(
        replay.get("physical_case_count") == 18
        and replay.get("physical_solver_execution_count") == 162
        and replay.get("publication_authorized") is False,
        "benchmark semantic replay scope/count drifted",
    )
    _require(
        jcs_json(rebuilt_mesh) == jcs_json(mesh_report),
        "mesh robustness semantic replay mismatch",
    )
    return {
        "status": "verified_in_this_invocation",
        "executed_now": True,
        "source": "retained_adapted_native_runs",
        "raw_trace_reassembly_executed_now": False,
        "physical_case_count": 18,
        "primary_physical_solver_execution_count": 162,
        "mesh_robustness_physical_solver_execution_count": 54,
    }


def _runtime_file(reference: Mapping[str, Any], label: str) -> None:
    _require(
        set(reference) == {"path", "sha256", "size_bytes"},
        f"{label} identity fields drifted",
    )
    path = Path(str(reference.get("path", "")))
    _require(path.is_absolute(), f"{label} path is not absolute")
    _require(not _is_reparse(path) and path.is_file(), f"{label} is unavailable")
    _require(
        path.stat().st_size == reference.get("size_bytes"), f"{label} size drifted"
    )
    _require(
        hmac.compare_digest(_sha256_file(path), str(reference.get("sha256"))),
        f"{label} SHA-256 drifted",
    )


def _verify_local_runtime(precommit: Mapping[str, Any]) -> dict[str, Any]:
    runtime = precommit.get("runtime_manifest")
    _require(isinstance(runtime, Mapping), "runtime manifest is missing")
    _require(
        set(runtime)
        == {
            "csxcad_install_path",
            "openems_executable",
            "openems_install_path",
            "python_binding_manifest",
            "runtime_dll_manifest",
            "worker_interpreter",
        },
        "runtime manifest fields drifted",
    )
    for key in ("openems_install_path", "csxcad_install_path"):
        directory = Path(str(runtime.get(key, "")))
        _require(
            directory.is_absolute()
            and directory.is_dir()
            and not _is_reparse(directory),
            f"retained {key} is unavailable",
        )
    _runtime_file(runtime["openems_executable"], "openEMS executable")
    _runtime_file(runtime["worker_interpreter"], "worker interpreter")
    binding_count = 0
    seen_paths: set[Path] = set()
    for entry in runtime.get("python_binding_manifest", []):
        _require(isinstance(entry, Mapping), "Python binding identity is invalid")
        _require(
            set(entry) == {"package", "path", "sha256", "size_bytes"},
            "Python binding identity fields drifted",
        )
        file_identity = {key: entry[key] for key in ("path", "sha256", "size_bytes")}
        _runtime_file(file_identity, f"{entry.get('package')} Python binding")
        path = Path(str(entry["path"])).resolve()
        _require(path not in seen_paths, "duplicate runtime file identity")
        seen_paths.add(path)
        binding_count += 1
    install = Path(str(runtime["openems_install_path"]))
    dll_count = 0
    for entry in runtime.get("runtime_dll_manifest", []):
        _require(isinstance(entry, Mapping), "runtime DLL identity is invalid")
        _require(
            set(entry) == {"name", "sha256", "size_bytes"},
            "runtime DLL identity fields drifted",
        )
        name = str(entry.get("name", ""))
        _require(Path(name).name == name and name, "runtime DLL name is invalid")
        _runtime_file(
            {
                "path": str(install / name),
                "sha256": entry["sha256"],
                "size_bytes": entry["size_bytes"],
            },
            f"runtime DLL {name}",
        )
        dll_count += 1
    return {
        "status": "verified_in_this_invocation",
        "required": True,
        "runtime_manifest_sha256": RUNTIME_MANIFEST_SHA256,
        "python_binding_file_count": binding_count,
        "runtime_dll_file_count": dll_count,
    }


def _run_coordinator_resume(
    root: Path, precommit: Mapping[str, Any]
) -> Mapping[str, Any]:
    runtime = precommit["runtime_manifest"]
    policy = precommit["execution_policy"]
    config = coordinator.StudyConfig(
        output_dir=root,
        worker_interpreter=runtime["worker_interpreter"]["path"],
        openems_executable=runtime["openems_executable"]["path"],
        openems_install_path=runtime["openems_install_path"],
        csxcad_install_path=runtime["csxcad_install_path"],
        mode="full",
        max_workers=policy["max_workers"],
        threads_per_run=policy["threads_per_run"],
        timeout_seconds=policy["timeout_seconds"],
        resume=True,
        prepare_only=False,
        include_mesh_robustness=True,
    )
    original = coordinator.run_native_maxwell_worker

    def no_new_solver(*args: Any, **kwargs: Any) -> None:
        del args, kwargs
        raise NativeMaxwellStudyVerificationError(
            "coordinator attempted a new native solver execution during replay"
        )

    coordinator.run_native_maxwell_worker = no_new_solver
    try:
        return coordinator.run_study(config)
    finally:
        coordinator.run_native_maxwell_worker = original


def _native_semantic_replay_status(
    root: Path,
    precommit: Mapping[str, Any],
    *,
    execute: bool,
) -> dict[str, Any]:
    if not execute:
        return {
            "status": "not_executed_in_this_invocation",
            "requested": False,
            "executed_now": False,
            "verified_now": False,
            "new_solver_execution_permitted": False,
            "raw_native_report_count": 216,
        }
    try:
        result = _run_coordinator_resume(root, precommit)
    except NativeMaxwellStudyVerificationError:
        raise
    except Exception as error:
        raise NativeMaxwellStudyVerificationError(
            f"native raw semantic replay failed: {error}"
        ) from error
    _require(
        result.get("manifest_sha256") == STUDY_MANIFEST_SHA256
        and result.get("total_physical_solver_execution_count") == 216
        and result.get("scope") == LOCAL_SCOPE,
        "native raw semantic replay returned an invalid manifest",
    )
    return {
        "status": "verified_in_this_invocation",
        "requested": True,
        "executed_now": True,
        "verified_now": True,
        "new_solver_execution_permitted": False,
        "raw_native_report_count": 216,
    }


def verify_native_maxwell_reassembly_study(
    artifact_dir: str | Path = DEFAULT_ARTIFACT_DIR,
    *,
    require_local_runtime: bool = False,
    replay_native_semantics: bool = False,
) -> dict[str, Any]:
    """Verify retained local-only evidence and optionally replay all raw runs."""

    raise NativeMaxwellStudyVerificationError(
        'This pinned original study requires its retained original source generation; '
        'current YAML2 broker/coordinator cannot replay or approve original JSON1 records')
    root = Path(artifact_dir).resolve()
    start_identity = _verify_tree_identity(root)
    _verify_top_level_hashes(root)
    json_files = _load_strict_json_tree(root)
    for name in TOP_LEVEL_FILE_SHA256:
        _require(name in json_files, f"top-level JSON artifact is missing: {name}")
    files = {name: json_files[name] for name in TOP_LEVEL_FILE_SHA256}
    _verify_internal_commitments(files)
    _verify_source_manifest(files["native-study-precommit.json"])
    _verify_claim_scope(
        files["native-maxwell-benchmark-report.json"],
        files["native-maxwell-study-manifest.json"],
        files["native-maxwell-mesh-robustness.json"],
        files["native-study-precommit.json"],
    )
    declarations = files["participant-declarations.json"]
    _require(
        declarations.get("scope")
        == "analytic_participant_model_no_native_solver_inputs"
        and declarations.get("native_results_used_to_construct_declaration") is False
        and isinstance(declarations.get("declarations"), list)
        and len(declarations["declarations"]) == 18,
        "participant declaration scope/population drifted",
    )
    manifest = files["native-maxwell-study-manifest.json"]
    _verify_manifest_artifact_references(root, manifest)
    primary_runs, adapted_by_key = _verify_retained_runs(
        root,
        json_files,
        manifest,
        files["native-run-requests.json"],
        files["study-spec.json"],
    )
    fast_replay = _fast_output_semantic_replay(
        files["native-maxwell-benchmark-report.json"],
        files["native-maxwell-mesh-robustness.json"],
        files["study-spec.json"],
        declarations,
        primary_runs,
        adapted_by_key,
    )
    if require_local_runtime or replay_native_semantics:
        runtime = _verify_local_runtime(files["native-study-precommit.json"])
    else:
        runtime = {
            "status": "not_checked_in_this_invocation",
            "required": False,
            "runtime_manifest_sha256": RUNTIME_MANIFEST_SHA256,
        }
    raw_replay = _native_semantic_replay_status(
        root,
        files["native-study-precommit.json"],
        execute=replay_native_semantics,
    )
    end_identity = _verify_tree_identity(root)
    _require(
        start_identity == end_identity, "artifact tree changed during verification"
    )
    return {
        "schema": "metaclaw.native-maxwell-reassembly-study-gate/2.0",
        "verified": True,
        "artifact_tree_sha256": start_identity.sha256,
        "artifact_file_count": start_identity.file_count,
        "artifact_size_bytes": start_identity.size_bytes,
        "strict_json_file_count": len(json_files),
        "study_manifest_sha256": STUDY_MANIFEST_SHA256,
        "benchmark_report_sha256": BENCHMARK_REPORT_SHA256,
        "mesh_robustness_report_sha256": MESH_ROBUSTNESS_REPORT_SHA256,
        "source_manifest_sha256": SOURCE_MANIFEST_SHA256,
        "runtime_manifest_sha256": RUNTIME_MANIFEST_SHA256,
        "physical_case_count": 18,
        "primary_physical_solver_execution_count": 162,
        "mesh_robustness_physical_solver_execution_count": 54,
        "total_physical_solver_execution_count": 216,
        "local_native_separate_path_pilot": True,
        "independent_evaluator_attestation": False,
        "publication_authorized": False,
        "operator_matrices_exported": False,
        "native_uniform_B2_certificate": False,
        "performance_claim_authorized": False,
        "retained_output_semantic_replay": fast_replay,
        "native_raw_semantic_replay": raw_replay,
        "local_runtime": runtime,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=DEFAULT_ARTIFACT_DIR,
        help="retained reviewed native-Maxwell artifact directory",
    )
    parser.add_argument(
        "--require-local-runtime",
        action="store_true",
        help="also require every retained interpreter/binding/executable/DLL byte",
    )
    parser.add_argument(
        "--replay-native-semantics",
        action="store_true",
        help="resume and raw-replay all 216 reports; new solver launches are blocked",
    )
    args = parser.parse_args(argv)
    try:
        result = verify_native_maxwell_reassembly_study(
            args.artifact_dir,
            require_local_runtime=args.require_local_runtime,
            replay_native_semantics=args.replay_native_semantics,
        )
    except NativeMaxwellStudyVerificationError as error:
        print(
            yaml_io.dumps({
                    "schema": "metaclaw.native-maxwell-reassembly-study-gate/2.0",
                    "verified": False,
                    "error": str(error),
                }, sort_keys=True)
        )
        return 1
    print(yaml_io.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
