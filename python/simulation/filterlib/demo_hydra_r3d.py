"""Build the deterministic, no-launch Hydra-R3D evidence bundle.

The bundle is a construction artifact, not a simulated result.  It binds the
exact Hydra-6 circuit to 25 dimensioned air-volume primitives, validates the
construction graph, validates SimIR, and confirms that the production HFSS
adapter can translate the model.  It never invokes the adapter runner, a
license client, AEDT, or HFSS.

Writes are fail-closed.  A complete bundle is assembled in a private sibling
directory and renamed into its content-addressed destination.  An existing
destination is accepted only when every byte is identical and its manifest
passes strict no-extra-file verification.
"""

from __future__ import annotations

import argparse
import hashlib
import os
from pathlib import Path
import shutil
import tempfile
from metaclaw_core import yaml_io
from filterlib.artifact_io import ENCODING, plain_data

from typing import Any, Mapping, Sequence

if __package__ in (None, ""):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from adapters.hfss_adapter import HfssPyaedtAdapter
from filterlib.hydra_r3d import (
    NODE_LABELS,
    HydraR3DDesign,
    canonical_sha256,
    generate_hydra_r3d_design,
    hydra_r3d_cutaway_svg,
    hydra_r3d_fabrication_payload,
    hydra_r3d_isometric_svg,
    hydra_r3d_layout_payload,
    hydra_r3d_optimization_contract,
    hydra_r3d_simir,
    hydra_r3d_stage,
    validate_hydra_r3d_construction,
)
from filterlib.hydra_r3d_cad import (
    cadquery_capability,
    export_hydra_r3d_step,
    validate_hydra_r3d_cad_directory,
)
from simir.validate import validate_simir


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT_ROOT = REPO_ROOT / "output" / "hydra_r3d"
BUNDLE_SCHEMA = "metaclaw.hydra-r3d-bundle-manifest/1.1"
CREATED_AT = "2026-08-16T00:00:00Z"

YAML_ARTIFACTS = (
    "circuit_matrix.yaml",
    "circuit_spec.yaml",
    "construction_validation.yaml",
    "design.yaml",
    "fabrication.yaml",
    "geometry.yaml",
    "layout.yaml",
    "optimization_contract.yaml",
    "physical_spec.yaml",
    "provenance.yaml",
    "simir.yaml",
    "stage.yaml",
)
LOGICAL_ARTIFACTS = YAML_ARTIFACTS + ("cutaway.svg", "isometric.svg")
CAD_ARTIFACTS = (
    "cad/cad_manifest.yaml",
    "cad/cad_validation.yaml",
    "cad/hydra_r3d_air_void.step",
    "cad/hydra_r3d_housing_assembly.step",
    "cad/hydra_r3d_housing_lower.step",
    "cad/hydra_r3d_housing_septum.step",
    "cad/hydra_r3d_housing_upper.step",
)
EXPECTED_FILES = tuple(sorted(LOGICAL_ARTIFACTS + CAD_ARTIFACTS + ("manifest.yaml",)))

MEDIA_TYPES = {
    **{name: "application/yaml" for name in YAML_ARTIFACTS},
    "cutaway.svg": "image/svg+xml",
    "isometric.svg": "image/svg+xml",
    "cad/cad_manifest.yaml": "application/yaml",
    "cad/cad_validation.yaml": "application/yaml",
    "cad/hydra_r3d_air_void.step": "model/step",
    "cad/hydra_r3d_housing_assembly.step": "model/step",
    "cad/hydra_r3d_housing_lower.step": "model/step",
    "cad/hydra_r3d_housing_septum.step": "model/step",
    "cad/hydra_r3d_housing_upper.step": "model/step",
}


class BundleVerificationError(ValueError):
    """Raised when a retained bundle no longer satisfies its hash contract."""


def _yaml_bytes(value: Any) -> bytes:
    return yaml_io.dumps(plain_data(value), sort_keys=True).encode("utf-8")


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _strict_yaml_bytes(value: bytes, label: str) -> Any:
    try:
        return yaml_io.loads(value)
    except Exception as exc:
        raise BundleVerificationError(f"{label} is not valid bounded YAML: {exc}") from exc


def _adapter_summary(simir: Mapping[str, Any]) -> dict[str, Any]:
    assessment = HfssPyaedtAdapter().assess(simir)
    severity_counts: dict[str, int] = {}
    loss_codes: list[str] = []
    for loss in assessment.losses:
        severity = getattr(loss.severity, "value", str(loss.severity))
        severity_counts[severity] = severity_counts.get(severity, 0) + 1
        loss_codes.append(loss.code)
    if not assessment.compatible or severity_counts.get("error", 0):
        raise RuntimeError(
            "Hydra-R3D SimIR is not translation-compatible with the production "
            f"HFSS adapter: {loss_codes}"
        )
    return {
        "adapter_id": assessment.adapter_id,
        "compatible": True,
        "translation_performed": False,
        "runner_preflight_performed": False,
        "solver_execution_performed": False,
        "severity_counts": dict(sorted(severity_counts.items())),
        "loss_codes": loss_codes,
        "claim": "adapter assessment only; no native project or solver result",
    }


def _cad_evidence(
    capability: Mapping[str, Any],
    *,
    manifest: Mapping[str, Any] | None = None,
    validation: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    available = capability.get("available") is True
    if not available:
        return {
            "capability_available": False,
            "cadquery_version": None,
            "sharp_wall_step_generated": False,
            "step_artifact_count": 0,
            "step_readback_validated": False,
            "step_bytes_deterministic_within_same_cadquery_occ_version": False,
            "step_bytes_cross_version_deterministic": False,
            "fillets_generated": False,
            "cam_validated": False,
            "manufacturing_performance_validated": False,
            "electromagnetic_performance_validated": False,
            "absence_reason": str(capability.get("reason") or "CadQuery unavailable"),
        }
    if manifest is None or validation is None:
        raise RuntimeError("available CadQuery requires generated manifest and validation evidence")
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, list) or len(artifacts) != 5:
        raise RuntimeError("Hydra-R3D CAD manifest must bind exactly five STEP artifacts")
    if validation.get("passed") is not True:
        raise RuntimeError(f"Hydra-R3D STEP readback failed: {validation.get('blockers', [])}")
    determinism = manifest.get("step_bytes_determinism")
    if not isinstance(determinism, Mapping):
        raise RuntimeError("Hydra-R3D CAD manifest is missing STEP determinism evidence")
    if determinism.get("claimed_within_same_cadquery_occ_version") is not True:
        raise RuntimeError("Hydra-R3D CAD exporter did not establish same-version STEP determinism")
    if determinism.get("cross_version_claim") is not False:
        raise RuntimeError("Hydra-R3D CAD exporter must not claim cross-version STEP determinism")
    return {
        "capability_available": True,
        "cadquery_version": str(manifest.get("cadquery_version") or capability.get("version")),
        "sharp_wall_step_generated": True,
        "step_artifact_count": 5,
        "step_readback_validated": True,
        "step_bytes_deterministic_within_same_cadquery_occ_version": True,
        "step_bytes_cross_version_deterministic": False,
        "fillets_generated": False,
        "cam_validated": False,
        "manufacturing_performance_validated": False,
        "electromagnetic_performance_validated": False,
        "absence_reason": None,
    }


def _render_logical_artifacts(
    design: HydraR3DDesign,
    cad_evidence: Mapping[str, Any],
) -> dict[str, bytes]:
    if not isinstance(design, HydraR3DDesign):
        raise ValueError("current writer requires a fresh Hydra design")
    design.validate_integrity()
    construction = validate_hydra_r3d_construction(design)
    if construction.get("passed") is not True:
        raise RuntimeError(
            f"Hydra-R3D construction validation failed: {construction.get('blockers', [])}"
        )
    stage = hydra_r3d_stage(design, construction)
    if stage.get("stage") != "construction_validated":
        raise RuntimeError("Hydra-R3D stage did not promote to construction_validated")
    if stage.get("fullwave", {}).get("state") != "not_requested":
        raise RuntimeError("Hydra-R3D bundle must remain fullwave=not_requested")
    stage["cad"] = dict(cad_evidence)

    simir = hydra_r3d_simir(design)
    simir_errors = validate_simir(simir)
    if simir_errors:
        raise RuntimeError(f"Hydra-R3D SimIR validation failed: {simir_errors}")
    adapter = _adapter_summary(simir)
    optimization = hydra_r3d_optimization_contract(design)
    optimization["current_evidence"]["step_readback_validated"] = bool(
        cad_evidence.get("step_readback_validated")
    )
    optimization["current_evidence"]["cam_validated"] = False
    optimization["current_evidence"]["manufacturing_performance_validated"] = False
    optimization["current_evidence"]["electromagnetic_performance_validated"] = False

    matrix = [list(row) for row in design.circuit_matrix]
    matrix_sha256 = canonical_sha256(matrix)
    circuit_spec = {
        "schema": "metaclaw.hydra-r3d-circuit-spec/1.1",
        "encoding": ENCODING,
        "design_id": "hydra-r3d-xband-v1",
        "artifact_id": design.artifact_id,
        "node_order": list(NODE_LABELS),
        "spec": dict(design.circuit_spec),
        "circuit_design_sha256": design.circuit_design_sha256,
        "claim": "circuit exact; physical and full-wave performance not implied",
    }
    circuit_matrix = {
        "schema": "metaclaw.filter-coupling-matrix/1.1",
        "encoding": ENCODING,
        "design_id": "hydra-r3d-xband-v1",
        "artifact_id": design.artifact_id,
        "node_order": list(NODE_LABELS),
        "matrix": matrix,
        "matrix_sha256": matrix_sha256,
        "circuit_design_sha256": design.circuit_design_sha256,
        "dense_complex_residual": design.circuit_spec["dense_complex_residual"],
        "exact": bool(design.circuit_spec["circuit_exact"]),
    }
    provenance = {
        "schema": "metaclaw.hydra-r3d-provenance/1.1",
        "encoding": ENCODING,
        "artifact_id": design.artifact_id,
        "created_at": CREATED_AT,
        "generator": dict(design.provenance),
        "bindings": {
            "circuit_design_sha256": design.circuit_design_sha256,
            "circuit_matrix_sha256": matrix_sha256,
            "geometry_sha256": design.geometry_sha256,
            "design_integrity_sha256": design.integrity_sha256,
            "construction_validation_sha256": canonical_sha256(construction),
            "simir_sha256": canonical_sha256(simir),
        },
        "simir_validation": {
            "schema_and_semantics_passed": True,
            "errors": [],
        },
        "hfss_adapter": adapter,
        "cad": dict(cad_evidence),
        "solver_activity": {
            "license_query": False,
            "license_checkout": False,
            "aedt_process_launched": False,
            "hfss_solve_run": False,
        },
    }

    fabrication = hydra_r3d_fabrication_payload(design)
    fabrication["cad"] = dict(cad_evidence)
    fabrication["watertight_brep_generated"] = bool(
        cad_evidence.get("step_readback_validated")
    )
    fabrication["sharp_wall_step_readback_validated"] = bool(
        cad_evidence.get("step_readback_validated")
    )
    fabrication["cam_validated"] = False
    fabrication["manufacturing_validated"] = False
    payloads = {
        "circuit_matrix.yaml": circuit_matrix,
        "circuit_spec.yaml": circuit_spec,
        "construction_validation.yaml": construction,
        "design.yaml": design.to_dict(),
        "fabrication.yaml": fabrication,
        "geometry.yaml": design.geometry_payload,
        "layout.yaml": hydra_r3d_layout_payload(design),
        "optimization_contract.yaml": optimization,
        "physical_spec.yaml": dict(design.physical_spec),
        "provenance.yaml": provenance,
        "simir.yaml": simir,
        "stage.yaml": stage,
    }
    artifacts = {name: _yaml_bytes(payloads[name]) for name in YAML_ARTIFACTS}
    artifacts["cutaway.svg"] = hydra_r3d_cutaway_svg(design).encode("utf-8")
    artifacts["isometric.svg"] = hydra_r3d_isometric_svg(design).encode("utf-8")
    return artifacts


def _build_manifest(
    design: HydraR3DDesign,
    bundle_root: Path,
    cad_evidence: Mapping[str, Any],
) -> dict[str, Any]:
    matrix_sha256 = canonical_sha256([list(row) for row in design.circuit_matrix])
    non_manifest_names = list(LOGICAL_ARTIFACTS)
    if cad_evidence.get("step_readback_validated") is True:
        non_manifest_names.extend(CAD_ARTIFACTS)
    file_entries = [
        {
            "path": name,
            "media_type": MEDIA_TYPES[name],
            "size_bytes": (bundle_root / Path(name)).stat().st_size,
            "sha256": _sha256_bytes((bundle_root / Path(name)).read_bytes()),
        }
        for name in sorted(non_manifest_names)
    ]
    bundle_content_sha256 = canonical_sha256(
        {"artifact_id": design.artifact_id, "files": file_entries}
    )
    logical_entries = [item for item in file_entries if not item["path"].startswith("cad/")]
    logical_content_sha256 = canonical_sha256(
        {"artifact_id": design.artifact_id, "files": logical_entries}
    )
    artifact_hashes = {item["path"]: item["sha256"] for item in file_entries}
    construction = validate_hydra_r3d_construction(design)
    simir = hydra_r3d_simir(design)
    manifest = {
        "schema": BUNDLE_SCHEMA,
        "encoding": ENCODING,
        "artifact_id": design.artifact_id,
        "design_id": "hydra-r3d-xband-v1",
        "created_at": CREATED_AT,
        "stage": "construction_validated",
        "fullwave": "not_requested",
        "bundle_content_sha256": bundle_content_sha256,
        "logical_content_sha256": logical_content_sha256,
        "expected_files": sorted(non_manifest_names + ["manifest.yaml"]),
        "artifacts": file_entries,
        "cad": dict(cad_evidence),
        "bindings": {
            "circuit_design_sha256": design.circuit_design_sha256,
            "circuit_matrix_semantic_sha256": matrix_sha256,
            "geometry_semantic_sha256": design.geometry_sha256,
            "design_integrity_sha256": design.integrity_sha256,
            "construction_semantic_sha256": canonical_sha256(construction),
            "simir_semantic_sha256": canonical_sha256(simir),
            "optimization_contract_file_sha256": artifact_hashes["optimization_contract.yaml"],
            "stage_file_sha256": artifact_hashes["stage.yaml"],
            "provenance_file_sha256": artifact_hashes["provenance.yaml"],
        },
        "verification_policy": {
            "all_non_manifest_files_sha256_and_size_bound": True,
            "extra_files_forbidden": True,
            "symlinks_forbidden": True,
            "existing_bundle_must_be_byte_identical": True,
        },
        "claims": {
            "circuit_exact": True,
            "dimensioned_geometry_generated": True,
            "construction_validated": True,
            "simir_schema_and_semantics_validated": True,
            "hfss_adapter_assessment_compatible": True,
            "hfss_runner_preflight": "not_part_of_bundle_generation",
            "hfss_run": "not_run",
            "sharp_wall_step_generated": bool(cad_evidence.get("sharp_wall_step_generated")),
            "step_readback_validated": bool(cad_evidence.get("step_readback_validated")),
            "cam_validated": False,
            "electromagnetic_performance_validated": False,
            "manufacturing_process_validated": False,
        },
    }
    return manifest


def _write_exclusive(path: Path, content: bytes) -> None:
    with path.open("xb") as handle:
        handle.write(content)
        handle.flush()
        os.fsync(handle.fileno())


def _safe_stage_cleanup(stage: Path, output_root: Path) -> None:
    """Remove only a private direct child created by this module."""

    if not stage.exists():
        return
    resolved_stage = stage.resolve()
    resolved_root = output_root.resolve()
    if resolved_stage.parent != resolved_root or not stage.name.startswith(".hydra-r3d-stage-"):
        raise RuntimeError(f"refusing to clean unexpected staging directory: {stage}")
    shutil.rmtree(stage)


def verify_bundle(
    bundle_dir: Path | str,
    *,
    design_model: HydraR3DDesign | None = None,
) -> dict[str, Any]:
    """Verify recursive roster, hashes, semantic bindings, and STEP reopen."""

    bundle_dir = Path(bundle_dir)
    if bundle_dir.is_symlink() or not bundle_dir.is_dir():
        raise BundleVerificationError(f"bundle directory is missing or unsafe: {bundle_dir}")
    manifest_path = bundle_dir / "manifest.yaml"
    if not manifest_path.exists() and not manifest_path.is_symlink():
        from .hydra_r3d_legacy import verify_original_bundle
        return verify_original_bundle(bundle_dir)
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise BundleVerificationError("bundle manifest is missing or unsafe")
    manifest = _strict_yaml_bytes(manifest_path.read_bytes(), "manifest.yaml")
    if not isinstance(manifest, Mapping) or manifest.get("schema") != BUNDLE_SCHEMA or manifest.get("encoding") != ENCODING:
        raise BundleVerificationError("manifest schema mismatch")
    if manifest.get("artifact_id") != bundle_dir.name:
        raise BundleVerificationError("manifest artifact_id does not match directory name")

    cad_evidence = manifest.get("cad")
    if not isinstance(cad_evidence, Mapping):
        raise BundleVerificationError("manifest CAD evidence is missing")
    cad_included = cad_evidence.get("step_readback_validated") is True
    expected_files = sorted(
        list(LOGICAL_ARTIFACTS)
        + (list(CAD_ARTIFACTS) if cad_included else [])
        + ["manifest.yaml"]
    )
    if manifest.get("expected_files") != expected_files:
        raise BundleVerificationError("manifest expected_files roster mismatch")

    observed_files: set[str] = set()
    observed_directories: set[str] = set()
    unsafe: list[str] = []
    for path in bundle_dir.rglob("*"):
        relative = path.relative_to(bundle_dir).as_posix()
        if path.is_symlink():
            unsafe.append(relative)
        elif path.is_file():
            observed_files.add(relative)
        elif path.is_dir():
            observed_directories.add(relative)
        else:
            unsafe.append(relative)
    if unsafe:
        raise BundleVerificationError(f"bundle contains unsafe entries: {sorted(unsafe)}")
    expected_directories = {"cad"} if cad_included else set()
    if observed_directories != expected_directories:
        raise BundleVerificationError(
            f"bundle directory roster mismatch; expected={sorted(expected_directories)}, "
            f"observed={sorted(observed_directories)}"
        )
    if observed_files != set(expected_files):
        raise BundleVerificationError(
            f"bundle file roster mismatch; missing={sorted(set(expected_files) - observed_files)}, "
            f"extra={sorted(observed_files - set(expected_files))}"
        )
    if manifest.get("stage") != "construction_validated" or manifest.get("fullwave") != "not_requested":
        raise BundleVerificationError("manifest stage must be construction_validated/fullwave not_requested")

    entries = manifest.get("artifacts")
    if not isinstance(entries, list):
        raise BundleVerificationError("manifest artifacts must be a list")
    expected_entry_names = [name for name in expected_files if name != "manifest.yaml"]
    entry_names = [item.get("path") for item in entries if isinstance(item, Mapping)]
    if entry_names != expected_entry_names or len(entry_names) != len(entries):
        raise BundleVerificationError("manifest artifact entries are incomplete, duplicated, or unordered")
    for item in entries:
        name = item["path"]
        if name not in MEDIA_TYPES or item.get("media_type") != MEDIA_TYPES[name]:
            raise BundleVerificationError(f"manifest media type mismatch for {name}")
        content = (bundle_dir / Path(name)).read_bytes()
        if item.get("size_bytes") != len(content):
            raise BundleVerificationError(f"manifest size mismatch for {name}")
        if item.get("sha256") != _sha256_bytes(content):
            raise BundleVerificationError(f"manifest SHA-256 mismatch for {name}")

    expected_content_hash = canonical_sha256(
        {"artifact_id": manifest["artifact_id"], "files": entries}
    )
    if manifest.get("bundle_content_sha256") != expected_content_hash:
        raise BundleVerificationError("bundle content hash mismatch")
    logical_entries = [item for item in entries if not item["path"].startswith("cad/")]
    expected_logical_hash = canonical_sha256(
        {"artifact_id": manifest["artifact_id"], "files": logical_entries}
    )
    if manifest.get("logical_content_sha256") != expected_logical_hash:
        raise BundleVerificationError("logical content hash mismatch")

    parsed = {
        name: _strict_yaml_bytes((bundle_dir / name).read_bytes(), name)
        for name in YAML_ARTIFACTS
    }
    design = parsed["design.yaml"]
    geometry = parsed["geometry.yaml"]
    construction = parsed["construction_validation.yaml"]
    stage = parsed["stage.yaml"]
    simir = parsed["simir.yaml"]
    matrix = parsed["circuit_matrix.yaml"]
    provenance = parsed["provenance.yaml"]
    fabrication = parsed["fabrication.yaml"]
    optimization = parsed["optimization_contract.yaml"]
    bindings = manifest.get("bindings", {})
    if design.get("artifact_id") != manifest["artifact_id"]:
        raise BundleVerificationError("design artifact_id binding mismatch")
    if canonical_sha256(geometry) != bindings.get("geometry_semantic_sha256"):
        raise BundleVerificationError("geometry semantic hash mismatch")
    if matrix.get("matrix_sha256") != canonical_sha256(matrix.get("matrix")):
        raise BundleVerificationError("circuit matrix semantic hash mismatch")
    if matrix.get("matrix_sha256") != bindings.get("circuit_matrix_semantic_sha256"):
        raise BundleVerificationError("manifest circuit matrix binding mismatch")
    if construction.get("passed") is not True:
        raise BundleVerificationError("construction validation is not passing")
    if canonical_sha256(construction) != bindings.get("construction_semantic_sha256"):
        raise BundleVerificationError("construction semantic hash mismatch")
    if stage.get("stage") != "construction_validated":
        raise BundleVerificationError("stage artifact is not construction_validated")
    if stage.get("fullwave", {}).get("state") != "not_requested":
        raise BundleVerificationError("stage artifact fullwave state is not_requested")
    if stage.get("cad") != dict(cad_evidence):
        raise BundleVerificationError("stage CAD evidence does not match manifest")
    if provenance.get("cad") != dict(cad_evidence) or fabrication.get("cad") != dict(cad_evidence):
        raise BundleVerificationError("CAD evidence is inconsistent across retained artifacts")
    current_evidence = optimization.get("current_evidence", {})
    if current_evidence.get("step_readback_validated") is not cad_included:
        raise BundleVerificationError("optimization STEP evidence does not match manifest")
    for key in (
        "cam_validated",
        "manufacturing_performance_validated",
        "electromagnetic_performance_validated",
    ):
        if current_evidence.get(key) is not False:
            raise BundleVerificationError(f"optimization contract improperly promotes {key}")
    if fabrication.get("manufacturing_validated") is not False:
        raise BundleVerificationError("fabrication evidence improperly promotes manufacturing")
    if canonical_sha256(simir) != bindings.get("simir_semantic_sha256"):
        raise BundleVerificationError("SimIR semantic hash mismatch")
    simir_errors = validate_simir(simir)
    if simir_errors:
        raise BundleVerificationError(f"retained SimIR no longer validates: {simir_errors}")
    if simir.get("metadata", {}).get("execution_admission", {}).get("hfss_launch_admitted") is not False:
        raise BundleVerificationError("SimIR must explicitly refuse HFSS launch admission")
    if provenance.get("solver_activity") != {
        "aedt_process_launched": False,
        "hfss_solve_run": False,
        "license_checkout": False,
        "license_query": False,
    }:
        raise BundleVerificationError("provenance solver-activity boundary mismatch")
    if _adapter_summary(simir).get("compatible") is not True:
        raise BundleVerificationError("retained SimIR is no longer HFSS adapter compatible")

    design_model = design_model or generate_hydra_r3d_design()
    if design_model.artifact_id != manifest["artifact_id"]:
        raise BundleVerificationError("runtime design does not match retained artifact")
    if design_model.geometry_sha256 != bindings.get("geometry_semantic_sha256"):
        raise BundleVerificationError("runtime geometry does not match retained geometry binding")
    if cad_included:
        capability = cadquery_capability()
        if capability.get("available") is not True:
            raise BundleVerificationError(
                "retained STEP files are hash-valid, but CadQuery is unavailable for required reopen validation"
            )
        cad_manifest = _strict_yaml_bytes(
            (bundle_dir / "cad" / "cad_manifest.yaml").read_bytes(), "cad/cad_manifest.yaml"
        )
        cad_validation = _strict_yaml_bytes(
            (bundle_dir / "cad" / "cad_validation.yaml").read_bytes(), "cad/cad_validation.yaml"
        )
        if cad_validation.get("passed") is not True:
            raise BundleVerificationError("retained CAD validation is not passing")
        determinism = cad_manifest.get("step_bytes_determinism")
        if not isinstance(determinism, Mapping):
            raise BundleVerificationError("CAD manifest is missing STEP determinism evidence")
        if determinism.get("claimed_within_same_cadquery_occ_version") is not True:
            raise BundleVerificationError("same-version STEP determinism is not established")
        if determinism.get("cross_version_claim") is not False:
            raise BundleVerificationError("CAD manifest improperly claims cross-version STEP determinism")
        try:
            reopened = validate_hydra_r3d_cad_directory(design_model, bundle_dir / "cad")
        except Exception as exc:
            raise BundleVerificationError(f"STEP reopen validation failed: {exc}") from exc
        if reopened.get("passed") is not True:
            raise BundleVerificationError(
                f"STEP reopen validation failed: {reopened.get('blockers', [])}"
            )
    elif cad_evidence.get("capability_available") is True:
        raise BundleVerificationError("CadQuery was available but STEP evidence was omitted")
    claims = manifest.get("claims", {})
    if claims.get("step_readback_validated") is not cad_included:
        raise BundleVerificationError("manifest STEP claim mismatch")
    if claims.get("cam_validated") is not False:
        raise BundleVerificationError("manifest improperly promotes CAM validation")
    if claims.get("manufacturing_process_validated") is not False:
        raise BundleVerificationError("manifest improperly promotes manufacturing validation")
    if claims.get("electromagnetic_performance_validated") is not False:
        raise BundleVerificationError("manifest improperly promotes EM validation")
    return dict(manifest)


def run_demo(output_root: Path | str = DEFAULT_OUTPUT_ROOT) -> dict[str, Any]:
    """Create or byte-verify the content-addressed Hydra-R3D bundle."""

    design = generate_hydra_r3d_design()
    output_root = Path(output_root)
    output_root.mkdir(parents=True, exist_ok=True)
    if output_root.is_symlink() or not output_root.is_dir():
        raise RuntimeError(f"output root is unsafe: {output_root}")
    destination = output_root / design.artifact_id

    if destination.exists():
        manifest = verify_bundle(destination, design_model=design)
        artifacts = _render_logical_artifacts(design, manifest["cad"])
        for name, content in artifacts.items():
            if (destination / name).read_bytes() != content:
                raise BundleVerificationError(
                    f"existing logical bundle differs from deterministic render: {name}"
                )
        expected_manifest = _build_manifest(design, destination, manifest["cad"])
        if manifest != expected_manifest:
            raise BundleVerificationError("existing manifest differs from deterministic render")
        return {"bundle_dir": str(destination.resolve()), "manifest": manifest, "created": False}

    stage = Path(tempfile.mkdtemp(prefix=".hydra-r3d-stage-", dir=output_root))
    moved = False
    try:
        capability = cadquery_capability()
        if capability.get("available") is True:
            cad_export = export_hydra_r3d_step(design, stage / "cad")
            cad_evidence = _cad_evidence(
                capability,
                manifest=cad_export.manifest,
                validation=cad_export.validation,
            )
        else:
            cad_evidence = _cad_evidence(capability)
        artifacts = _render_logical_artifacts(design, cad_evidence)
        for name in LOGICAL_ARTIFACTS:
            _write_exclusive(stage / name, artifacts[name])
        expected_manifest = _build_manifest(design, stage, cad_evidence)
        _write_exclusive(stage / "manifest.yaml", _yaml_bytes(expected_manifest))
        try:
            os.rename(stage, destination)
            moved = True
        except OSError:
            if not destination.exists():
                raise
            # A concurrent deterministic writer won.  Accept only the exact,
            # independently verified bundle and leave its bytes untouched.
            manifest = verify_bundle(destination, design_model=design)
            expected_logical = _render_logical_artifacts(design, manifest["cad"])
            for name, content in expected_logical.items():
                if (destination / name).read_bytes() != content:
                    raise BundleVerificationError(
                        f"concurrent logical bundle differs from deterministic render: {name}"
                    )
            return {"bundle_dir": str(destination.resolve()), "manifest": manifest, "created": False}
    finally:
        if not moved:
            _safe_stage_cleanup(stage, output_root)

    manifest = verify_bundle(destination, design_model=design)
    if manifest != expected_manifest:
        raise BundleVerificationError("new bundle differs from deterministic render")
    return {"bundle_dir": str(destination.resolve()), "manifest": manifest, "created": True}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="demo_hydra_r3d",
        description="Generate a deterministic construction-validated Hydra-R3D bundle without launching HFSS.",
    )
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument(
        "--verify",
        type=Path,
        help="Verify an existing bundle and do not generate anything.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        if args.verify is not None:
            manifest = verify_bundle(args.verify)
            bundle_dir = args.verify.resolve()
            created = False
        else:
            result = run_demo(args.out_root)
            manifest = result["manifest"]
            bundle_dir = Path(result["bundle_dir"])
            created = bool(result["created"])
    except Exception as exc:
        print(f"[hydra-r3d] ERROR: {exc}", file=__import__("sys").stderr)
        return 2
    print(f"[hydra-r3d] stage: {manifest['stage']}")
    print(f"[hydra-r3d] fullwave: {manifest['fullwave']}")
    print(f"[hydra-r3d] bundle: {bundle_dir}")
    print(f"[hydra-r3d] created: {str(created).lower()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())


__all__ = [
    "BUNDLE_SCHEMA",
    "BundleVerificationError",
    "DEFAULT_OUTPUT_ROOT",
    "EXPECTED_FILES",
    "main",
    "run_demo",
    "verify_bundle",
]
