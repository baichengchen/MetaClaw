"""Prepare the strict, hash-bound Hydra-R3D v2 HFSS diagnostic case."""

from __future__ import annotations

import argparse
import copy
import hashlib
from metaclaw_core import yaml_io
from .artifact_io import ENCODING, plain_data
from metaclaw_hfss.runtime import native_protocol
import os
import shutil
from pathlib import Path
from typing import Any, Mapping, Sequence

from adapters.hfss_adapter import HfssPyaedtAdapter
from simir.validate import validate_simir

from .hydra_r3d import canonical_sha256
from .hydra_r3d_v2 import (
    generate_hydra_r3d_v2_design,
    hydra_r3d_v2_simir,
    validate_hydra_r3d_v2_construction,
)


CASE_SOURCE_SCHEMA = "metaclaw.hydra-r3d-hfss-case-source/1.1"
DIAGNOSTIC_ADMISSION_SCHEMA = "metaclaw.hydra-r3d-hfss-diagnostic-admission/1.1"
TRANSPORT_EXCEPTION_POLICY_ID = (
    "aedt-v242-base-2024.2.0.1-local-dotnet-com-loopback-explicit-exception-v2"
)
EXACT_AEDT_SHA256 = "f00687e00a7e6b7518bba2a23af542d509709839f1dbb1d80cbec95dd6731199"
EXPECTED_SOURCE_FILES = frozenset(
    {
        "bootstrap.py",
        "case-source-manifest.yaml",
        "payload/hfss/adapter-manifest.yaml",
        "payload/hfss/hydra-v2-design.yaml",
        "payload/hfss/runner.py",
        "payload/hfss/simir.schema.yaml",
        "payload/hfss/simir_input.yaml",
        "payload/hfss/scripts/hfss_run_gates.py",
        "payload/hfss/scripts/com_import_probe.py",
        "payload/license/lib/HfssV242LicenseGate.psm1",
        "payload/license/license_gate_v242.ps1",
    }
)


class HydraHfssCaseError(RuntimeError):
    """The strict Hydra v2 HFSS case could not be prepared."""


def _sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _canonical_bytes(value: Mapping[str, Any]) -> bytes:
    return native_protocol.document_bytes(plain_data(value))


def _write_new(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())


def _diagnostic_simir(source: Mapping[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(source)
    metadata = result.setdefault("metadata", {})
    source_admission = copy.deepcopy(metadata.get("execution_admission", {}))
    source_simir_sha256 = canonical_sha256(source)
    metadata["execution_admission"] = {
        "schema": DIAGNOSTIC_ADMISSION_SCHEMA,
        "encoding": ENCODING,
        "hfss_launch_admitted": True,
        "state": "diagnostic_native_solve_admitted_pending_electrical_semantics",
        "scope": "one_ideal_pec_hydra_v2_diagnostic_and_one_independent_fine_mesh_rerun",
        "strict_bound_runtime_required": True,
        "scientific_spec_promotion_admitted": False,
        "standard_production_compliant": False,
        "source_simir_sha256": source_simir_sha256,
        "source_execution_admission_sha256": canonical_sha256(source_admission),
        "source_execution_admission": source_admission,
        "transport_exception": {
            "explicit_opt_in_required": True,
            "policy_id": TRANSPORT_EXCEPTION_POLICY_ID,
            "aedt_path": "C:/Program Files/AnsysEM/v242/Win64/ansysedt.exe",
            "aedt_file_version": "2024.2.0.1",
            "aedt_sha256": EXACT_AEDT_SHA256,
            "legacy_transport": True,
            "standard_production_compliant": False,
            "transport": "dotnet_com_local_process",
            "legacy_grpc_args_forbidden": True,
            "legacy_com_environment_switch_forbidden": True,
            "bare_desktop_before_project_required": True,
            "native_odesktop_pid_parent_session_proof_required": True,
            "owned_tcp_listeners_allowed": True,
            "owned_listener_scope": "loopback_only",
            "owned_nonloopback_tcp_listeners_forbidden": True,
            "local_solve_loopback_environment": (
                "ANSYSEM_USE_LOOPBACK_FOR_LOCAL_SOLVE=1"
            ),
            "local_solve_loopback_environment_set_only_by_runner": True,
            "local_solve_loopback_environment_restore_required": True,
            "same_process_pid_bound_hfss_attachment_required": True,
        },
        "required_prelaunch_gates": [
            "exact_bound_runtime_manifest_v2",
            "exact_hydra_v2_design_hash_binding",
            "exact_python_3_11_7_pyaedt_1_0_1_pythonnet_3_1_0",
            "exact_aedt_2024_2_0_1_sha256_exception",
            "windows_result_path_budget",
            "fresh_dual_feature_v242_positive_license_gate",
        ],
        "required_native_gates": [
            "explicit_vacuum_definition_and_assignment_readback",
            "all_boolean_operations_and_single_survivor_readback",
            "pre_union_named_feature_selection_readback",
            "post_boolean_native_length_mesh_assignment_readback",
            "explicit_pec_exterior_minus_two_port_faces_readback",
            "two_single_mode_zpi_nonrenormalized_wave_ports",
            "exact_declared_setup_and_sweep_type_readback",
            "immutable_pre_solve_checkpoint",
            "normal_convergence_with_two_passing_delta_s_values",
            "stable_hash_bound_exports",
            "owned_dotnet_com_process_release_and_loopback_listener_scope_recheck",
        ],
        "scientific_promotion_blockers": [
            "independent nominal and fine-mesh electrical semantic verification has not passed",
            "coupon calibration and signed coupling extraction have not passed",
            "finite-conductivity seam and manufacturing-tolerance evidence has not passed",
            "measurement correlation has not passed",
        ],
    }
    return result


def _repo_paths() -> dict[str, Path]:
    repo_root = Path(__file__).resolve().parents[3]
    skill_root = repo_root / "skills" / "hfss-desktop-pyaedt"
    return {
        "repo": repo_root,
        "schema": repo_root / "src" / "agents" / "ir" / "simir.schema.yaml",
        "bootstrap": Path(__file__).resolve().with_name("hydra_r3d_hfss_bootstrap.py"),
        "com_import_probe": repo_root / "python/metaclaw_hfss/runtime/com_import_probe.py",
        "run_gates": skill_root / "scripts" / "hfss_run_gates.py",
        "license_script": skill_root / "scripts" / "license_gate_v242.ps1",
        "license_module": skill_root / "scripts" / "lib" / "HfssV242LicenseGate.psm1",
    }


def prepare_hydra_r3d_v2_hfss_case_source(output_dir: Path) -> dict[str, Any]:
    """Create a new immutable-source package; this performs no license or AEDT call."""

    output_dir = Path(output_dir).resolve(strict=False)
    if output_dir.exists():
        raise HydraHfssCaseError(f"case-source output must be new: {output_dir}")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(exist_ok=False)
    paths = _repo_paths()
    for label, path in paths.items():
        if label != "repo" and (not path.is_file() or path.is_symlink()):
            raise HydraHfssCaseError(f"required case-source input is missing or unsafe: {label}={path}")

    design = generate_hydra_r3d_v2_design()
    construction = validate_hydra_r3d_v2_construction(design)
    if construction.get("passed") is not True:
        raise HydraHfssCaseError(f"Hydra v2 construction gate failed: {construction.get('blockers')}")
    design_payload = design.to_dict()
    if design_payload.get("schema") != "metaclaw.hydra-r3d-design/2.1" or design_payload.get("encoding") != ENCODING:
        raise HydraHfssCaseError("Hydra design payload schema drift")
    if not isinstance(design_payload.get("circuit_payload"), Mapping):
        raise HydraHfssCaseError("Hydra design payload must retain its hash-authoritative circuit_payload")
    if canonical_sha256(design_payload["circuit_payload"]) != design_payload.get(
        "circuit_design_sha256"
    ):
        raise HydraHfssCaseError("Hydra design circuit hash does not recompute")
    if canonical_sha256(design_payload.get("geometry", {})) != design_payload.get("geometry_sha256"):
        raise HydraHfssCaseError("Hydra design geometry hash does not recompute")
    if len(design_payload.get("coupling_bindings", [])) != 12:
        raise HydraHfssCaseError("Hydra design must retain exactly 12 circuit/geometry bindings")

    # The first live attempt is intentionally the bounded, non-promoting
    # 101-point diagnostic profile.  Production/notch and independent fine
    # cases must be prepared as separate manifests after this smoke is sane.
    source_simir = hydra_r3d_v2_simir(design, profile="diagnostic")
    simir = _diagnostic_simir(source_simir)
    schema_errors = validate_simir(simir)
    if schema_errors:
        raise HydraHfssCaseError(f"diagnostic SimIR validation failed: {schema_errors}")
    adapter = HfssPyaedtAdapter()
    assessment = adapter.assess(simir)
    if not assessment.compatible:
        raise HydraHfssCaseError(
            "HFSS adapter rejected the diagnostic v2 SimIR: "
            + yaml_io.dumps(plain_data([loss.to_dict() for loss in assessment.losses]), sort_keys=True)
        )

    translation_dir = output_dir / ".translation"
    translated = adapter.translate(simir, translation_dir)
    if not translated.success:
        raise HydraHfssCaseError("HFSS adapter translation failed")
    adapter_manifest = yaml_io.loads(
        (translation_dir / "hfss_manifest.yaml").read_text(encoding="utf-8")
    )
    if adapter_manifest.get("schema_version") != "3.0" or adapter_manifest.get("encoding") != native_protocol.ENCODING:
        raise HydraHfssCaseError("current HFSS generation 3 manifest required")
    adapter_manifest["stage"] = "hydra_v2_diagnostic_case_prepared_no_launch"
    adapter_manifest["case_runtime_exception"] = {
        "policy_id": TRANSPORT_EXCEPTION_POLICY_ID,
        "explicit_opt_in_required": True,
        "legacy_transport": True,
        "standard_production_compliant": False,
        "aedt_file_version": "2024.2.0.1",
        "aedt_sha256": EXACT_AEDT_SHA256,
        "transport": "dotnet_com_local_process",
        "legacy_grpc_args_forbidden": True,
        "legacy_com_environment_switch_forbidden": True,
        "bare_desktop_before_project_required": True,
        "owned_tcp_listeners_allowed": True,
        "owned_listener_scope": "loopback_only",
        "owned_nonloopback_tcp_listeners_forbidden": True,
        "local_solve_loopback_environment": (
            "ANSYSEM_USE_LOOPBACK_FOR_LOCAL_SOLVE=1"
        ),
        "local_solve_loopback_environment_set_only_by_runner": True,
        "local_solve_loopback_environment_restore_required": True,
    }

    copies: dict[str, bytes] = {
        "bootstrap.py": paths["bootstrap"].read_bytes(),
        "payload/hfss/adapter-manifest.yaml": _canonical_bytes(adapter_manifest),
        "payload/hfss/hydra-v2-design.yaml": _canonical_bytes(design_payload),
        "payload/hfss/runner.py": (translation_dir / "run_hfss.py").read_bytes(),
        "payload/hfss/simir.schema.yaml": _canonical_bytes(yaml_io.loads(paths["schema"].read_bytes())),
        "payload/hfss/simir_input.yaml": _canonical_bytes(simir),
        "payload/hfss/scripts/hfss_run_gates.py": paths["run_gates"].read_bytes(),
        "payload/hfss/scripts/com_import_probe.py": paths["com_import_probe"].read_bytes(),
        "payload/license/lib/HfssV242LicenseGate.psm1": paths["license_module"].read_bytes(),
        "payload/license/license_gate_v242.ps1": paths["license_script"].read_bytes(),
    }
    shutil.rmtree(translation_dir)
    for relative_name, payload in copies.items():
        _write_new(output_dir / relative_name, payload)

    source_manifest_body = {
        "schema": CASE_SOURCE_SCHEMA,
        "encoding": ENCODING,
        "created_without_aedt_or_license": True,
        "design_id": design_payload["design_id"],
        "artifact_id": design_payload["artifact_id"],
        "circuit_design_sha256": design_payload["circuit_design_sha256"],
        "geometry_sha256": design_payload["geometry_sha256"],
        "construction_validation_sha256": construction["validation_sha256"],
        "transport_exception_policy_id": TRANSPORT_EXCEPTION_POLICY_ID,
        "standard_production_compliant": False,
        "files": {
            relative_name: _sha256_bytes(payload)
            for relative_name, payload in sorted(copies.items())
        },
    }
    source_manifest = {
        **source_manifest_body,
        "manifest_sha256": canonical_sha256(source_manifest_body),
    }
    _write_new(output_dir / "case-source-manifest.yaml", _canonical_bytes(source_manifest))
    actual_files = {
        item.relative_to(output_dir).as_posix()
        for item in output_dir.rglob("*")
        if item.is_file()
    }
    if actual_files != EXPECTED_SOURCE_FILES:
        raise HydraHfssCaseError(
            f"case-source inventory drift: {sorted(actual_files)} != {sorted(EXPECTED_SOURCE_FILES)}"
        )
    return {
        "schema": CASE_SOURCE_SCHEMA,
        "encoding": ENCODING,
        "created": True,
        "case_source_dir": str(output_dir),
        "manifest": source_manifest,
        "bootstrap": str(output_dir / "bootstrap.py"),
        "preflight_command_template": (
            f'"{{python_3_11_7}}" "{output_dir / "bootstrap.py"}" --preflight '
            '--run-root "{fresh_absolute_run_root}" --run-id "{safe_run_id}"'
        ),
        "com_canary_command_template": (
            f'"{{python_3_11_7}}" "{output_dir / "bootstrap.py"}" --com-canary '
            '--run-root "{fresh_absolute_run_root}" --run-id "{safe_run_id}" '
            '--authorization-note "{explicit_authorization}"'
        ),
        "solve_command_template": (
            f'"{{python_3_11_7}}" "{output_dir / "bootstrap.py"}" --solve '
            '--run-root "{fresh_absolute_run_root}" --run-id "{safe_run_id}" '
            '--authorization-note "{explicit_authorization}"'
        ),
    }


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    result = prepare_hydra_r3d_v2_hfss_case_source(args.output)
    print(yaml_io.dumps(plain_data(result), sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
