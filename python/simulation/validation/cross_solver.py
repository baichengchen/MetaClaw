from __future__ import annotations

import argparse
import gc
import importlib.util
from metaclaw_core import yaml_io
import shutil
import sys
import traceback
import xml.etree.ElementTree as ET
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence


SIMULATION_ROOT = Path(__file__).resolve().parents[1]
if str(SIMULATION_ROOT) not in sys.path:
    sys.path.insert(0, str(SIMULATION_ROOT))

from adapters import AdapterArtifact, SimulationAdapter
from adapters.hfss_adapter import HfssPyaedtAdapter
from adapters.sionna_adapter import SionnaRtAdapter
from simir.validate import validate_simir
from simulation.validation.report_storage import canonical_report_path, write_report


REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_FIXTURES_DIR = REPO_ROOT / "src" / "agents" / "ir" / "fixtures"
DEFAULT_OUTPUT_DIR = REPO_ROOT / "tmp" / "cross_solver_validation"
DEFAULT_REPORT_PATH = REPO_ROOT / ".metaclaw" / "validation" / "cross_solver_latest.yaml"

PREFERRED_TARGET_TO_ADAPTER = {
    "hfss": "hfss_pyaedt",
    "ansys_aedt": "hfss_pyaedt",
    "sionna_rt": "sionna_rt",
}


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _available_adapters() -> List[SimulationAdapter]:
    return [HfssPyaedtAdapter(), SionnaRtAdapter()]


def _read_data(path: Path) -> Mapping[str, Any]:
    payload = yaml_io.read_yaml(path)
    if not isinstance(payload, Mapping):
        raise ValueError(f"Expected data mapping in {path}")
    return payload


def _preferred_adapter_ids(simir: Mapping[str, Any]) -> List[str]:
    policy = simir.get("adapter_policy", {})
    targets = policy.get("preferred_targets", []) if isinstance(policy, Mapping) else []
    ids: List[str] = []
    for target in targets:
        adapter_id = PREFERRED_TARGET_TO_ADAPTER.get(str(target))
        if adapter_id and adapter_id not in ids:
            ids.append(adapter_id)
    return ids


def _fixture_id(simir: Mapping[str, Any], path: Path) -> str:
    metadata = simir.get("metadata")
    if isinstance(metadata, Mapping) and metadata.get("id"):
        return str(metadata["id"])
    return path.stem


def _losses_to_dict(losses: Iterable[Any]) -> List[Dict[str, Any]]:
    payload: List[Dict[str, Any]] = []
    for loss in losses:
        to_dict = getattr(loss, "to_dict", None)
        payload.append(to_dict() if callable(to_dict) else {"message": str(loss)})
    return payload


def run_cross_solver_validation(
    *,
    fixtures_dir: Path = DEFAULT_FIXTURES_DIR,
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    report_path: Optional[Path] = DEFAULT_REPORT_PATH,
    load_sionna_scene: bool = True,
    clean_output: bool = True,
) -> Dict[str, Any]:
    """Validate SimIR golden fixtures against the production solver adapters.

    This harness does not execute HFSS or Sionna solves. It validates the real
    translation artifacts that would be handed to those solvers and records
    unsupported features as explicit gaps.
    """

    fixtures_dir = Path(fixtures_dir)
    output_dir = Path(output_dir)
    if clean_output and output_dir.exists():
        resolved = output_dir.resolve()
        tmp_root = (REPO_ROOT / "tmp").resolve()
        if not str(resolved).startswith(str(tmp_root)):
            raise ValueError(f"Refusing to clean output outside tmp/: {output_dir}")
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    adapters = _available_adapters()
    report: Dict[str, Any] = {
        "success": True,
        "status": "completed",
        "created_at": _now_iso(),
        "fixtures_dir": str(fixtures_dir),
        "output_dir": str(output_dir),
        "adapter_count": len(adapters),
        "adapters": [adapter.capability.to_dict() for adapter in adapters],
        "environment": _environment_summary(),
        "fixtures": [],
        "unsupported_preferred": [],
        "artifact_failures": [],
    }

    # Original fixtures remain read-only; invalid current files must not fall back.
    selected = {path.stem: path for path in fixtures_dir.glob("*.simir.json")}
    selected.update({path.stem: path for path in fixtures_dir.glob("*.simir.yml")})
    selected.update({path.stem: path for path in fixtures_dir.glob("*.simir.yaml")})
    fixture_paths = sorted(selected.values())
    for fixture_path in fixture_paths:
        fixture_result = _validate_fixture(fixture_path, adapters, output_dir, load_sionna_scene=load_sionna_scene)
        report["fixtures"].append(fixture_result)
        for item in fixture_result.get("unsupported_preferred", []):
            report["unsupported_preferred"].append(item)
        for item in fixture_result.get("artifact_failures", []):
            report["artifact_failures"].append(item)

    report["fixture_count"] = len(report["fixtures"])
    report["translated_adapter_runs"] = sum(
        1
        for fixture in report["fixtures"]
        for adapter in fixture.get("adapters", [])
        if adapter.get("status") == "translated"
    )
    report["incompatible_adapter_runs"] = sum(
        1
        for fixture in report["fixtures"]
        for adapter in fixture.get("adapters", [])
        if adapter.get("status") == "incompatible"
    )
    report["all_preferred_supported"] = not report["unsupported_preferred"]
    if report["artifact_failures"]:
        report["success"] = False
        report["status"] = "artifact_validation_failed"
    elif report["unsupported_preferred"]:
        report["status"] = "completed_with_capability_gaps"

    if report_path is not None:
        report_path = canonical_report_path(report_path)
        report["report_path"] = str(report_path)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        write_report(report_path, report)
    return report


def _validate_fixture(
    fixture_path: Path,
    adapters: Sequence[SimulationAdapter],
    output_dir: Path,
    *,
    load_sionna_scene: bool,
) -> Dict[str, Any]:
    try:
        simir = _read_data(fixture_path)
    except Exception as exc:
        return {
            "fixture": str(fixture_path),
            "fixture_id": fixture_path.stem,
            "status": "invalid_yaml",
            "schema_errors": [str(exc)],
            "adapters": [],
            "unsupported_preferred": [],
            "artifact_failures": [{"fixture": fixture_path.name, "error": str(exc)}],
        }

    schema_errors = validate_simir(simir)
    fixture_id = _fixture_id(simir, fixture_path)
    preferred_ids = _preferred_adapter_ids(simir)
    fixture_output_dir = output_dir / fixture_path.stem
    fixture_result: Dict[str, Any] = {
        "fixture": str(fixture_path),
        "fixture_id": fixture_id,
        "preferred_adapter_ids": preferred_ids,
        "schema_valid": not schema_errors,
        "schema_errors": list(schema_errors),
        "status": "validated" if not schema_errors else "schema_failed",
        "adapters": [],
        "unsupported_preferred": [],
        "artifact_failures": [],
    }

    if schema_errors:
        fixture_result["artifact_failures"].append({"fixture": fixture_path.name, "errors": list(schema_errors)})
        return fixture_result

    for adapter in adapters:
        adapter_result = _validate_adapter(fixture_path, simir, adapter, fixture_output_dir, load_sionna_scene)
        fixture_result["adapters"].append(adapter_result)
        if adapter_result["adapter_id"] in preferred_ids and adapter_result["status"] != "translated":
            fixture_result["unsupported_preferred"].append(
                {
                    "fixture_id": fixture_id,
                    "adapter_id": adapter_result["adapter_id"],
                    "status": adapter_result["status"],
                    "losses": adapter_result.get("losses", []),
                }
            )
        fixture_result["artifact_failures"].extend(adapter_result.get("artifact_failures", []))

    return fixture_result


def _validate_adapter(
    fixture_path: Path,
    simir: Mapping[str, Any],
    adapter: SimulationAdapter,
    fixture_output_dir: Path,
    load_sionna_scene: bool,
) -> Dict[str, Any]:
    adapter_id = adapter.capability.adapter_id
    adapter_output_dir = fixture_output_dir / adapter_id
    assessment = adapter.assess(simir)
    if not assessment.compatible:
        return {
            "adapter_id": adapter_id,
            "compatible": False,
            "status": "incompatible",
            "losses": _losses_to_dict(assessment.losses),
            "artifacts": [],
            "artifact_checks": [],
            "artifact_failures": [],
        }

    try:
        translation = adapter.translate(simir, adapter_output_dir)
    except Exception as exc:
        return {
            "adapter_id": adapter_id,
            "compatible": True,
            "status": "translation_exception",
            "exception": traceback.format_exc(),
            "losses": [{"severity": "error", "code": "adapter_exception", "message": str(exc)}],
            "artifacts": [],
            "artifact_checks": [],
            "artifact_failures": [{"fixture": fixture_path.name, "adapter_id": adapter_id, "error": str(exc)}],
        }

    artifact_checks = validate_adapter_artifacts(translation.artifacts, adapter_id=adapter_id, load_sionna_scene=load_sionna_scene)
    artifact_failures = [
        {"fixture": fixture_path.name, "adapter_id": adapter_id, "artifact": check.get("path"), "error": check.get("message")}
        for check in artifact_checks
        if not check.get("success")
    ]
    status = "translated" if translation.success and not artifact_failures else "artifact_validation_failed"
    return {
        "adapter_id": adapter_id,
        "compatible": True,
        "status": status,
        "translation_success": bool(translation.success),
        "losses": _losses_to_dict(translation.losses),
        "artifacts": [artifact.to_dict() for artifact in translation.artifacts],
        "artifact_checks": artifact_checks,
        "artifact_failures": artifact_failures,
    }


def validate_adapter_artifacts(
    artifacts: Sequence[AdapterArtifact],
    *,
    adapter_id: str = "",
    load_sionna_scene: bool = True,
) -> List[Dict[str, Any]]:
    checks: List[Dict[str, Any]] = []
    for artifact in artifacts:
        path = Path(artifact.path)
        check: Dict[str, Any] = {
            "kind": artifact.kind,
            "path": str(path),
            "media_type": artifact.media_type,
            "exists": path.is_file(),
            "success": False,
            "message": "",
        }
        if not path.is_file():
            check["message"] = "Artifact file is missing."
            checks.append(check)
            continue
        try:
            _validate_artifact_file(path, artifact.media_type)
            check["success"] = True
            check["message"] = "Artifact parsed successfully."
        except Exception as exc:
            check["message"] = f"Artifact parse failed: {exc}"
        checks.append(check)

    if adapter_id == "sionna_rt" and load_sionna_scene:
        scene_paths = [Path(artifact.path) for artifact in artifacts if artifact.kind == "mitsuba_scene"]
        for scene_path in scene_paths:
            checks.append(_validate_sionna_scene_load(scene_path))
    return checks


def _validate_artifact_file(path: Path, media_type: str) -> None:
    if path.suffix.lower() in {".yaml", ".yml", ".json"} or media_type in {"application/yaml", "application/json"}:
        payload = yaml_io.read_yaml(path)
        if not isinstance(payload, (dict, list)):
            raise ValueError("Data artifact must be a mapping or sequence")
        return
    if path.suffix.lower() == ".xml" or media_type == "application/xml":
        ET.parse(path)
        return
    if path.suffix.lower() == ".py" or media_type == "text/x-python":
        compile(path.read_text(encoding="utf-8"), str(path), "exec")
        return
    if path.stat().st_size <= 0:
        raise ValueError("Artifact is empty")


def _validate_sionna_scene_load(scene_path: Path) -> Dict[str, Any]:
    check: Dict[str, Any] = {
        "kind": "sionna_load_scene",
        "path": str(scene_path),
        "success": False,
        "message": "",
    }
    try:
        sionna_rt_spec = importlib.util.find_spec("sionna.rt")
    except (ImportError, ModuleNotFoundError, ValueError):
        sionna_rt_spec = None
    if sionna_rt_spec is None:
        check["message"] = "sionna.rt is not installed; XML parse passed but live scene load was skipped."
        check["status"] = "skipped_unavailable"
        return check
    scene = None
    try:
        from sionna.rt import load_scene

        scene = load_scene(str(scene_path), merge_shapes=False)
        check["success"] = True
        check["status"] = "loaded"
        check["scene_object_count"] = len(getattr(scene, "objects", {}) or {})
        check["radio_material_count"] = len(getattr(scene, "radio_materials", {}) or {})
        check["message"] = "Scene loaded through sionna.rt.load_scene."
    except Exception as exc:
        check["message"] = f"Sionna scene load failed: {exc}"
        check["exception"] = traceback.format_exc()
    finally:
        cleanup_errors = _release_sionna_scene(scene)
        scene = None
        if cleanup_errors:
            check["success"] = False
            check["status"] = "lifecycle_cleanup_failed"
            check["cleanup_errors"] = cleanup_errors
            check["message"] = "Sionna scene loaded, but its native runtime could not be released cleanly."
        elif check.get("status") == "loaded":
            check["lifecycle_cleanup"] = "complete"
    return check


def _release_sionna_scene(scene: Any) -> List[str]:
    """Release a Sionna 1.x scene before Dr.Jit interpreter shutdown.

    Sionna 1.0.x does not expose a public ``Scene.close()`` API. Its scene,
    scene-object, and radio-material wrappers retain bidirectional Python
    references, which can keep Mitsuba ``Shape`` and ``BSDF`` instances alive
    until after Dr.Jit starts shutting down. Break those ownership cycles and
    release the native scene deterministically instead of relying on process
    teardown order.
    """

    if scene is None:
        return []

    errors: List[str] = []
    wrapper = scene
    item = None
    material = None
    try:
        objects = getattr(wrapper, "_scene_objects", None)
        if isinstance(objects, dict):
            for item in tuple(objects.values()):
                if hasattr(item, "_scene"):
                    item._scene = None
            objects.clear()
    except Exception as exc:  # pragma: no cover - defensive against upstream API drift
        errors.append(f"scene objects: {exc}")

    try:
        materials = getattr(wrapper, "_radio_materials", None)
        if isinstance(materials, dict):
            for material in tuple(materials.values()):
                if hasattr(material, "_scene"):
                    material._scene = None
            materials.clear()
    except Exception as exc:  # pragma: no cover - defensive against upstream API drift
        errors.append(f"radio materials: {exc}")

    for attribute, empty_value in (
        ("_transmitters", {}),
        ("_receivers", {}),
        ("_preview_widget", None),
        ("_tx_array", None),
        ("_rx_array", None),
        ("_scene_params", None),
        ("_scene", None),
    ):
        try:
            current = getattr(wrapper, attribute, None)
            if isinstance(empty_value, dict) and isinstance(current, dict):
                current.clear()
            else:
                setattr(wrapper, attribute, empty_value)
        except Exception as exc:  # pragma: no cover - defensive against upstream API drift
            errors.append(f"{attribute}: {exc}")

    scene = None
    wrapper = None
    item = None
    material = None
    gc.collect()

    try:
        import drjit as dr
        import mitsuba as mi

        mi.Thread.wait_for_tasks()
        dr.sync_thread()
        dr.flush_malloc_cache()
    except Exception as exc:  # pragma: no cover - depends on optional native runtime
        errors.append(f"Mitsuba/Dr.Jit flush: {exc}")
    return errors


def _environment_summary() -> Dict[str, Any]:
    modules = {}
    for name in ("ansys.aedt.core", "sionna", "sionna.rt", "mitsuba", "drjit"):
        try:
            spec = importlib.util.find_spec(name)
        except Exception as exc:
            modules[name] = {"available": False, "error": str(exc)}
        else:
            modules[name] = {"available": spec is not None, "origin": spec.origin if spec else ""}
    return {"python": sys.executable, "modules": modules}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Validate SimIR fixtures against real MetaClaw solver adapters.")
    parser.add_argument("--fixtures-dir", type=Path, default=DEFAULT_FIXTURES_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT_PATH)
    parser.add_argument("--no-sionna-load", action="store_true", help="Skip live sionna.rt.load_scene checks.")
    parser.add_argument("--fail-on-gaps", action="store_true", help="Return non-zero if preferred adapters have capability gaps.")
    args = parser.parse_args(argv)
    report = run_cross_solver_validation(
        fixtures_dir=args.fixtures_dir,
        output_dir=args.output_dir,
        report_path=args.report,
        load_sionna_scene=not args.no_sionna_load,
    )
    print(yaml_io.dumps(report), end="")
    if not report.get("success"):
        return 2
    if args.fail_on_gaps and not report.get("all_preferred_supported", False):
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
