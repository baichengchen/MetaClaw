"""Read-only original Hydra artifact verification; never a fresh writer or authority.

Original compact-JSON identities remain here solely to inspect retained generation
1 artifacts. Current generators use artifact_io's explicitly marked YAML identity.
"""
from __future__ import annotations
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping
from metaclaw_core import yaml_io
from .hydra_r3d import HydraR3DDesign, generate_hydra_r3d_design, hydra_r3d_spec
from .parallel_paths import synthesize_hydra6

BUNDLE_SCHEMA = "metaclaw.hydra-r3d-bundle-manifest/1.0"
JSON_ARTIFACTS = tuple(name + ".json" for name in (
    "circuit_matrix", "circuit_spec", "construction_validation", "design",
    "fabrication", "geometry", "layout", "optimization_contract", "physical_spec",
    "provenance", "simir", "stage"))
LOGICAL_ARTIFACTS = JSON_ARTIFACTS + ("cutaway.svg", "isometric.svg")
CAD_ARTIFACTS = ("cad/cad_manifest.json", "cad/cad_validation.json") + tuple(
    "cad/" + name + ".step" for name in ("hydra_r3d_air_void", "hydra_r3d_housing_assembly",
        "hydra_r3d_housing_lower", "hydra_r3d_housing_septum", "hydra_r3d_housing_upper"))
MEDIA_TYPES = {name: ("application/json" if name.endswith(".json") else
    "image/svg+xml" if name.endswith(".svg") else "model/step")
    for name in LOGICAL_ARTIFACTS + CAD_ARTIFACTS}

def canonical_sha256(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
        ensure_ascii=True, allow_nan=False).encode("utf-8")).hexdigest()

def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()

def _strict_json_bytes(value: bytes, label: str) -> Any:
    try:
        return yaml_io.loads(value)
    except Exception as exc:
        from .demo_hydra_r3d import BundleVerificationError
        raise BundleVerificationError(f"{label} is not a valid retained data document") from exc

def original_parallel_payload(current: Mapping[str, Any]) -> dict[str, Any]:
    """Reconstruct the original graph/design chain, never an executable record."""
    value = deepcopy(dict(current))
    if value.get("schema") != "metaclaw.three-path-design/2.0" or value.get("encoding") != "metaclaw.filter-artifact/yaml/2":
        raise ValueError("expected explicit current parallel payload for original comparison")
    value.pop("encoding"); value["schema"] = "metaclaw.three-path-design/1.0"
    graph = value["graph"]
    if graph.get("schema") != "metaclaw.three-path-topology/2.0" or graph.get("encoding") != "metaclaw.filter-artifact/yaml/2":
        raise ValueError("parallel graph format mismatch")
    graph.pop("encoding"); graph["schema"] = "metaclaw.three-path-topology/1.0"
    graph.pop("graph_sha256")
    graph["graph_sha256"] = canonical_sha256(graph)
    value["integrity"]["graph_sha256"] = graph["graph_sha256"]
    value["fit"]["diagnostics"]["three_path"]["graph_sha256"] = graph["graph_sha256"]
    value.pop("design_sha256")
    value["design_sha256"] = canonical_sha256(value)
    return value

def _original_values(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _original_values(item) for key, item in value.items() if key != "encoding"}
    if isinstance(value, (list, tuple)):
        return [_original_values(item) for item in value]
    if isinstance(value, str) and value.startswith("metaclaw.hydra") and value.endswith(("/1.1", "/2.1")):
        return value[:-1] + "0"
    return deepcopy(value)

class OriginalDesignView:
    """Immutable comparison view; not accepted by any current design writer."""
    def __init__(self, current: Any):
        current.validate_integrity()
        self._current = current
        self.boxes = current.boxes
        self.ports = current.ports
        self.physical_spec = _original_values(current.physical_spec)
        current_parallel = getattr(current, "circuit_payload", None)
        if current_parallel is None:
            current_parallel = synthesize_hydra6(spec=hydra_r3d_spec(), n_starts=1).to_payload()
        parallel = original_parallel_payload(current_parallel)
        self.circuit_design_sha256 = canonical_sha256(parallel)
        self.circuit_matrix = current.circuit_matrix
        geometry = _original_values(current.geometry_payload)
        if "circuit_matrix_sha256" in geometry:
            geometry["circuit_matrix_sha256"] = canonical_sha256([list(row) for row in current.circuit_matrix])
        self.geometry_payload = geometry
        self.geometry_sha256 = canonical_sha256(geometry)
        prefix = "hydra-r3d-v2-" if hasattr(current, "circuit_payload") else "hydra-r3d-"
        self.artifact_id = prefix + self.geometry_sha256[:16]
        integrity = _original_values(current._integrity_payload())
        integrity["circuit_design_sha256"] = self.circuit_design_sha256
        if "circuit_payload" in integrity:
            integrity["circuit_payload"] = parallel
        self.integrity_sha256 = canonical_sha256(integrity)
    def validate_integrity(self):
        self._current.validate_integrity()

def verify_original_bundle(
    bundle_dir: Path | str,
    *,
    design_model: HydraR3DDesign | None = None,
) -> dict[str, Any]:
    """Verify recursive roster, hashes, semantic bindings, and STEP reopen."""

    from .demo_hydra_r3d import BundleVerificationError, _adapter_summary
    from .hydra_r3d_cad import cadquery_capability, validate_hydra_r3d_cad_directory
    from simir.validate import validate_simir
    bundle_dir = Path(bundle_dir)
    if bundle_dir.is_symlink() or not bundle_dir.is_dir():
        raise BundleVerificationError(f"bundle directory is missing or unsafe: {bundle_dir}")
    manifest_path = bundle_dir / "manifest.json"
    if manifest_path.is_symlink() or not manifest_path.is_file():
        raise BundleVerificationError("bundle manifest is missing or unsafe")
    manifest = _strict_json_bytes(manifest_path.read_bytes(), "manifest.json")
    if not isinstance(manifest, Mapping) or manifest.get("schema") != BUNDLE_SCHEMA:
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
        + ["manifest.json"]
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
    expected_entry_names = [name for name in expected_files if name != "manifest.json"]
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
        name: _strict_json_bytes((bundle_dir / name).read_bytes(), name)
        for name in JSON_ARTIFACTS
    }
    design = parsed["design.json"]
    geometry = parsed["geometry.json"]
    construction = parsed["construction_validation.json"]
    stage = parsed["stage.json"]
    simir = parsed["simir.json"]
    matrix = parsed["circuit_matrix.json"]
    provenance = parsed["provenance.json"]
    fabrication = parsed["fabrication.json"]
    optimization = parsed["optimization_contract.json"]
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

    if design_model is not None:
        raise BundleVerificationError("current design cannot authorize original evidence")
    design_model = OriginalDesignView(generate_hydra_r3d_design())
    if design_model.artifact_id != manifest["artifact_id"]:
        raise BundleVerificationError("runtime design does not match retained artifact")
    if design_model.geometry_sha256 != bindings.get("geometry_semantic_sha256"):
        raise BundleVerificationError("runtime geometry does not match retained geometry binding")
    if design_model.circuit_design_sha256 != design.get("circuit_design_sha256") or design_model.integrity_sha256 != design.get("design_integrity_sha256"):
        raise BundleVerificationError("original design/parallel identity reconstruction mismatch")
    if cad_included:
        capability = cadquery_capability()
        if capability.get("available") is not True:
            raise BundleVerificationError(
                "retained STEP files are hash-valid, but CadQuery is unavailable for required reopen validation"
            )
        cad_manifest = _strict_json_bytes(
            (bundle_dir / "cad" / "cad_manifest.json").read_bytes(), "cad/cad_manifest.json"
        )
        cad_validation = _strict_json_bytes(
            (bundle_dir / "cad" / "cad_validation.json").read_bytes(), "cad/cad_validation.json"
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
            reopened = validate_hydra_r3d_cad_directory(design_model, bundle_dir / "cad", _original_read_only=True)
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
    return dict(manifest, read_only_legacy=True, launch_permitted=False)



def inspect_original_bound_run(root: Path) -> dict[str, Any]:
    """Original generation-2 closed-tree integrity, without fresh qualification.

    The retired runner is not regenerated or executed. Original verdicts are
    retained as source records; their success flags are never adopted here.
    """
    from .hydra_r3d_bound_evidence import _stable_bytes, _safe_relative, _is_reparse, _require, HydraBoundEvidenceError
    root = root.resolve(strict=True)
    runtime = root / "bound-runtime"
    _require(not _is_reparse(root) and runtime.is_dir() and not _is_reparse(runtime), "unsafe original runtime")
    _require(not (runtime / "bound-input-manifest.yaml").exists(), "mixed original/current runtime refused")
    manifest_path = runtime / "bound-input-manifest.json"
    raw, attestation = _stable_bytes(manifest_path, maximum_bytes=16*1024*1024, required_root=root)
    manifest = yaml_io.loads(raw)
    _require(isinstance(manifest, dict) and set(manifest) == {"schema","entrypoint","python_import_root","files"}, "original manifest shape mismatch")
    _require(manifest["schema"] == "metaclaw.hfss_bound_input_manifest/2.0", "unknown original native generation")
    _require(manifest["entrypoint"] == "hfss/runner.py" and manifest["python_import_root"] == "hfss", "original execution layout mismatch")
    files=manifest["files"]
    _require(isinstance(files,dict) and "hfss/runner.py" in files, "original manifest runner missing")
    _require(len({str(name).casefold() for name in files}) == len(files), "original paths collide")
    records={}
    for name,claimed in files.items():
        relative=_safe_relative(name)
        member=runtime.joinpath(*relative.parts)
        _,record=_stable_bytes(member,maximum_bytes=64*1024*1024,required_root=runtime)
        _require(record["sha256"] == claimed, "original bound member changed")
        records[name]=record
    for entry in runtime.rglob("*"):
        _require(not _is_reparse(entry), "original tree contains a reparse point")
    actual={entry.relative_to(runtime).as_posix() for entry in runtime.rglob("*") if entry.is_file()}
    _require(actual == set(files)|{"bound-input-manifest.json"}, "original closed-tree roster mismatch")
    bootstrap_path=root/"evidence/bound-runtime-bootstrap.json"
    bootstrap_raw,_=_stable_bytes(bootstrap_path,maximum_bytes=16*1024*1024,required_root=root)
    bootstrap=yaml_io.loads(bootstrap_raw)
    _require(bootstrap.get("schema") == "metaclaw.hfss_bound_runtime_bootstrap/1.0" and bootstrap.get("manifest") == manifest and bootstrap.get("manifest_sha256") == canonical_sha256(manifest), "original bootstrap binding mismatch")
    original_reports={}
    for name in ("hfss-run-report.json","output-manifest.json"):
        path=root/"evidence"/name
        if path.exists():
            report_raw,report_file=_stable_bytes(path,maximum_bytes=128*1024*1024,required_root=root)
            original_reports[name]={"record":yaml_io.loads(report_raw),"file":report_file}
    return {"schema":"metaclaw.hydra-original-integrity-inspection/1.0",
        "encoding":"metaclaw.filter-artifact/yaml/2", "read_only_legacy":True,
        "integrity_only":True,"bound_file_integrity_verified":True,
        "native_solve_verified":False,"fullwave_validated":False,"launch_permitted":False,
        "runner_authorization":"not_revalidated_retired_generation",
        "original_manifest":manifest,"manifest_file":attestation,"original_reports":original_reports}
