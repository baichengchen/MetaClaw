"""Optional CadQuery/OCC export for the construction-validated Hydra-R3D seed.

The logical Hydra-R3D contract remains solver-neutral and ships without a
CadQuery dependency.  This module is an optional local exporter: when CadQuery
is available it turns the exact primitive graph into a sharp-wall STEP air
volume and three housing parts.  STEP generation is construction evidence, not
electromagnetic, CAM, tolerance, or fabrication-performance evidence.
"""

from __future__ import annotations

import hashlib
import os
import re
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path
from metaclaw_core import yaml_io
from filterlib.artifact_io import ENCODING, plain_data

from typing import Any, Mapping

from .hydra_r3d import (
    HydraR3DDesign,
    R3DBox,
    R3DCylinder,
    canonical_sha256,
    validate_hydra_r3d_construction,
)


CAD_EXPORT_SCHEMA = "metaclaw.hydra-r3d-cad-export/1.1"
CAD_VALIDATION_SCHEMA = "metaclaw.hydra-r3d-cad-validation/1.1"


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _yaml_bytes(value: Any) -> bytes:
    return yaml_io.dumps(plain_data(value), sort_keys=True).encode("utf-8")


def _normalize_step_header(path: Path) -> None:
    """Canonicalize volatile OCC session fields in a freshly exported STEP file."""

    payload = path.read_bytes()
    normalized, replacements = re.subn(
        rb"(FILE_NAME\('Open CASCADE Shape Model',')[^']+(')",
        rb"\g<1>2000-01-01T00:00:00\g<2>",
        payload,
        count=1,
    )
    if replacements != 1:
        raise RuntimeError(f"STEP FILE_NAME timestamp was not found exactly once: {path.name}")
    normalized, product_replacements = re.subn(
        rb"(Open CASCADE STEP translator [0-9.]+ )[0-9]+(\.[0-9]+)?",
        lambda match: match.group(1) + b"0" + (match.group(2) or b""),
        normalized,
    )
    if product_replacements < 2 or product_replacements % 2:
        raise RuntimeError(
            f"unexpected OCC PRODUCT identifier count in STEP file: {path.name}"
        )
    assembly_index = 0

    def _renumber_assembly(match: re.Match[bytes]) -> bytes:
        nonlocal assembly_index
        assembly_index += 1
        return match.group(1) + str(assembly_index).encode("ascii") + match.group(2)

    normalized = re.sub(
        rb"(NEXT_ASSEMBLY_USAGE_OCCURRENCE\(')[0-9]+(')",
        _renumber_assembly,
        normalized,
    )
    path.write_bytes(normalized)


def _load_cadquery() -> Any:
    try:
        import cadquery as cq  # type: ignore[import-not-found]
    except Exception as exc:  # pragma: no cover - environment-specific branch
        raise RuntimeError(
            "CadQuery is required for STEP export; the solver-neutral YAML and "
            "SimIR generators do not require it"
        ) from exc
    version = str(getattr(cq, "__version__", ""))
    if not version:
        raise RuntimeError("CadQuery import succeeded but its version is unavailable")
    return cq


def cadquery_capability() -> dict[str, Any]:
    try:
        cq = _load_cadquery()
    except RuntimeError as exc:
        return {"available": False, "version": None, "reason": str(exc)}
    return {"available": True, "version": str(cq.__version__), "reason": None}


def _shape_for_primitive(cq: Any, primitive: R3DBox | R3DCylinder) -> Any:
    low, _ = primitive.bounds_mm
    if isinstance(primitive, R3DBox):
        return cq.Solid.makeBox(
            primitive.size_mm[0],
            primitive.size_mm[1],
            primitive.size_mm[2],
            cq.Vector(*low),
        )
    return cq.Solid.makeCylinder(
        primitive.radius_mm,
        primitive.length_mm,
        cq.Vector(low[0], primitive.center_mm[1], primitive.center_mm[2]),
        cq.Vector(1.0, 0.0, 0.0),
    )


def _fuse_air_graph(cq: Any, design: HydraR3DDesign) -> Any:
    shapes = [_shape_for_primitive(cq, primitive) for primitive in design.boxes]
    if not shapes:
        raise ValueError("Hydra-R3D design has no air primitives")
    result = shapes[0]
    for shape in shapes[1:]:
        result = result.fuse(shape)
    return result.clean()


def _housing_block(cq: Any, design: HydraR3DDesign, z0: float, z1: float) -> Any:
    envelope = design.physical_spec["envelope"]
    x0, y0, _ = (float(value) for value in envelope["origin_mm"])
    sx, sy, _ = (float(value) for value in envelope["size_mm"])
    return cq.Solid.makeBox(sx, sy, z1 - z0, cq.Vector(x0, y0, z0))


def _bbox_payload(shape: Any) -> list[float]:
    box = shape.BoundingBox()
    return [
        float(box.xmin),
        float(box.ymin),
        float(box.zmin),
        float(box.xmax),
        float(box.ymax),
        float(box.zmax),
    ]


def _shape_payload(shape: Any) -> dict[str, Any]:
    solids = list(shape.Solids())
    return {
        "bounding_box_mm": _bbox_payload(shape),
        "solid_count": len(solids),
        "volume_mm3": float(sum(item.Volume() for item in solids)),
        "closed": bool(solids) and all(bool(item.isValid()) for item in solids),
    }


@dataclass(frozen=True)
class HydraR3DCadExport:
    output_dir: Path
    manifest: Mapping[str, Any]
    validation: Mapping[str, Any]

    @property
    def manifest_path(self) -> Path:
        return self.output_dir / "cad_manifest.yaml"


def _read_step(cq: Any, path: Path) -> Any:
    workplane = cq.importers.importStep(str(path))
    values = list(workplane.vals())
    if not values:
        raise ValueError(f"STEP readback produced no shapes: {path.name}")
    if len(values) == 1:
        return values[0]
    return cq.Compound.makeCompound(values)


def validate_hydra_r3d_cad_directory(
    design: HydraR3DDesign,
    directory: str | Path,
    *,
    expected_manifest: Mapping[str, Any] | None = None,
    bbox_tolerance_mm: float = 1.0e-5,
    _original_read_only: bool = False,
) -> dict[str, Any]:
    """Reopen every STEP file and verify hashes, solids, and bounding boxes."""

    design.validate_integrity()
    cq = _load_cadquery()
    root = Path(directory).resolve()
    if not root.is_dir():
        raise ValueError("CAD export directory does not exist")
    manifest_path = root / ("cad_manifest.json" if _original_read_only else "cad_manifest.yaml")
    manifest = (
        dict(expected_manifest)
        if expected_manifest is not None
        else yaml_io.loads(manifest_path.read_text(encoding="utf-8"))
    )
    expected_schema = "metaclaw.hydra-r3d-cad-export/1.0" if _original_read_only else CAD_EXPORT_SCHEMA
    if manifest.get("schema") != expected_schema or (not _original_read_only and manifest.get("encoding") != ENCODING):
        raise ValueError("unsupported Hydra-R3D CAD manifest schema")
    if manifest.get("geometry_sha256") != design.geometry_sha256:
        raise ValueError("CAD manifest geometry hash does not match the design")
    if manifest.get("design_integrity_sha256") != design.integrity_sha256:
        raise ValueError("CAD manifest design-integrity hash does not match the design")

    checks: list[dict[str, Any]] = []
    blockers: list[str] = []

    def record(check_id: str, passed: bool, evidence: Any) -> None:
        checks.append({"id": check_id, "passed": bool(passed), "evidence": evidence})
        if not passed:
            blockers.append(check_id)

    listed_names = []
    for artifact in manifest.get("artifacts", []):
        name = artifact.get("name")
        if not isinstance(name, str) or Path(name).name != name or not name.endswith(".step"):
            record("artifact_name_allowlist", False, name)
            continue
        listed_names.append(name)
        path = root / name
        exists = path.is_file() and path.stat().st_size > 0
        record(f"{name}:nonempty", exists, path.stat().st_size if path.exists() else None)
        if not exists:
            continue
        hash_ok = _file_sha256(path) == artifact.get("sha256")
        size_ok = path.stat().st_size == artifact.get("size_bytes")
        record(f"{name}:hash_and_size", hash_ok and size_ok, artifact)
        try:
            shape = _read_step(cq, path)
            observed = _shape_payload(shape)
        except Exception as exc:
            record(f"{name}:step_readback", False, str(exc))
            continue
        expected = artifact.get("shape", {})
        expected_bbox = expected.get("bounding_box_mm", [])
        observed_bbox = observed["bounding_box_mm"]
        bbox_ok = (
            len(expected_bbox) == 6
            and all(
                abs(float(left) - float(right)) <= bbox_tolerance_mm
                for left, right in zip(expected_bbox, observed_bbox)
            )
        )
        shape_ok = (
            observed["solid_count"] == expected.get("solid_count")
            and observed["solid_count"] >= 1
            and observed["closed"] is True
            and observed["volume_mm3"] > 0.0
        )
        record(f"{name}:step_readback", bbox_ok and shape_ok, observed)

    expected_names = {
        "hydra_r3d_air_void.step",
        "hydra_r3d_housing_lower.step",
        "hydra_r3d_housing_septum.step",
        "hydra_r3d_housing_upper.step",
        "hydra_r3d_housing_assembly.step",
    }
    record("exact_step_artifact_set", set(listed_names) == expected_names, sorted(listed_names))
    actual_step_names = {path.name for path in root.glob("*.step")}
    record("no_unlisted_step_files", actual_step_names == expected_names, sorted(actual_step_names))

    return {
        "schema": CAD_VALIDATION_SCHEMA,
        "encoding": ENCODING,
        "geometry_sha256": design.geometry_sha256,
        "design_integrity_sha256": design.integrity_sha256,
        "passed": not blockers,
        "checks": checks,
        "blockers": blockers,
        "claims": {
            "sharp_wall_step_generated": True,
            "step_readback_validated": not blockers,
            "fillets_generated": False,
            "cam_validated": False,
            "manufacturing_performance_validated": False,
            "electromagnetic_performance_validated": False,
            "hfss_run": "not_run",
        },
    }


def export_hydra_r3d_step(
    design: HydraR3DDesign,
    output_dir: str | Path,
) -> HydraR3DCadExport:
    """Export a fresh, validated sharp-wall STEP bundle without launching HFSS."""

    if not isinstance(design, HydraR3DDesign):
        raise ValueError("current writer requires a fresh Hydra design")
    design.validate_integrity()
    construction = validate_hydra_r3d_construction(design)
    if construction.get("passed") is not True:
        raise ValueError(f"construction validation failed: {construction.get('blockers')}")
    cq = _load_cadquery()

    destination = Path(output_dir).resolve()
    parent = destination.parent
    parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"CAD output directory already exists: {destination}")
    if len(str(destination)) > 220:
        raise ValueError("CAD output path is too long for reliable AEDT/STEP handoff")

    staging = Path(tempfile.mkdtemp(prefix=f".{destination.name}-", dir=str(parent))).resolve()
    try:
        air = _fuse_air_graph(cq, design)
        parts = {
            "hydra_r3d_housing_lower.step": _housing_block(cq, design, 0.0, 13.16).cut(air).clean(),
            "hydra_r3d_housing_septum.step": _housing_block(cq, design, 13.16, 15.16).cut(air).clean(),
            "hydra_r3d_housing_upper.step": _housing_block(cq, design, 15.16, 28.32).cut(air).clean(),
        }
        assembly = cq.Compound.makeCompound([shape for shape in parts.values()])
        shapes = {
            "hydra_r3d_air_void.step": air,
            **parts,
            "hydra_r3d_housing_assembly.step": assembly,
        }

        artifacts = []
        for name, shape in shapes.items():
            path = staging / name
            cq.exporters.export(shape, str(path), exportType="STEP")
            if not path.is_file() or path.stat().st_size <= 0:
                raise RuntimeError(f"CadQuery did not create a nonempty STEP file: {name}")
            _normalize_step_header(path)
            artifacts.append(
                {
                    "name": name,
                    "sha256": _file_sha256(path),
                    "size_bytes": path.stat().st_size,
                    "shape": _shape_payload(shape),
                }
            )

        manifest = {
            "schema": CAD_EXPORT_SCHEMA,
            "encoding": ENCODING,
            "artifact_id": design.artifact_id,
            "geometry_sha256": design.geometry_sha256,
            "design_integrity_sha256": design.integrity_sha256,
            "cadquery_version": str(cq.__version__),
            "geometry_model": "sharp_wall_air_void_and_three_piece_housing",
            "artifacts": sorted(artifacts, key=lambda item: item["name"]),
            "step_bytes_determinism": {
                "claimed_within_same_cadquery_occ_version": True,
                "normalized_volatile_fields": {
                    "file_name_timestamp": "2000-01-01T00:00:00",
                    "occ_session_product_counter": "0 with component suffix retained",
                    "assembly_usage_counter": "renumbered from 1 in file order",
                },
                "cross_version_claim": False,
            },
            "claim_scope": (
                "construction STEP with native readback; no fillet, CAM, tolerance, "
                "electromagnetic, fabrication, or measurement claim"
            ),
        }
        (staging / "cad_manifest.yaml").write_bytes(_yaml_bytes(manifest))
        validation = validate_hydra_r3d_cad_directory(
            design,
            staging,
            expected_manifest=manifest,
        )
        if validation.get("passed") is not True:
            raise RuntimeError(f"STEP readback validation failed: {validation.get('blockers')}")
        (staging / "cad_validation.yaml").write_bytes(_yaml_bytes(validation))
        os.replace(staging, destination)
        return HydraR3DCadExport(
            output_dir=destination,
            manifest=manifest,
            validation=validation,
        )
    except Exception:
        if staging.exists():
            shutil.rmtree(staging)
        raise


__all__ = [
    "CAD_EXPORT_SCHEMA",
    "CAD_VALIDATION_SCHEMA",
    "HydraR3DCadExport",
    "cadquery_capability",
    "export_hydra_r3d_step",
    "validate_hydra_r3d_cad_directory",
]
