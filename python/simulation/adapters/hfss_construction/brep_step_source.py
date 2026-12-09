"""HFSS geometry from the shared USD BRep layer, one checked STEP file per part.

`prepare_brep_step_parts` builds a `metaclaw_core.geometry.BrepModel` and writes one STEP
file per part.  Each file has already been read back by OpenCASCADE and checked (valid
shape, face count, volume) by `metaclaw_core.geometry.step` before this module sees it.
`step_source_from_build` returns the same plan from a build the caller already has, so one build can feed both the HFSS import and the HARP lowering.

`import_brep_step_parts` brings those files into an open HFSS design with native healing
off, names each imported body after its part, assigns its material and `solve_inside`, and
reads the body volume back from HFSS; a missing body, an extra body or a volume outside
tolerance refuses.  It creates no setup, port or boundary and never analyzes.

`check_brep_hfss_import` compares the open design with the source read-only and returns
schema `metaclaw.brep-hfss-import-check/1` using relative tolerance `VOLUME_TOLERANCE`.

Evidence boundary: preparing the files is structural. The import and check functions have
run only against a recording stand-in. Native behaviour remains unobserved.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping

from metaclaw_core.geometry import BrepModel, GeometryService

SCHEMA = "metaclaw.hfss-brep-step-source/1"
VOLUME_TOLERANCE = 1e-4  # relative, HFSS body volume against the kernel volume


class BrepStepSourceError(RuntimeError):
    """The STEP source could not be prepared or the HFSS import did not match it."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise BrepStepSourceError(message)


def prepare_brep_step_parts(model: BrepModel, output_dir: str | Path, *,
                            service: GeometryService | None = None, chord_mm: float = 0.02) -> dict:
    """Build `model` and return the HFSS import plan (schema `metaclaw.hfss-brep-step-source/1`)."""
    output_dir = Path(output_dir).resolve()
    built = (service or GeometryService()).build(model, output_dir, chord_mm=chord_mm, step=True)
    return step_source_from_build(built, output_dir)


def step_source_from_build(built, output_dir) -> dict:
    output_dir = Path(output_dir).resolve()
    _require(built.step is not None and len(built.step) == len(built.parts), "one STEP record per part is required")
    parts = []
    for part, step in zip(built.parts, built.step):
        _require(step["id"] == part["id"], "STEP records are out of order")
        conductor = part["role"] == "conductor"
        material = "pec" if conductor and part["material"] == "pec" else part["material"]
        record = {"id": part["id"], "role": part["role"], "step_path": str(output_dir / step["step"]),
                  "hfss_material": material, "solve_inside": not conductor,
                  "kernel_volume_mm3": part["volume_mm3"], "kernel_faces": part["faces"],
                  "bounds_mm": part["bounds_mm"], "opencascade": step["opencascade"],
                  "step_volume_relative_deviation": step["volume_relative_deviation"]}
        if not conductor:
            properties = built.manifest["materials"].get(part["material"])
            _require(properties is not None, f"dielectric part {part['id']} has no material record")
            record["material_properties"] = properties
        parts.append(record)
    return {"schema": SCHEMA, "units": "mm", "name": built.manifest["name"], "kernel": built.manifest["kernel"],
            "kernel_version": built.manifest["kernel_version"], "directory": str(output_dir), "parts": parts,
            "solve_performed": False}


def _ensure_material(hfss: Any, name: str, properties: Mapping[str, Any]) -> None:
    materials = hfss.materials
    exists = getattr(materials, "exists_material", None) or getattr(materials, "checkifmaterialexists")
    if exists(name):
        return
    material = materials.add_material(name)
    _require(bool(material), f"HFSS did not create material {name}")
    material.permittivity = float(properties["epsilon_r"])
    material.permeability = float(properties.get("mu_r", 1.0))
    if "conductivity_s_m" in properties:
        material.conductivity = float(properties["conductivity_s_m"])
    else:
        material.dielectric_loss_tangent = float(properties.get("loss_tangent", 0.0))


def import_brep_step_parts(hfss: Any, source: Mapping[str, Any], *,
                           volume_tolerance: float = VOLUME_TOLERANCE) -> list[dict]:
    """Import every part of a prepared source into the open HFSS design and verify it.

    Returns one receipt per part.  Never creates a setup and never analyzes.
    """
    _require(source.get("schema") == SCHEMA and source.get("units") == "mm", "unsupported BRep STEP source")
    _require(str(hfss.modeler.model_units).lower() == "mm", "the HFSS design must use millimetre model units")
    receipts = []
    for part in source["parts"]:
        step_path = Path(part["step_path"])
        _require(step_path.is_file(), f"STEP file is missing: {step_path.name}")
        before = set(hfss.modeler.object_names)
        _require(part["id"] not in before, f"an object named {part['id']} already exists")
        result = hfss.modeler.import_3d_cad(str(step_path), healing=False)
        _require(result is True, f"HFSS refused the STEP import of {part['id']}")
        created = sorted(set(hfss.modeler.object_names) - before)
        _require(len(created) == part["opencascade"]["solids"],
                 f"{part['id']}: expected {part['opencascade']['solids']} imported bodies, found {len(created)}")
        if part["role"] == "dielectric":
            _ensure_material(hfss, part["hfss_material"], part["material_properties"])
        names, volume = [], 0.0
        for index, original in enumerate(created):
            body = hfss.modeler[original]
            body.name = part["id"] if len(created) == 1 else f"{part['id']}_{index}"
            body.material_name = part["hfss_material"]
            body.solve_inside = bool(part["solve_inside"])
            value = float(body.volume)
            _require(math.isfinite(value) and value > 0.0, f"{part['id']}: HFSS reports no positive volume")
            names.append(body.name)
            volume += value
        kernel_vol = float(part["kernel_volume_mm3"])
        _require(math.isfinite(kernel_vol) and kernel_vol > 0.0, f"{part['id']}: non-positive kernel volume")
        deviation = (volume - kernel_vol) / kernel_vol
        _require(abs(deviation) <= volume_tolerance,
                 f"{part['id']}: HFSS volume deviates from the source by {deviation:+.3e}")
        receipts.append({"id": part["id"], "hfss_objects": names, "hfss_material": part["hfss_material"],
                         "solve_inside": bool(part["solve_inside"]), "hfss_volume_mm3": volume,
                         "volume_relative_deviation": deviation, "native_healing": False,
                         "solve_performed": False})
    return receipts


IMPORT_CHECK_SCHEMA = "metaclaw.brep-hfss-import-check/1"


def check_brep_hfss_import(hfss: Any, source: Mapping[str, Any], *,
                           volume_tolerance: float = VOLUME_TOLERANCE) -> dict:
    """Compare the bodies of an open HFSS design with a prepared BRep STEP source.

    Read-only: reads object names, volumes, material names and solve_inside; never imports,
    renames, assigns, creates a setup or analyzes. Design mismatches are reported in the
    record (``passed`` False with reasons); malformed input raises BrepStepSourceError.
    """
    _require(source.get("schema") == SCHEMA and source.get("units") == "mm", "unsupported BRep STEP source")
    _require(str(hfss.modeler.model_units).lower() == "mm", "the HFSS design must use millimetre model units")
    try:
        volume_tolerance = float(volume_tolerance)
    except (TypeError, ValueError, OverflowError) as exc:
        raise BrepStepSourceError("volume tolerance must be finite and positive") from exc
    _require(math.isfinite(volume_tolerance) and volume_tolerance > 0.0,
             "volume tolerance must be finite and positive")

    source_parts = source["parts"]
    kernel_volumes = []
    for part in source_parts:
        try:
            volume = float(part["kernel_volume_mm3"])
        except (TypeError, ValueError, OverflowError) as exc:
            raise BrepStepSourceError(f"{part['id']}: non-positive kernel volume") from exc
        _require(math.isfinite(volume) and volume > 0.0, f"{part['id']}: non-positive kernel volume")
        kernel_volumes.append(volume)

    solid_counts = []
    for part in source_parts:
        try:
            solids = int(part["opencascade"]["solids"])
        except (TypeError, ValueError, OverflowError) as exc:
            raise BrepStepSourceError(f"{part['id']}: no solids") from exc
        _require(solids >= 1, f"{part['id']}: no solids")
        solid_counts.append(solids)

    expected_by_part = {}
    for part, solids in zip(source_parts, solid_counts):
        part_id = part["id"]
        _require(part_id not in expected_by_part, f"duplicate part id: {part_id}")
        expected_by_part[part_id] = [part_id] if solids == 1 else [f"{part_id}_{i}" for i in range(solids)]

    present = list(hfss.modeler.object_names)
    present_names = set(present)
    expected_names = {name for names in expected_by_part.values() for name in names}
    extra_objects = sorted(name for name in present if name not in expected_names)

    parts = []
    for part, kernel_volume in zip(source_parts, kernel_volumes):
        expected_objects = expected_by_part[part["id"]]
        found_objects = [name for name in expected_objects if name in present_names]
        missing_objects = [name for name in expected_objects if name not in present_names]
        reasons = []
        if missing_objects:
            reasons.append("missing: " + ", ".join(missing_objects))

        bodies = [hfss.modeler[name] for name in found_objects]
        volumes = []
        for name, body in zip(found_objects, bodies):
            try:
                volume = float(body.volume)
            except Exception:
                volume = math.nan
            if math.isfinite(volume) and volume > 0.0:
                volumes.append(volume)
            else:
                reasons.append(f"no finite positive volume: {name}")

        hfss_volume = None
        difference = None
        if len(volumes) == len(expected_objects):
            hfss_volume = sum(volumes, 0.0)
            difference = (hfss_volume - kernel_volume) / kernel_volume
            if abs(difference) > volume_tolerance:
                reasons.append(f"volume differs by {difference:+.3e}")

        expected_material = part["hfss_material"]
        hfss_materials = [str(body.material_name) for body in bodies]
        for name, actual in zip(found_objects, hfss_materials):
            if actual.lower() != str(expected_material).lower():
                reasons.append(f"material: {name} is {actual}")

        expected_solve_inside = bool(part["solve_inside"])
        hfss_solve_inside = [bool(body.solve_inside) for body in bodies]
        for name, actual in zip(found_objects, hfss_solve_inside):
            if actual != expected_solve_inside:
                reasons.append(f"solve_inside: {name} is {actual}")

        parts.append({
            "id": part["id"],
            "role": part["role"],
            "expected_objects": expected_objects,
            "found_objects": found_objects,
            "missing_objects": missing_objects,
            "kernel_volume_mm3": kernel_volume,
            "hfss_volume_mm3": hfss_volume,
            "volume_relative_difference": difference,
            "expected_material": expected_material,
            "hfss_materials": hfss_materials,
            "expected_solve_inside": expected_solve_inside,
            "hfss_solve_inside": hfss_solve_inside,
            "reasons": reasons,
            "passed": not reasons,
        })

    return {
        "schema": IMPORT_CHECK_SCHEMA,
        "source_schema": SCHEMA,
        "source_name": source.get("name"),
        "units": "mm",
        "volume_tolerance_relative": float(volume_tolerance),
        "parts": parts,
        "extra_objects": extra_objects,
        "passed": bool(parts) and not extra_objects and all(p["passed"] for p in parts),
        "read_only": True,
        "solve_performed": False,
        "analyze_called": False,
    }
