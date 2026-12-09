"""Checked geometry draft -> HARP scene request, with a per-part material table (SOL-004).

`lower_draft` takes a `metaclaw.geometry-draft/1` draft (name, parts, local_materials), builds
it with the CAD kernel (or uses a build the caller already has), voxelizes the meshes and
emits the `metaclaw.antenna-scene/1` request of `harp_scene.harp_request`. It returns the
request **prepared, not started**: the caller (the user) decides whether to run it.

Material rule (the SOL-004 gate): every part's material is read from one place — the
shared catalogue for a catalogue id, the imported document's own numbers for a
document-local material — and `verify_scene_materials` checks, independently of the
voxel/scene path, that the scene's material table equals those records exactly.

Conductors: a HARP scene of this route models every conductor as PEC. A `pec` part is
exact. A part made of a finite conductor (copper, gold, ...) is refused unless the caller
passes `allow_pec_conductor_approximation=True`; the table then records the substitution
(`scene_representation: "pec_approximation"`) next to the unchanged catalogue record, so the
approximation is never silent.

Nothing here runs HARP; a lowered request is a scene description, not a solved or
validated result. numpy is needed (through `voxel`).
"""
from __future__ import annotations

import copy
from typing import Mapping, Sequence

from .. import materials
from . import drafts
from .harp_scene import LumpedPort, SceneError, harp_request
from .model import ModelError, check_shape

TABLE_SCHEMA = "metaclaw.scene-material-table/1"
LOWERING_SCHEMA = "metaclaw.geometry-scene-lowering/1"


class LoweringError(ValueError):
    """The draft cannot be lowered to a HARP scene request as asked."""


def _source_record(material_id: str, local: Mapping) -> tuple[str, dict]:
    """(origin, record) of a material: the catalogue record, or the document-local numbers."""
    if material_id in local:
        return "document", {k: v for k, v in local[material_id].items() if k != "origin"}
    try:
        return "catalogue", materials.catalogue_record(material_id)
    except materials.MaterialError as exc:
        raise LoweringError(str(exc)) from exc


def _scene_material(material_id: str, origin: str, record: Mapping) -> dict:
    """The HARP scene material record a dielectric part must carry, built from its source record."""
    if origin == "catalogue":
        if record["loss"]["kind"] == "perfect_conductor":
            raise LoweringError(f"{material_id} is the ideal conductor; it cannot be a dielectric")
        return {"id": material_id, "epsilon_r": record["epsilon_r"], "mu_r": record["mu_r"],
                "loss": copy.deepcopy(record["loss"])}
    loss = ({"kind": "conductivity", "sigma_s_m": record["conductivity_s_m"]}
            if record.get("conductivity_s_m") is not None
            else {"kind": "loss_tangent", "tan_delta": record.get("loss_tangent", 0.0)})
    return {"id": material_id, "epsilon_r": record["epsilon_r"], "mu_r": record.get("mu_r", 1.0), "loss": loss}


def material_table(draft: Mapping, *, allow_pec_conductor_approximation: bool = False) -> dict:
    """`metaclaw.scene-material-table/1`: one row per part with its source record and scene form.

    Pure (no kernel, no numpy). Refuses an empty draft, a role/material mismatch, and a finite
    conductor unless the PEC approximation is explicitly allowed.
    """
    parts = draft.get("parts") or []
    if not parts:
        raise LoweringError("the draft has no parts")
    local = draft.get("local_materials") or {}
    rows, scene_materials = [], {}
    for part in parts:
        problem = drafts.role_problem(part["role"], part["material"], local)
        if problem:
            raise LoweringError(f"{part['id']}: {problem}")
        origin, record = _source_record(part["material"], local)
        row = {"part_id": part["id"], "role": part["role"], "material_id": part["material"], "origin": origin,
               "record": record}
        if part["role"] == "dielectric":
            row["scene_representation"] = "dielectric_material"
            scene_materials[part["material"]] = _scene_material(part["material"], origin, record)
        elif part["material"] == "pec":
            row["scene_representation"] = "pec"
        elif allow_pec_conductor_approximation:
            row["scene_representation"] = "pec_approximation"
        else:
            raise LoweringError(
                f"{part['id']}: {part['material']} is a finite conductor but this HARP route models every "
                "conductor as PEC; use material pec or pass allow_pec_conductor_approximation=True to record "
                "the approximation")
        rows.append(row)
    return {"schema": TABLE_SCHEMA, "parts": rows, "scene_materials": list(scene_materials.values()),
            "pec_approximated_parts": [r["part_id"] for r in rows if r["scene_representation"] == "pec_approximation"]}


def verify_scene_materials(scene: Mapping, table: Mapping) -> list[str]:
    """Problems where the scene's material table differs from the per-part source records.

    Empty when the scene's materials are exactly the table's dielectric records (same ids,
    numbers and loss) and every dielectric box names a material of its own part.
    """
    problems = []
    expected = {m["id"]: m for m in table["scene_materials"]}
    actual = {m["id"]: m for m in scene.get("materials", [])}
    for ident in sorted(set(expected) | set(actual)):
        if ident not in actual:
            problems.append(f"material {ident} of a dielectric part is missing from the scene")
        elif ident not in expected:
            problems.append(f"the scene carries material {ident}, which no dielectric part uses")
        elif actual[ident] != expected[ident]:
            problems.append(f"scene material {ident} is {actual[ident]} but its source record gives {expected[ident]}")
    by_part = {r["part_id"]: r["material_id"] for r in table["parts"] if r["role"] == "dielectric"}
    for box in scene.get("dielectrics", []):
        owner = box["id"].rsplit("_", 1)[0]
        if by_part.get(owner) != box["material_id"]:
            problems.append(f"dielectric box {box['id']} names {box['material_id']}, not its part's material")
    return problems


def _check_draft_shapes(draft: Mapping) -> None:
    seen = set()
    for part in draft["parts"]:
        if part["id"] in seen:
            raise LoweringError(f"duplicate part id {part['id']!r}")
        seen.add(part["id"])
        try:
            check_shape(part["shape"], str(part["id"]))
        except ModelError as exc:
            raise LoweringError(str(exc)) from exc


def lower_draft(draft: Mapping, *, scene_id: str, frequencies_hz: Sequence[float], port: LumpedPort,
                cell_mm: float, out_dir=None, built=None, service=None,
                allow_pec_conductor_approximation: bool = False, conformal: bool = False,
                pad_cells: int = 8, pml_cells: int = 8, duration_ns: float = 2.0,
                chord_mm: float = 0.01, volume_tolerance: float = 0.05) -> dict:
    """Lower a checked draft to a HARP scene request (prepared, not started).

    `built` is a `BuiltGeometry` (or anything with `.parts` and `.meshes()`) of exactly this
    draft; without it the draft is built with `service` (default `GeometryService()`) into
    `out_dir`. Each part must keep cells on the grid and, for solid parts with a kernel volume,
    keep its voxel volume within `volume_tolerance` (relative) of that volume.
    """
    from .voxel import voxelize

    table = material_table(draft, allow_pec_conductor_approximation=allow_pec_conductor_approximation)
    _check_draft_shapes(draft)
    frequencies = [float(f) for f in frequencies_hz]
    if not frequencies or any(not (f > 0) for f in frequencies) or any(b <= a for a, b in zip(frequencies, frequencies[1:])):
        raise LoweringError("frequencies must be positive and strictly increasing")
    document = drafts.export(draft)
    if built is None:
        if out_dir is None:
            raise LoweringError("give out_dir for the kernel build, or an existing build")
        if service is None:
            from .service import GeometryService
            service = GeometryService()
        built = service.build(document, out_dir, chord_mm=chord_mm)
    records = list(built.parts)
    if [r["id"] for r in records] != [p["id"] for p in draft["parts"]]:
        raise LoweringError("the build's parts are not the draft's parts in draft order")
    for record, part in zip(records, draft["parts"]):
        if record.get("role") != part["role"] or record.get("material") != part["material"]:
            raise LoweringError(f"the build's part {part['id']} has another role or material than the draft")
    model = voxelize(records, built.meshes(), cell_mm=cell_mm, materials=document["materials"], conformal=conformal)
    report = model.report()
    for row in report:
        if row["cells"] == 0:
            raise LoweringError(f"part {row['id']} has no cells at {cell_mm:g} mm; use a smaller cell")
        error = row.get("volume_relative_error")
        if row["kind"] == "solid" and error is not None and abs(error) > volume_tolerance:
            raise LoweringError(f"part {row['id']} voxel volume differs from its kernel volume by "
                                f"{error:+.2%} (limit {volume_tolerance:.0%}); use a smaller cell")
    try:
        request = harp_request(model, scene_id=scene_id, name=str(draft.get("name", "model")),
                               frequencies_hz=frequencies, port=port, pad_cells=pad_cells, pml_cells=pml_cells,
                               duration_ns=duration_ns,
                               provenance={"source_schema": drafts.SCHEMA, "material_table_schema": TABLE_SCHEMA,
                                           "part_materials": {r["part_id"]: r["material_id"] for r in table["parts"]},
                                           "pec_approximated_parts": table["pec_approximated_parts"]})
    except SceneError as exc:
        raise LoweringError(str(exc)) from exc
    problems = verify_scene_materials(request["scene"], table)
    if problems:
        raise LoweringError("the lowered scene's materials differ from their source records: " + "; ".join(problems))
    return {"schema": LOWERING_SCHEMA, "status": "prepared_not_started", "request": request,
            "material_table": table, "voxel_report": report,
            "plane_shifts": model.plane_shifts, "physical_qualified": False,
            "limitations": ["Scene description only; HARP has not run and nothing is solved or validated.",
                            "Conductors are PEC in this HARP route; finite conductors appear only as recorded "
                            "pec_approximation rows."]}
