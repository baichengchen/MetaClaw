"""Hydra-R3D geometry on the shared USD BRep layer.

Builds the same sharp-wall air void and three-piece housing as `hydra_r3d_cad`, as one
`metaclaw_core.geometry.BrepModel`, so the HARP voxelizer, the web viewer and the checked
STEP writer all read one geometry source.

`hydra_r3d_cad` (CadQuery) is unchanged and remains the writer of the
`metaclaw.hydra-r3d-cad-export` package: that contract binds normalised OpenCASCADE STEP
bytes and a CadQuery version, which this path does not reproduce.  Nothing here launches a
solver or makes an electromagnetic, fabrication or measurement claim.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from metaclaw_core import geometry as g
from metaclaw_core.geometry import mesh_export

from .hydra_r3d import HydraR3DDesign, R3DBox, validate_hydra_r3d_construction

# z extents of the three housing pieces, as in hydra_r3d_cad.export_hydra_r3d_cad.
HOUSING_LAYERS_MM = (("housing_lower", 0.0, 13.16), ("housing_septum", 13.16, 15.16), ("housing_upper", 15.16, 28.32))


def _primitive(primitive: Any) -> dict:
    low, _ = primitive.bounds_mm
    if isinstance(primitive, R3DBox):
        return g.box(low, primitive.size_mm)
    return g.cylinder((low[0], primitive.center_mm[1], primitive.center_mm[2]), primitive.radius_mm,
                      primitive.length_mm, axis="x")


def hydra_r3d_brep_model(design: HydraR3DDesign) -> g.BrepModel:
    """Air void (dielectric, vacuum) and the three housing pieces (conductor) of one design."""
    if not isinstance(design, HydraR3DDesign):
        raise ValueError("a Hydra-R3D design is required")
    design.validate_integrity()
    construction = validate_hydra_r3d_construction(design)
    if construction.get("passed") is not True:
        raise ValueError(f"construction validation failed: {construction.get('blockers')}")
    if not design.boxes:
        raise ValueError("Hydra-R3D design has no air primitives")
    air = g.union(*[_primitive(item) for item in design.boxes])
    envelope = design.physical_spec["envelope"]
    x0, y0, _ = (float(v) for v in envelope["origin_mm"])
    sx, sy, _ = (float(v) for v in envelope["size_mm"])
    model = g.BrepModel(f"hydra_r3d_{design.artifact_id}"[:60])
    model.add_material("vacuum", epsilon_r=1.0, loss_tangent=0.0)
    model.add_part("air_void", air, role="dielectric", material="vacuum")
    for name, z0, z1 in HOUSING_LAYERS_MM:
        model.add_part(name, g.difference(g.box((x0, y0, z0), (sx, sy, z1 - z0)), air), role="conductor",
                       material="pec")
    return model


def export_hydra_r3d_brep(design: HydraR3DDesign, output_dir: str | Path, *, step: bool = True,
                          chord_mm: float = 0.02) -> g.BuiltGeometry:
    """Build the model; write USD, meshes, a manifest, `model.gltf` and (optionally) checked STEP files."""
    built = g.GeometryService().build(hydra_r3d_brep_model(design), output_dir, chord_mm=chord_mm, step=step)
    mesh_export.write_gltf(Path(output_dir) / "model.gltf", built.parts, built.meshes(), built.manifest["name"])
    return built
