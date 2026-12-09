"""MetaClaw's shared solid-geometry layer on NVIDIA USD BRep.

One declarative `BrepModel` (millimetres) feeds every consumer:

- `service.GeometryService` builds it with the USD BRep kernel (in another interpreter
  when this one cannot import `usd_brep`) into USD, a manifest and triangle meshes;
- `voxel` + `harp_scene` turn the meshes into a HARP scene and conformal cell data;
- `step` (through the service) writes one checked STEP file per part for HFSS;
- `mesh_export` writes glTF and viewer JSON for the web studios and STL for fabrication.

Importing this package needs only the standard library.  numpy is needed by the voxel
adapters, and `usd_brep`/`OCP` only inside the geometry interpreter.
"""
from .model import (BrepModel, ModelError, box, cylinder, difference, intersection, prism, rotate, sphere,
                    trace, translate, union, wire)
from .service import (BuiltGeometry, GeometryError, GeometryKernelUnavailable, GeometryService,
                      geometry_python)

__all__ = [
    "BrepModel", "ModelError", "box", "cylinder", "difference", "intersection", "prism", "rotate", "sphere",
    "trace", "translate", "union", "wire", "BuiltGeometry", "GeometryError", "GeometryKernelUnavailable",
    "GeometryService", "geometry_python",
]
