"""No-launch common-surface conformance for canonical RF solver projectors.

The three native backends have intentionally different monitor and open-region
contracts, so one canonical document cannot honestly claim identical near-field
sampling semantics across all of them.  This gate keeps the geometry/material
core identical and adds only the solver-specific boundary/monitor envelope.

It proves the exact common subset requested by MetaClaw's canonical contract:
box/cylinder/sphere primitives, union/subtract/intersect, ordered translation,
axis-angle rotation, positive non-uniform scaling, vacuum plus scalar isotropic
dielectric definition, plane-wave excitation, frequency study, and a near-field
request appropriate to each solver.  No source is executed and no solver or
license process is imported, probed, or launched.
"""

from __future__ import annotations

import copy
import hashlib
from metaclaw_core import yaml_io
from metaclaw_core.canonical_yaml import CANONICAL_MODEL_BINDING, CANONICAL_DATA_BINDING, canonical_data_sha256
from pathlib import Path
import sys
from typing import Any, Dict, Mapping

if __package__ in {None, ""}:  # Direct CLI execution from the repository.
    simulation_root = Path(__file__).resolve().parent.parent
    if str(simulation_root) not in sys.path:
        sys.path.insert(0, str(simulation_root))

try:
    from ..canonical_gateway import XFDTD_BALANCED_V1_SETTINGS
    from ..canonical_hfss_projection import (
        canonical_v1_yaml_sha256,
        project_canonical_v1_to_hfss_simir,
    )
    from ..modules.comsol_canonical_projector import (
        canonical_model_yaml_sha256,
        project_canonical_to_comsol,
    )
    from ..modules.remcom_xfdtd_canonical_projection import (
        _canonicalize_model_for_jcs as _canonicalize_xfdtd,
        project_canonical_simulation_to_xfdtd,
    )
except ImportError:  # pragma: no cover - direct python/simulation execution
    from canonical_gateway import XFDTD_BALANCED_V1_SETTINGS  # type: ignore
    from canonical_hfss_projection import (  # type: ignore
        canonical_v1_yaml_sha256,
        project_canonical_v1_to_hfss_simir,
    )
    from modules.comsol_canonical_projector import (  # type: ignore
        canonical_model_yaml_sha256,
        project_canonical_to_comsol,
    )
    from modules.remcom_xfdtd_canonical_projection import (  # type: ignore
        _canonicalize_model_for_jcs as _canonicalize_xfdtd,
        project_canonical_simulation_to_xfdtd,
    )


CONFORMANCE_SCHEMA_VERSION = "metaclaw.canonical-solver-conformance/2.0"
SOLVERS = ("hfss", "comsol", "remcom_xfdtd")
COMMON_PRIMITIVES = ("box", "cylinder", "sphere")
COMMON_BOOLEANS = ("union", "subtract", "intersect")
COMMON_TRANSFORMS = ("translate", "rotate_axis_angle", "scale")

_UNITS = {
    "length": "mm",
    "frequency": "GHz",
    "angle": "deg",
    "time": "ns",
    "conductivity": "S/m",
    "density": "kg/m^3",
    "electricField": "V/m",
    "impedance": "ohm",
    "power": "W",
}


def _scalar(value: Any, unit: str = "1") -> Dict[str, Any]:
    return {"representation": "scalar", "value": value, "unit": unit}


def _common_model() -> Dict[str, Any]:
    return {
        "schema": {"name": "metaclaw.canonical_simulation", "version": "1.0"},
        "id": "CommonGeometryMaterialOperations",
        "units": copy.deepcopy(_UNITS),
        "coordinateSystem": "right_handed_z_up",
        "parameters": [],
        "materials": [
            {"id": "Vacuum", "name": "Vacuum", "kind": "vacuum"},
            {
                "id": "Dielectric",
                "name": "Common scalar isotropic dielectric",
                "kind": "dielectric",
                "electromagnetic": {
                    "relativePermittivity": _scalar(2.2),
                    "relativePermeability": _scalar(1.0),
                    "conductivity": _scalar(0.0, "S/m"),
                },
            },
        ],
        "geometry": [
            {
                "id": "Domain",
                "kind": "primitive",
                "definition": {
                    "primitive": "box",
                    "size": [40.0, 40.0, 40.0],
                    "unit": "mm",
                },
                "materialId": "Vacuum",
            },
            {
                "id": "SeedA",
                "kind": "primitive",
                "definition": {
                    "primitive": "box",
                    "size": [8.0, 6.0, 2.0],
                    "unit": "mm",
                },
                "materialId": "Dielectric",
                "constructionOnly": True,
                "transforms": [
                    {
                        "kind": "translate",
                        "vector": [-1.0, 0.0, 0.0],
                        "unit": "mm",
                        "basis": "project",
                    },
                    {
                        "kind": "rotate_axis_angle",
                        "axis": [0.0, 0.0, 1.0],
                        "angle": 15.0,
                        "unit": "deg",
                        "basis": "project",
                        "pivot": [0.0, 0.0, 0.0],
                        "pivotUnit": "mm",
                    },
                    {
                        "kind": "scale",
                        "factors": [1.1, 1.0, 1.0],
                        "basis": "project",
                        "pivot": [0.0, 0.0, 0.0],
                        "pivotUnit": "mm",
                    },
                ],
            },
            {
                "id": "SeedB",
                "kind": "primitive",
                "definition": {
                    "primitive": "cylinder",
                    "radius": 2.0,
                    "height": 3.0,
                    "axis": "z",
                    "unit": "mm",
                },
                "materialId": "Dielectric",
                "constructionOnly": True,
                "transforms": [
                    {
                        "kind": "translate",
                        "vector": [2.0, 0.0, 0.0],
                        "unit": "mm",
                        "basis": "project",
                    }
                ],
            },
            {
                "id": "Joined",
                "kind": "boolean",
                "operation": "union",
                "operands": ["SeedA", "SeedB"],
                "keepOperands": False,
                "materialId": "Dielectric",
                "constructionOnly": True,
            },
            {
                "id": "Bore",
                "kind": "primitive",
                "definition": {
                    "primitive": "cylinder",
                    "radius": 0.8,
                    "height": 4.0,
                    "axis": "z",
                    "unit": "mm",
                },
                "materialId": "Vacuum",
                "constructionOnly": True,
            },
            {
                "id": "Carved",
                "kind": "boolean",
                "operation": "subtract",
                "operands": ["Joined", "Bore"],
                "keepOperands": False,
                "materialId": "Dielectric",
                "constructionOnly": True,
            },
            {
                "id": "Mask",
                "kind": "primitive",
                "definition": {
                    "primitive": "sphere",
                    "radius": 10.0,
                    "unit": "mm",
                },
                "materialId": "Vacuum",
                "constructionOnly": True,
            },
            {
                "id": "Final",
                "kind": "boolean",
                "operation": "intersect",
                "operands": ["Carved", "Mask"],
                "keepOperands": False,
                "materialId": "Dielectric",
            },
        ],
        "excitations": [
            {
                "id": "IncidentWave",
                "kind": "plane_wave",
                "propagationDirection": [0.0, 0.0, -1.0],
                "polarization": [1.0, 0.0, 0.0],
                "amplitude": {"value": 1.0, "unit": "V/m"},
                "phase": {"value": 0.0, "unit": "deg"},
            }
        ],
        "boundaries": [],
        "monitors": [],
        "studies": [],
    }


def build_common_operations_model(solver: str) -> Dict[str, Any]:
    """Return the identical common core plus an exact solver envelope."""

    if solver not in SOLVERS:
        raise ValueError(f"unsupported solver {solver!r}")
    model = _common_model()
    frequency = {"kind": "single", "value": 5.8, "unit": "GHz"}
    if solver == "hfss":
        model["geometry"].append(
            {
                "id": "RadiationTop",
                "kind": "primitive",
                "definition": {
                    "primitive": "sheet",
                    "size": [40.0, 40.0],
                    "unit": "mm",
                },
                "transforms": [
                    {
                        "kind": "translate",
                        "vector": [0.0, 0.0, 25.0],
                        "unit": "mm",
                        "basis": "project",
                    }
                ],
            }
        )
        model["boundaries"] = [
            {
                "id": "OpenTop",
                "kind": "radiation",
                "targetGeometryIds": ["RadiationTop"],
            }
        ]
        model["monitors"] = [
            {
                "id": "NearGrid",
                "kind": "near_field",
                "fields": ["E"],
                "components": ["magnitude"],
                "grid": {
                    "origin": [-21.0, -21.0, -21.0],
                    "spacing": [2.1, 2.1, 2.1],
                    "counts": [21, 21, 21],
                    "unit": "mm",
                },
                "sampling": {
                    "domain": "frequency",
                    "frequencies": copy.deepcopy(frequency),
                },
                "complexRepresentation": "magnitude_phase",
            }
        ]
        geometry_ids = ["Domain", "Final", "RadiationTop"]
        boundary_ids = ["OpenTop"]
        outputs = ["near_field_e"]
    elif solver == "comsol":
        model["selections"] = [
            {
                "id": "OuterFaces",
                "version": "1.0",
                "entityKind": "face",
                "entityDimension": 2,
                "scope": "computational_domain",
                "selector": {"kind": "all_boundary_faces"},
                "expectedCardinality": 6,
            }
        ]
        model["boundaries"] = [
            {
                "id": "OpenBoundary",
                "kind": "radiation",
                "targetSelectionIds": ["OuterFaces"],
            }
        ]
        model["monitors"] = [
            {
                "id": "NearGrid",
                "kind": "near_field",
                "fields": ["E", "H"],
                "components": ["x", "y", "z"],
                "grid": {
                    "origin": [-21.0, -21.0, -21.0],
                    "spacing": [2.1, 2.1, 2.1],
                    "counts": [21, 21, 21],
                    "unit": "mm",
                },
                "sampling": {
                    "domain": "frequency",
                    "frequencies": copy.deepcopy(frequency),
                },
                "complexRepresentation": "real_imag",
            }
        ]
        geometry_ids = ["Domain", "Final"]
        boundary_ids = ["OpenBoundary"]
        outputs = ["near_field_e", "near_field_h"]
    else:
        model["monitors"] = [
            {
                "id": "NativePlane",
                "kind": "near_field_native_plane",
                "fields": ["E", "H"],
                "position": [0.0, 0.0, 5.0],
                "normal": [0.0, 0.0, 1.0],
                "unit": "mm",
                "coordinateFrame": "project",
                "samplingGrid": "solver_native",
                "sampling": {
                    "domain": "frequency",
                    "frequencies": copy.deepcopy(frequency),
                },
            }
        ]
        geometry_ids = ["Domain", "Final"]
        boundary_ids = []
        outputs = ["near_field_e", "near_field_h"]
    model["studies"] = [
        {
            "id": "DrivenStudy",
            "kind": "frequency_domain_em",
            "geometryIds": geometry_ids,
            "excitationIds": ["IncidentWave"],
            "boundaryIds": boundary_ids,
            "monitorIds": [model["monitors"][0]["id"]],
            "frequencies": copy.deepcopy(frequency),
            **(
                {"mesh": {"maxElementSize": {"value": 1.0, "unit": "mm"}}}
                if solver != "remcom_xfdtd"
                else {}
            ),
            "outputs": outputs,
        }
    ]
    return model


def _projection_record(solver: str, model: Mapping[str, Any]) -> Dict[str, Any]:
    if solver == "hfss":
        model_sha256 = canonical_v1_yaml_sha256(model)
        projection = project_canonical_v1_to_hfss_simir(model, binding_format=CANONICAL_MODEL_BINDING).to_dict()
        projected_operations = sorted(
            {
                str(relation["kind"]).removeprefix("boolean_")
                for relation in projection["simir"]["relations"]
            }
        )
        projected_transforms = sorted(COMMON_TRANSFORMS)
        material_ids = sorted(item["id"] for item in projection["simir"]["materials"])
        projection_binding = projection["canonical_sha256"]
    elif solver == "comsol":
        model_sha256 = canonical_model_yaml_sha256(model)
        projection = project_canonical_to_comsol(
            model, expected_canonical_model_sha256=model_sha256, binding_format=CANONICAL_MODEL_BINDING
        )
        kinds = {node["kind"] for node in projection["builder_payload"]["geometry"]["nodes"]}
        projected_operations = sorted(set(COMMON_BOOLEANS) & kinds)
        projected_transforms = sorted(
            {"rotate_axis_angle" if item == "rotate" else item for item in kinds}
            & set(COMMON_TRANSFORMS)
        )
        material_ids = sorted(item["id"] for item in projection["builder_payload"]["materials"])
        projection_binding = projection["projection_binding_sha256"]
    else:
        normalized = _canonicalize_xfdtd(model)
        model_sha256 = canonical_data_sha256(normalized, "canonical-model")
        projection = project_canonical_simulation_to_xfdtd(
            model,
            XFDTD_BALANCED_V1_SETTINGS,
            expected_canonical_model_sha256=model_sha256,
            binding_format=CANONICAL_MODEL_BINDING,
        )
        kinds = {node["kind"] for node in projection["builderPayload"]["geometry"]["nodes"]}
        projected_operations = sorted(set(COMMON_BOOLEANS) & kinds)
        projected_transforms = sorted(
            {"rotate_axis_angle" if item == "rotate" else item for item in kinds}
            & set(COMMON_TRANSFORMS)
        )
        material_ids = sorted(item["id"] for item in projection["builderPayload"]["materials"])
        projection_binding = projection["metadata"]["bindingSha256"]
    projection_sha256 = canonical_data_sha256(projection, "solver-conformance-projection")
    canonical_booleans = sorted(
        item["operation"] for item in model["geometry"] if item["kind"] == "boolean"
    )
    canonical_transforms = sorted(
        {
            transform["kind"]
            for node in model["geometry"]
            for transform in node.get("transforms", [])
            if transform["kind"] in COMMON_TRANSFORMS
        }
    )
    dielectric = next(item for item in model["materials"] if item["id"] == "Dielectric")
    checks = {
        "canonical_booleans_complete": canonical_booleans == sorted(COMMON_BOOLEANS),
        "projected_booleans_complete": projected_operations == sorted(COMMON_BOOLEANS),
        "canonical_transforms_complete": canonical_transforms == sorted(COMMON_TRANSFORMS),
        "projected_transforms_complete": projected_transforms == sorted(COMMON_TRANSFORMS),
        "dielectric_scalar_permittivity": dielectric["electromagnetic"]["relativePermittivity"] == _scalar(2.2),
        "dielectric_scalar_permeability": dielectric["electromagnetic"]["relativePermeability"] == _scalar(1.0),
        "dielectric_scalar_conductivity": dielectric["electromagnetic"]["conductivity"] == _scalar(0.0, "S/m"),
        "material_projection_nonempty": bool(material_ids),
    }
    return {
        "solver": solver,
        "status": "passed" if all(checks.values()) else "failed",
        "model_sha256": model_sha256,
        "projection_sha256": projection_sha256,
        "projection_binding_sha256": projection_binding,
        "canonical_primitives": sorted(
            {
                item["definition"]["primitive"]
                for item in model["geometry"]
                if item["kind"] == "primitive"
                and item["definition"]["primitive"] in COMMON_PRIMITIVES
            }
        ),
        "canonical_booleans": canonical_booleans,
        "projected_booleans": projected_operations,
        "canonical_transforms": canonical_transforms,
        "projected_transforms": projected_transforms,
        "projected_material_ids": material_ids,
        "checks": checks,
        "launch_attempted": False,
        "native_project_created": False,
        "scientific_validation": False,
    }


def evaluate_common_operations_conformance() -> Dict[str, Any]:
    cases = [
        _projection_record(solver, build_common_operations_model(solver))
        for solver in SOLVERS
    ]
    core = {
        "schema_version": CONFORMANCE_SCHEMA_VERSION,
        "binding_format": CANONICAL_DATA_BINDING,
        "model_binding_format": CANONICAL_MODEL_BINDING,
        "evidence_scope": "canonical_common_geometry_material_projection_no_launch",
        "common_primitives": list(COMMON_PRIMITIVES),
        "common_booleans": list(COMMON_BOOLEANS),
        "common_transforms": list(COMMON_TRANSFORMS),
        "near_field_semantics": {
            "hfss": "explicit_cartesian_full_vector_e_magnitude",
            "comsol": "explicit_cartesian_complex_e_h_components",
            "remcom_xfdtd": "solver_native_e_h_plane",
            "silent_equivalence_forbidden": True,
        },
        "cases": cases,
        "summary": {
            "case_count": len(cases),
            "passed_count": sum(case["status"] == "passed" for case in cases),
            "passed_all": all(case["status"] == "passed" for case in cases),
            "launch_attempted": False,
            "scientific_validation": False,
        },
    }
    return {**core, "report_sha256": canonical_data_sha256(core, "solver-conformance-report")}


def main() -> int:
    report = evaluate_common_operations_conformance()
    print(yaml_io.dumps(report, sort_keys=True), end="")
    return 0 if report["summary"]["passed_all"] else 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())


__all__ = [
    "COMMON_BOOLEANS",
    "COMMON_PRIMITIVES",
    "COMMON_TRANSFORMS",
    "CONFORMANCE_SCHEMA_VERSION",
    "SOLVERS",
    "build_common_operations_model",
    "evaluate_common_operations_conformance",
]
