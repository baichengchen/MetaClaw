"""Hash-bound HFSS coupon campaign for Hydra-R3D v2.

The v2 assembly is intentionally not promoted from its analytic geometry seed.
This module decomposes it into twenty electromagnetic diagnostics that can be
solved and tuned before an assembled-model claim is attempted:

* six isolated-cavity frequency/self-detuning coupons;
* six resonator-pair signed-coupling coupons;
* six end-to-end external-Q coupons; and
* input/output four-port branch-map coupons.

Generation is pure and deterministic.  The emitted SimIR cases use driven
modal, one-mode, unrenormalized wave ports because that is the production HFSS
adapter route.  Cavity and pair cases additionally carry an explicit native
eigenmode evidence contract.  Nothing in this module launches AEDT, queries a
license, or treats synthetic data as solver evidence.
"""

from __future__ import annotations

from metaclaw_core import yaml_io
from .artifact_io import ENCODING, artifact_identity, plain_data

import csv
import hashlib
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .hydra_r3d import NODE_LABELS, canonical_sha256
from .hydra_r3d_v2 import HydraR3DV2Design, validate_hydra_r3d_v2_construction


CAMPAIGN_SCHEMA = "metaclaw.hydra-r3d-v2-coupon-campaign/1.1"
CASE_SCHEMA = "metaclaw.hydra-r3d-v2-coupon-case/1.1"
EVIDENCE_SCHEMA = "metaclaw.hydra-r3d-v2-coupon-evidence/1.1"
ANALYSIS_SCHEMA = "metaclaw.hydra-r3d-v2-coupon-analysis/1.1"
PARITY_SCHEMA = "metaclaw.hydra-r3d-v2-hfss-parity/1.1"
SIDECAR_POLE_SCHEMA = "metaclaw.hydra-r3d-v2-sidecar-pole-audit/1.1"

CREATED_AT = "2026-08-16T00:00:00Z"
VERIFICATION_BAND_HZ = (8.5e9, 11.8e9)
K_ABS_FLOOR = 5.0e-4
K_RELATIVE_LIMIT = 0.03
QE_RELATIVE_LIMIT = 0.05
FIT_RESIDUAL_LIMIT = 0.01
BRANCH_PHASE_RESIDUAL_LIMIT_DEG = 3.0
RECIPROCITY_RESIDUAL_LIMIT = 0.01
CAVITY_FREQUENCY_ABS_LIMIT_HZ = 5.0e6

RESONATOR_MODES = tuple(NODE_LABELS[1:-1])
PATH_FIRST = {"A": "Ax", "B": "Bx", "C": "Cx"}
PATH_SECOND = {"A": "Ay", "B": "By", "C": "Cy"}
MODE_TO_CAVITY = {
    "Ax": "air_a1_cavity",
    "Ay": "air_a2_cavity",
    "Bx": "air_b1_cavity",
    "By": "air_b2_cavity",
    "Cx": "air_c1_cavity",
    "Cy": "air_c2_cavity",
}


def _finite(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be a finite real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _wrap_phase(value: float) -> float:
    return math.atan2(math.sin(value), math.cos(value))


def _complex_pair(value: complex) -> list[float]:
    return [float(value.real), float(value.imag)]


def _as_complex(value: Any, label: str) -> complex:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise TypeError(f"{label} must be [real, imag]")
    result = complex(_finite(value[0], f"{label}[0]"), _finite(value[1], f"{label}[1]"))
    if not math.isfinite(result.real) or not math.isfinite(result.imag):
        raise ValueError(f"{label} must be finite")
    return result


def _design_bindings(design: HydraR3DV2Design) -> dict[str, str]:
    design.validate_integrity()
    construction = validate_hydra_r3d_v2_construction(design)
    if not construction["passed"]:
        raise ValueError(f"v2 construction is not coupon-admissible: {construction['blockers']}")
    return {
        "artifact_id": design.artifact_id,
        "design_integrity_sha256": design.integrity_sha256,
        "design_payload_sha256": canonical_sha256(design.to_dict()),
        "circuit_design_sha256": design.circuit_design_sha256,
        "circuit_matrix_sha256": canonical_sha256(
            [list(row) for row in design.circuit_matrix]
        ),
        "geometry_sha256": design.geometry_sha256,
        "construction_validation_sha256": construction["validation_sha256"],
    }


@dataclass(frozen=True)
class HydraR3DV2CouponCase:
    """One immutable-by-hash coupon definition and its deterministic SimIR."""

    coupon_id: str
    family: str
    targets: tuple[str, ...]
    definition: Mapping[str, Any]
    simir: Mapping[str, Any]
    design_bindings: Mapping[str, str]
    _creation_integrity_sha256: str = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.family not in {
            "isolated_cavity",
            "resonator_pair_signed_k",
            "external_q_end_to_end",
            "complex_branch_map",
        }:
            raise ValueError(f"unknown coupon family {self.family!r}")
        if not self.coupon_id or not self.targets:
            raise ValueError("coupon ID and targets must be nonempty")
        if self.definition.get("schema") != CASE_SCHEMA:
            raise ValueError("coupon definition schema mismatch")
        object.__setattr__(
            self,
            "_creation_integrity_sha256",
            canonical_sha256(self._integrity_payload()),
        )

    @property
    def definition_sha256(self) -> str:
        return canonical_sha256(dict(self.definition))

    @property
    def simir_sha256(self) -> str:
        return canonical_sha256(dict(self.simir))

    @property
    def evidence_bindings(self) -> dict[str, str]:
        return dict(self.design_bindings) | {
            "coupon_definition_sha256": self.definition_sha256,
            "coupon_simir_sha256": self.simir_sha256,
        }

    @property
    def integrity_sha256(self) -> str:
        return self._creation_integrity_sha256

    def _integrity_payload(self) -> dict[str, Any]:
        return {
            "coupon_id": self.coupon_id,
            "family": self.family,
            "targets": list(self.targets),
            "definition": dict(self.definition),
            "simir": dict(self.simir),
            "design_bindings": dict(self.design_bindings),
        }

    def validate_integrity(self) -> None:
        if canonical_sha256(self._integrity_payload()) != self._creation_integrity_sha256:
            raise ValueError(f"coupon {self.coupon_id} mutated after construction")

    def to_dict(self, *, include_simir: bool = True) -> dict[str, Any]:
        self.validate_integrity()
        result = {
            "schema": CASE_SCHEMA,
            "encoding": ENCODING,
            "coupon_id": self.coupon_id,
            "family": self.family,
            "targets": list(self.targets),
            "definition": dict(self.definition),
            "definition_sha256": self.definition_sha256,
            "simir_sha256": self.simir_sha256,
            "evidence_bindings": self.evidence_bindings,
            "case_integrity_sha256": self.integrity_sha256,
        }
        if include_simir:
            result["simir"] = dict(self.simir)
        return result


@dataclass(frozen=True)
class HydraR3DV2CouponCampaign:
    design_bindings: Mapping[str, str]
    cases: tuple[HydraR3DV2CouponCase, ...]
    promotion_gates: Mapping[str, Any]
    _creation_integrity_sha256: str = field(init=False, repr=False)

    def __post_init__(self) -> None:
        ids = [case.coupon_id for case in self.cases]
        if len(self.cases) != 20 or len(ids) != len(set(ids)):
            raise ValueError("Hydra-R3D v2 requires exactly twenty unique coupons")
        if any(dict(case.design_bindings) != dict(self.design_bindings) for case in self.cases):
            raise ValueError("all coupon cases must bind the same v2 design")
        object.__setattr__(
            self,
            "_creation_integrity_sha256",
            canonical_sha256(self._integrity_payload()),
        )

    def _integrity_payload(self) -> dict[str, Any]:
        return {
            "schema": CAMPAIGN_SCHEMA,
            "encoding": ENCODING,
            "design_bindings": dict(self.design_bindings),
            "cases": [case.to_dict(include_simir=False) for case in self.cases],
            "promotion_gates": dict(self.promotion_gates),
        }

    @property
    def campaign_sha256(self) -> str:
        return self._creation_integrity_sha256

    def validate_integrity(self) -> None:
        for case in self.cases:
            case.validate_integrity()
        if canonical_sha256(self._integrity_payload()) != self._creation_integrity_sha256:
            raise ValueError("coupon campaign mutated after construction")

    def case_by_id(self, coupon_id: str) -> HydraR3DV2CouponCase:
        self.validate_integrity()
        matches = [case for case in self.cases if case.coupon_id == coupon_id]
        if len(matches) != 1:
            raise KeyError(coupon_id)
        return matches[0]

    def to_dict(self, *, include_simir: bool = True) -> dict[str, Any]:
        self.validate_integrity()
        return {
            "schema": CAMPAIGN_SCHEMA,
            "encoding": ENCODING,
            "created_at": CREATED_AT,
            "design_bindings": dict(self.design_bindings),
            "campaign_sha256": self.campaign_sha256,
            "case_count": len(self.cases),
            "family_counts": {
                family: sum(case.family == family for case in self.cases)
                for family in (
                    "isolated_cavity",
                    "resonator_pair_signed_k",
                    "external_q_end_to_end",
                    "complex_branch_map",
                )
            },
            "promotion_gates": dict(self.promotion_gates),
            "cases": [case.to_dict(include_simir=include_simir) for case in self.cases],
            "claim_scope": (
                "coupon definitions and analyzers only; assembly electromagnetic "
                "performance remains unverified"
            ),
        }


def _box_record(
    primitive_id: str,
    role: str,
    center_mm: Sequence[float],
    size_mm: Sequence[float],
    *,
    source_primitive_id: str | None = None,
) -> dict[str, Any]:
    center = [_finite(value, f"{primitive_id}.center[{index}]") for index, value in enumerate(center_mm)]
    size = [_finite(value, f"{primitive_id}.size[{index}]") for index, value in enumerate(size_mm)]
    if len(center) != 3 or len(size) != 3 or any(value <= 0.0 for value in size):
        raise ValueError(f"invalid box record {primitive_id}")
    result = {"id": primitive_id, "role": role, "center_mm": center, "size_mm": size}
    if source_primitive_id:
        result["source_primitive_id"] = source_primitive_id
    return result


def _source_box_record(box: Any) -> dict[str, Any]:
    return _box_record(
        box.id,
        box.role,
        box.center_mm,
        box.size_mm,
        source_primitive_id=box.id,
    )


def _bounds_box(
    primitive_id: str, role: str, bounds: Sequence[float]
) -> dict[str, Any]:
    if len(bounds) != 6:
        raise ValueError("bounds must be x0,x1,y0,y1,z0,z1")
    x0, x1, y0, y1, z0, z1 = (_finite(value, primitive_id) for value in bounds)
    if not (x1 > x0 and y1 > y0 and z1 > z0):
        raise ValueError(f"invalid bounds for {primitive_id}")
    return _box_record(
        primitive_id,
        role,
        ((x0 + x1) / 2.0, (y0 + y1) / 2.0, (z0 + z1) / 2.0),
        (x1 - x0, y1 - y0, z1 - z0),
    )


def _port_record(
    port_id: str,
    x_mm: float,
    center_y_mm: float,
    center_z_mm: float,
    broad_mm: float,
    height_mm: float,
    outward_normal: str,
) -> dict[str, Any]:
    if outward_normal not in {"-x", "+x"}:
        raise ValueError("coupon ports must be normal to x")
    x = _finite(x_mm, f"{port_id}.x_mm")
    y = _finite(center_y_mm, f"{port_id}.center_y_mm")
    z = _finite(center_z_mm, f"{port_id}.center_z_mm")
    broad = _finite(broad_mm, f"{port_id}.broad_mm")
    height = _finite(height_mm, f"{port_id}.height_mm")
    return {
        "id": port_id,
        "x_mm": x,
        "center_yz_mm": [y, z],
        "size_yz_mm": [broad, height],
        "integration_line_mm": [
            [x, y, z - height / 2.0],
            [x, y, z + height / 2.0],
        ],
        "outward_normal": outward_normal,
        "mode": "TE10",
        "modes": 1,
        "characteristic_impedance": "Zpi",
        "renormalize": False,
    }


def _port_from_design(port: Any, port_id: str) -> dict[str, Any]:
    return {
        "id": port_id,
        "x_mm": float(port.x_mm),
        "center_yz_mm": [float(value) for value in port.center_yz_mm],
        "size_yz_mm": [float(value) for value in port.size_yz_mm],
        "integration_line_mm": [
            [float(value) for value in point] for point in port.integration_line_mm
        ],
        "outward_normal": port.outward_normal,
        "mode": "TE10",
        "modes": 1,
        "characteristic_impedance": "Zpi",
        "renormalize": False,
    }


def _weak_probe_geometry(
    cavity: Any, side: str, suffix: str
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    low, high = cavity.bounds_mm
    y0, y1 = float(low[1]), float(high[1])
    z0, z1 = float(low[2]), float(high[2])
    if side == "left":
        port_x = float(low[0]) - 12.0
        lead = _bounds_box(
            f"probe_{suffix}_lead",
            "weak_probe_reduced_height_lead",
            [port_x, float(low[0]) - 0.2, y0, y1, z0, z1],
        )
        iris = _bounds_box(
            f"probe_{suffix}_iris",
            "weak_probe_iris",
            [float(low[0]) - 0.4, float(low[0]) + 0.2, -0.5, 0.5, z0, z1],
        )
        normal = "-x"
    elif side == "right":
        port_x = float(high[0]) + 12.0
        lead = _bounds_box(
            f"probe_{suffix}_lead",
            "weak_probe_reduced_height_lead",
            [float(high[0]) + 0.2, port_x, y0, y1, z0, z1],
        )
        iris = _bounds_box(
            f"probe_{suffix}_iris",
            "weak_probe_iris",
            [float(high[0]) - 0.2, float(high[0]) + 0.4, -0.5, 0.5, z0, z1],
        )
        normal = "+x"
    else:
        raise ValueError("probe side must be left or right")
    port = _port_record(
        f"port_{suffix}",
        port_x,
        (y0 + y1) / 2.0,
        (z0 + z1) / 2.0,
        y1 - y0,
        z1 - z0,
        normal,
    )
    return [lead, iris], port


def _vacuum_material() -> dict[str, Any]:
    valid_range = {
        "frequency": {
            "start": {"value": 8.5, "unit": "GHz"},
            "stop": {"value": 11.8, "unit": "GHz"},
        }
    }
    return {
        "id": "vacuum",
        "name": "Vacuum",
        "domains": {
            "em": {
                "relative_permittivity": {
                    "kind": "constant",
                    "value": 1.0,
                    "unit": "1",
                    "valid_range": valid_range,
                },
                "relative_permeability": {
                    "kind": "constant",
                    "value": 1.0,
                    "unit": "1",
                    "valid_range": valid_range,
                },
                "conductivity": {
                    "kind": "constant",
                    "value": 0.0,
                    "unit": "S/m",
                    "valid_range": valid_range,
                },
                "loss_tangent": {
                    "kind": "constant",
                    "value": 0.0,
                    "unit": "1",
                    "valid_range": valid_range,
                },
            }
        },
        "provenance": [
            {
                "id": "coupon_vacuum_exact",
                "kind": "assumption",
                "label": "Ideal vacuum/PEC coupon calibration stage",
            }
        ],
        "backend_names": {"hfss": "vacuum"},
    }


def _sweep(name: str, start_hz: float, stop_hz: float, spacing_hz: float) -> dict[str, Any]:
    if not stop_hz > start_hz or spacing_hz <= 0.0:
        raise ValueError("invalid coupon sweep")
    intervals = int(round((stop_hz - start_hz) / spacing_hz))
    if abs(start_hz + intervals * spacing_hz - stop_hz) > 1.0:
        raise ValueError("coupon sweep spacing must divide its span")
    return {
        "name": name,
        "type": "linear_count",
        "sweep_type": "Discrete",
        "start": {"value": start_hz / 1.0e9, "unit": "GHz"},
        "stop": {"value": stop_hz / 1.0e9, "unit": "GHz"},
        "points": intervals + 1,
        "save_fields": False,
        "save_rad_fields": False,
    }


def _coupon_simir(
    *,
    coupon_id: str,
    family: str,
    title: str,
    boxes: Sequence[Mapping[str, Any]],
    ports: Sequence[Mapping[str, Any]],
    sweeps: Sequence[Mapping[str, Any]],
    definition_sha256: str,
    design_bindings: Mapping[str, str],
    evidence_contract: Mapping[str, Any],
    native_eigenmode_contract: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    if not boxes or not ports:
        raise ValueError("driven coupon SimIR requires boxes and ports")
    ids = [str(item["id"]) for item in boxes]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate geometry ID in {coupon_id}")

    frames: list[dict[str, Any]] = [
        {
            "id": "world",
            "parent": None,
            "transform": {
                "translation": [0.0, 0.0, 0.0],
                "rotation": {"kind": "euler_xyz", "value": [0.0, 0.0, 0.0]},
                "scale": [1.0, 1.0, 1.0],
            },
        }
    ]
    nodes: list[dict[str, Any]] = []
    for item in boxes:
        frame_id = f"frame_{item['id']}"
        frames.append(
            {
                "id": frame_id,
                "parent": "world",
                "transform": {
                    "translation": [float(value) for value in item["center_mm"]],
                    "rotation": {"kind": "euler_xyz", "value": [0.0, 0.0, 0.0]},
                    "scale": [1.0, 1.0, 1.0],
                },
            }
        )
        tags = ["hydra_r3d_v2_coupon", family, str(item["role"])]
        if item.get("source_primitive_id"):
            tags.append(f"source:{item['source_primitive_id']}")
        nodes.append(
            {
                "id": str(item["id"]),
                "kind": "fixture",
                "label": str(item["id"]),
                "semantic_tags": tags,
                "frame": frame_id,
                "geometry": {
                    "kind": "box",
                    "parameters": {"size": [float(value) for value in item["size_mm"]]},
                },
                "material_slots": [{"slot": "bulk", "material_id": "vacuum"}],
            }
        )

    excitations: list[dict[str, Any]] = []
    port_node_ids: list[str] = []
    for index, port in enumerate(ports, start=1):
        frame_id = f"frame_{port['id']}"
        node_id = f"sheet_{port['id']}"
        port_node_ids.append(node_id)
        frames.append(
            {
                "id": frame_id,
                "parent": "world",
                "transform": {
                    "translation": [
                        float(port["x_mm"]),
                        float(port["center_yz_mm"][0]),
                        float(port["center_yz_mm"][1]),
                    ],
                    "rotation": {"kind": "euler_xyz", "value": [0.0, 0.0, 0.0]},
                    "scale": [1.0, 1.0, 1.0],
                },
            }
        )
        nodes.append(
            {
                "id": node_id,
                "kind": "fixture",
                "label": node_id,
                "semantic_tags": [
                    "hydra_r3d_v2_coupon",
                    "exact_wave_port_sheet",
                    str(port["outward_normal"]),
                ],
                "frame": frame_id,
                "geometry": {
                    "kind": "plane",
                    "parameters": {
                        "orientation": "YZ",
                        "size": [float(value) for value in port["size_yz_mm"]],
                    },
                },
                "material_slots": [],
            }
        )
        excitations.append(
            {
                "id": f"wave_port_{index}",
                "kind": "wave_port",
                "frame": "world",
                "target_node": node_id,
                "frequency": {"value": 10.0, "unit": "GHz"},
                "waveform": {
                    "integration_line": {
                        "start": [float(value) for value in port["integration_line_mm"][0]],
                        "end": [float(value) for value in port["integration_line_mm"][1]],
                    },
                    "signal_node": ids[0],
                    "reference_node": ids[-1],
                    "impedance_ohm": 50.0,
                    "modes": 1,
                    "characteristic_impedance": "Zpi",
                    "renormalize": False,
                    "deembed_distance": {"value": 0.0, "unit": "mm"},
                    "create_pec_cap": False,
                },
            }
        )

    root_id = ids[0]
    relations = [
        {
            "id": f"union_{index:02d}_{node_id}",
            "kind": "boolean_union",
            "source": node_id,
            "target": root_id,
            "properties": {"keep_originals": False},
        }
        for index, node_id in enumerate(ids[1:], start=1)
    ]
    outputs = [
        {
            "kind": "s_parameters",
            "target": f"network_{str(sweep['name']).lower()}",
            "format": "touchstone",
            "properties": {"sweep": str(sweep["name"])},
        }
        for sweep in sweeps
    ]
    local_refinements = [
        {
            "id": "coupon_global_air",
            "target": root_id,
            "max_length": {"value": 2.0, "unit": "mm"},
            "maximum_elements": None,
            "inside_selection": True,
        }
    ]
    for index, item in enumerate(boxes):
        role = str(item["role"])
        if any(token in role for token in ("iris", "sidecar", "slot", "junction", "match")):
            local_refinements.append(
                {
                    "id": f"coupon_feature_{index:02d}",
                    "target": str(item["id"]),
                    "max_length": {
                        "value": 0.15 if any(token in role for token in ("sidecar", "slot")) else 0.20,
                        "unit": "mm",
                    },
                    "maximum_elements": None,
                    "inside_selection": True,
                    "requires_pre_union_named_selection": True,
                }
            )

    admission = {
        "state": "diagnostic_only",
        "stage": "coupon_calibration",
        "coupon_model_launch_admitted": True,
        "runtime_launch_admitted": "deferred_to_attempt_specific_runtime_and_license_gates",
        "hfss_launch_admitted": True,
        "admission_scope": f"coupon:{coupon_id}",
        "assembly_scientific_promotion_admitted": False,
        "diagnostic_execution_requirements": [
            "validated hash-bound SimIR and case-local runtime snapshot",
            "attempt-specific supported AEDT transport and positive license gates",
            "native geometry/material/PEC/port/mesh/setup readbacks",
            "immutable pre-solve native project checkpoint",
            "solver-native artifact hashes and semantic evidence analysis",
        ],
        "assembly_promotion_blockers": [
            "all twenty production coupon cases have not passed",
            "assembled ideal-PEC response and mesh convergence have not passed",
            "finite-conductivity, seams, tolerances, and measurement remain separate gates",
        ],
    }
    metadata: dict[str, Any] = {
        "id": coupon_id,
        "created_at": CREATED_AT,
        "title": title,
        "description": (
            "Hydra-R3D v2 diagnostic coupon; passing this case cannot promote the assembly."
        ),
        "version": "1.0.0",
        "intent": {
            "task_type": "custom",
            "summary": f"Calibrate Hydra-R3D v2 {family} electromagnetic behavior.",
            "audience": "engineer",
            "metrics": ["solver-native poles", "complex S parameters", "fit residual"],
        },
        "source_refs": [
            {
                "id": "hydra_v2_coupon_generator",
                "kind": "generated",
                "label": "MetaClaw deterministic Hydra-R3D v2 coupon campaign",
            }
        ],
        "bindings": dict(design_bindings)
        | {"coupon_definition_sha256": definition_sha256},
        "execution_admission": admission,
        "evidence_contract": dict(evidence_contract),
    }
    if native_eigenmode_contract is not None:
        metadata["alternate_native_eigenmode_contract"] = dict(native_eigenmode_contract)

    return {
        "schema": {"name": "metaclaw.simir", "version": "0.1"},
        "metadata": metadata,
        "units": {
            "length": "mm",
            "frequency": "GHz",
            "time": "ns",
            "temperature": "K",
            "angle": "deg",
            "coordinate_system": "right_handed_z_up",
        },
        "parameters": [],
        "frames": frames,
        "materials": [_vacuum_material()],
        "nodes": nodes,
        "relations": relations,
        "excitations": excitations,
        "sensors": [],
        "boundaries": [
            {
                "id": f"pec_{coupon_id}",
                "kind": "pec",
                "target": root_id,
                "properties": {
                    "selection": "exterior_faces_except_ports",
                    "exclude_nodes": port_node_ids,
                },
            }
        ],
        "studies": [
            {
                "id": f"study_{coupon_id}",
                "kind": "fem_frequency_domain",
                "target_nodes": [root_id],
                "frequency": {"value": 10.0, "unit": "GHz"},
                "sweeps": [dict(item) for item in sweeps],
                "mesh": {
                    "resolution": "adaptive",
                    "local_refinements": local_refinements,
                },
                "solver_hints": {
                    "hfss_solution_type": "DrivenModal",
                    "evidence_policy": {
                        "max_delta_s": 0.005,
                        "minimum_passes": 2,
                        "minimum_converged_passes": 2,
                        "maximum_passes": 12,
                        "percent_refinement": 20.0,
                        "basis_order": 1,
                        "all_sweeps_discrete": True,
                        "final_sweep_type": "Discrete",
                        "maximum_elements": None,
                        "native_readback_required": True,
                        "diagnostic_only": True,
                    },
                },
                "outputs": outputs,
            }
        ],
        "adapter_policy": {
            "preferred_targets": ["hfss"],
            "accuracy_mode": "engineering",
            "max_runtime_s": 7200.0,
            "max_memory_gb": 32.0,
            "require_loss_report": True,
            "allow_surrogates": False,
        },
    }


def _make_case(
    *,
    coupon_id: str,
    family: str,
    targets: Sequence[str],
    boxes: Sequence[Mapping[str, Any]],
    ports: Sequence[Mapping[str, Any]],
    sweeps: Sequence[Mapping[str, Any]],
    source_geometry_ids: Sequence[str],
    target_contract: Mapping[str, Any],
    evidence_contract: Mapping[str, Any],
    promotion_gates: Mapping[str, Any],
    design_bindings: Mapping[str, str],
    native_eigenmode_contract: Mapping[str, Any] | None = None,
) -> HydraR3DV2CouponCase:
    definition: dict[str, Any] = {
        "schema": CASE_SCHEMA,
        "encoding": ENCODING,
        "coupon_id": coupon_id,
        "family": family,
        "targets": list(targets),
        "source_geometry_ids": list(source_geometry_ids),
        "geometry": {
            "boxes": [dict(item) for item in boxes],
            "ports": [dict(item) for item in ports],
            "interior_material": "vacuum",
            "exterior_nonport_faces": "PEC",
        },
        "target_contract": dict(target_contract),
        "evidence_contract": dict(evidence_contract),
        "promotion_gates": dict(promotion_gates),
        "execution_stage": {
            "stage": "coupon_calibration",
            "diagnostic_model_launch_admitted": True,
            "runtime_admission_deferred": True,
            "assembly_scientific_promotion_admitted": False,
        },
    }
    if native_eigenmode_contract is not None:
        definition["native_eigenmode_contract"] = dict(native_eigenmode_contract)
    definition_sha = canonical_sha256(definition)
    simir = _coupon_simir(
        coupon_id=coupon_id,
        family=family,
        title=f"Hydra-R3D v2 {coupon_id}",
        boxes=boxes,
        ports=ports,
        sweeps=sweeps,
        definition_sha256=definition_sha,
        design_bindings=design_bindings,
        evidence_contract=evidence_contract,
        native_eigenmode_contract=native_eigenmode_contract,
    )
    return HydraR3DV2CouponCase(
        coupon_id=coupon_id,
        family=family,
        targets=tuple(targets),
        definition=definition,
        simir=simir,
        design_bindings=dict(design_bindings),
    )


def _cavity_record_by_mode(design: HydraR3DV2Design) -> dict[str, Mapping[str, Any]]:
    records = design.physical_spec.get("cavities")
    if not isinstance(records, (list, tuple)):
        records = design.physical_spec.get("mode_contract", {}).get("cavities")
    if not isinstance(records, (list, tuple)):
        raise ValueError("v2 design lacks cavity records")
    result = {str(item["mode"]): item for item in records}
    if set(result) != set(RESONATOR_MODES):
        raise ValueError("v2 design must contain exactly six named cavity records")
    return result


def _pair_probe_sides(edge: Sequence[str]) -> tuple[str, str]:
    left, right = edge
    same_path = left[0] == right[0] and {left[-1], right[-1]} == {"x", "y"}
    return ("left", "right") if same_path else ("left", "left")


def generate_hydra_r3d_v2_coupon_campaign(
    design: HydraR3DV2Design,
) -> HydraR3DV2CouponCampaign:
    """Return all twenty hash-bound diagnostic coupon cases.

    The function consumes the design dynamically.  A geometry change therefore
    changes every case binding and campaign hash without a hard-coded revision
    table.
    """

    bindings = _design_bindings(design)
    boxes_by_id = {item.id: item for item in design.boxes}
    cavity_records = _cavity_record_by_mode(design)
    coupling_bindings = [dict(item) for item in design.coupling_bindings]
    k_bindings = [item for item in coupling_bindings if item.get("target_kind") == "resonator_coupling"]
    qe_bindings = [item for item in coupling_bindings if item.get("target_kind") == "external_quality_factor"]
    if len(k_bindings) != 6 or len(qe_bindings) != 6:
        raise ValueError("v2 design requires six signed-k and six external-Q bindings")
    if any(feature not in boxes_by_id for item in coupling_bindings for feature in item.get("feature_ids", [item.get("feature_id")])):
        raise ValueError("a coupling binding references missing v2 geometry")

    common_gates = {
        "fit_complex_residual_max": FIT_RESIDUAL_LIMIT,
        "unmodeled_in_band_poles_max": 0,
        "finite_solver_native_data_required": True,
        "synthetic_evidence_promotable": False,
    }
    cases: list[HydraR3DV2CouponCase] = []

    for mode in RESONATOR_MODES:
        record = cavity_records[mode]
        cavity = boxes_by_id[str(record["physical_id"])]
        left_geometry, left_port = _weak_probe_geometry(cavity, "left", f"{mode.lower()}_left")
        right_geometry, right_port = _weak_probe_geometry(cavity, "right", f"{mode.lower()}_right")
        coupon_boxes = left_geometry + [_source_box_record(cavity)] + right_geometry
        target_frequency = float(record["target_frequency_hz"])
        fine_start = round((target_frequency - 100.0e6) / 0.25e6) * 0.25e6
        fine_stop = fine_start + 200.0e6
        sweeps = [
            _sweep("CouponWide", *VERIFICATION_BAND_HZ, 5.0e6),
            _sweep("CouponPole", fine_start, fine_stop, 0.25e6),
        ]
        eigenmode_contract = {
            "solver": "HFSS",
            "native_solution_type": "Eigenmode",
            "minimum_requested_modes": 4,
            "search_band_hz": list(VERIFICATION_BAND_HZ),
            "required_export": "solver_native_eigenmode_csv",
            "required_columns": ["Mode", "Frequency"],
            "field_storage_required": False,
            "adapter_status": "requires_explicit_native_eigenmode_runner_extension",
            "driven_touchstone_fallback": True,
        }
        evidence_contract = {
            "accepted_routes": ["hfss_eigenmode_csv", "hfss_touchstone_with_pole_fit"],
            "expected_in_band_poles": 1,
            "target_mode": "TE101",
            "wide_band_coverage_hz": list(VERIFICATION_BAND_HZ),
            "fit_complex_residual_max": FIT_RESIDUAL_LIMIT,
            "unmodeled_in_band_poles_max": 0,
        }
        cases.append(
            _make_case(
                coupon_id=f"coupon_cavity_{mode.lower()}",
                family="isolated_cavity",
                targets=[mode],
                boxes=coupon_boxes,
                ports=[left_port, right_port],
                sweeps=sweeps,
                source_geometry_ids=[cavity.id],
                target_contract={
                    "mode": mode,
                    "physical_id": cavity.id,
                    "target_frequency_hz": target_frequency,
                    "f0_hz": float(design.circuit_spec["f0_hz"]),
                    "target_normalized_self_detuning": float(record["normalized_detuning_omega"]),
                    "fractional_bandwidth": float(design.circuit_spec["fractional_bandwidth"]),
                    "frequency_abs_error_hz_max": CAVITY_FREQUENCY_ABS_LIMIT_HZ,
                    "frequency_mapping": "Omega=(f/f0-f0/f)/FBW",
                },
                evidence_contract=evidence_contract,
                promotion_gates=common_gates
                | {"frequency_abs_error_hz_max": CAVITY_FREQUENCY_ABS_LIMIT_HZ},
                design_bindings=bindings,
                native_eigenmode_contract=eigenmode_contract,
            )
        )

    for item in k_bindings:
        edge = tuple(str(value) for value in item["circuit_edge"])
        if len(edge) != 2 or any(mode not in RESONATOR_MODES for mode in edge):
            raise ValueError(f"invalid pair edge {edge}")
        first_cavity = boxes_by_id[MODE_TO_CAVITY[edge[0]]]
        second_cavity = boxes_by_id[MODE_TO_CAVITY[edge[1]]]
        first_side, second_side = _pair_probe_sides(edge)
        first_probe_boxes, first_port = _weak_probe_geometry(
            first_cavity, first_side, f"{edge[0].lower()}_pair"
        )
        second_probe_boxes, second_port = _weak_probe_geometry(
            second_cavity, second_side, f"{edge[1].lower()}_pair"
        )
        feature_ids = [str(value) for value in item.get("feature_ids", [item["feature_id"]])]
        source_ids = [first_cavity.id, second_cavity.id, *feature_ids]
        coupon_boxes = (
            first_probe_boxes
            + [_source_box_record(first_cavity), _source_box_record(second_cavity)]
            + [_source_box_record(boxes_by_id[feature]) for feature in feature_ids]
            + second_probe_boxes
        )
        target_k = float(item["physical_bandpass_k_seed"])
        tolerance = max(K_ABS_FLOOR, K_RELATIVE_LIMIT * abs(target_k))
        sidecar = "sidecar" in str(item.get("feature_kind", ""))
        eigenmode_contract = {
            "solver": "HFSS",
            "native_solution_type": "Eigenmode",
            "minimum_requested_modes": 6 if sidecar else 4,
            "search_band_hz": list(VERIFICATION_BAND_HZ),
            "save_fields": True,
            "required_exports": ["solver_native_eigenmode_csv", "complex_Ez_parity_probes_yaml"],
            "canonical_probe_component": "Ez",
            "canonical_probe_points_mm": {
                edge[0]: [float(value) for value in first_cavity.center_mm],
                edge[1]: [float(value) for value in second_cavity.center_mm],
            },
            "coupling_sign_rule": "sign(k)=-sign(lower_mode_probe_v/probe_u)",
            "adapter_status": "requires_explicit_native_eigenmode_runner_extension",
            "driven_touchstone_fallback": True,
        }
        evidence_contract = {
            "accepted_routes": ["hfss_eigenmode_csv_plus_parity", "hfss_touchstone_pole_fit_plus_parity"],
            "expected_intended_in_band_poles": 2,
            "parity_schema": PARITY_SCHEMA,
            "lower_and_upper_parity_must_be_opposite": True,
            "parity_phase_residual_deg_max": BRANCH_PHASE_RESIDUAL_LIMIT_DEG,
            "fit_complex_residual_max": FIT_RESIDUAL_LIMIT,
            "unmodeled_in_band_poles_max": 0,
            "sidecar_loaded_pole_audit_required": sidecar,
        }
        if sidecar:
            evidence_contract["sidecar_pole_audit_schema"] = SIDECAR_POLE_SCHEMA
        cases.append(
            _make_case(
                coupon_id=str(item["calibration_coupon_id"]),
                family="resonator_pair_signed_k",
                targets=edge,
                boxes=coupon_boxes,
                ports=[first_port, second_port],
                sweeps=[_sweep("CouponWide", *VERIFICATION_BAND_HZ, 2.5e6)],
                source_geometry_ids=source_ids,
                target_contract={
                    "circuit_edge": list(edge),
                    "normalized_matrix_value": float(item["normalized_matrix_value"]),
                    "target_signed_physical_k": target_k,
                    "f0_hz": float(design.circuit_spec["f0_hz"]),
                    "fractional_bandwidth": float(design.circuit_spec["fractional_bandwidth"]),
                    "target_abs_physical_k": abs(target_k),
                    "abs_k_error_max": tolerance,
                    "abs_k_error_rule": "max(0.0005, 0.03*abs(target_k))",
                    "uncoupled_frequency_sources": [
                        f"coupon_cavity_{edge[0].lower()}",
                        f"coupon_cavity_{edge[1].lower()}",
                    ],
                    "sidecar_pair": sidecar,
                },
                evidence_contract=evidence_contract,
                promotion_gates=common_gates
                | {
                    "abs_k_error_max": tolerance,
                    "cycle_parity_and_diagonal_gauge_required": True,
                },
                design_bindings=bindings,
                native_eigenmode_contract=eigenmode_contract,
            )
        )

    for item in qe_bindings:
        edge = tuple(str(value) for value in item["circuit_edge"])
        terminal = "S" if "S" in edge else "L" if "L" in edge else None
        if terminal is None:
            raise ValueError(f"invalid external-Q edge {edge}")
        mode = edge[1] if edge[0] == terminal else edge[0]
        cavity = boxes_by_id[MODE_TO_CAVITY[mode]]
        feature_ids = [str(value) for value in item.get("feature_ids", [item["feature_id"]])]
        source_ids = [*feature_ids, cavity.id]
        unique_source_ids = list(dict.fromkeys(source_ids))
        coupon_boxes = [_source_box_record(boxes_by_id[value]) for value in unique_source_ids]
        if terminal == "S":
            port = _port_from_design(design.ports[0], "port_common")
        else:
            port = _port_from_design(design.ports[1], "port_common")
        target_frequency = float(cavity_records[mode]["target_frequency_hz"])
        fine_start = round((target_frequency - 75.0e6) / 0.25e6) * 0.25e6
        fine_stop = fine_start + 150.0e6
        evidence_contract = {
            "accepted_route": "hfss_unrenormalized_s1p",
            "required_artifact_roles": ["wide", "fit"],
            "wide_band_coverage_hz": list(VERIFICATION_BAND_HZ),
            "q_extraction": "lossless_one_port_group_delay_cross_checked_to_rational_fit",
            "junction_matching_lane_required": True,
            "fit_complex_residual_max": FIT_RESIDUAL_LIMIT,
            "unmodeled_in_band_poles_max": 0,
        }
        cases.append(
            _make_case(
                coupon_id=str(item["calibration_coupon_id"]),
                family="external_q_end_to_end",
                targets=edge,
                boxes=coupon_boxes,
                ports=[port],
                sweeps=[
                    _sweep("CouponWide", *VERIFICATION_BAND_HZ, 5.0e6),
                    _sweep("CouponPole", fine_start, fine_stop, 0.25e6),
                ],
                source_geometry_ids=unique_source_ids,
                target_contract={
                    "circuit_edge": list(edge),
                    "resonator_mode": mode,
                    "terminal": terminal,
                    "target_qe": float(item["target_qe_seed"]),
                    "normalized_matrix_value": float(item["normalized_matrix_value"]),
                    "relative_qe_error_max": QE_RELATIVE_LIMIT,
                    "target_resonance_frequency_hz": target_frequency,
                    "includes_complete_junction_match_lane_and_iris": True,
                },
                evidence_contract=evidence_contract,
                promotion_gates=common_gates
                | {"relative_qe_error_max": QE_RELATIVE_LIMIT},
                design_bindings=bindings,
            )
        )

    for side in ("input", "output"):
        if side == "input":
            source_ids = [
                "air_input_lead",
                "air_input_match",
                "air_a_divider_lane",
                "air_b_divider_lane",
                "air_c_divider_lane",
            ]
            common_port = _port_from_design(design.ports[0], "port_common")
            branch_ports = []
            for path in ("A", "B", "C"):
                lane = boxes_by_id[f"air_{path.lower()}_divider_lane"]
                low, high = lane.bounds_mm
                branch_ports.append(
                    _port_record(
                        f"port_branch_{path.lower()}",
                        float(high[0]),
                        float(lane.center_mm[1]),
                        float(lane.center_mm[2]),
                        float(lane.size_mm[1]),
                        float(lane.size_mm[2]),
                        "+x",
                    )
                )
            target_edges = [["S", PATH_FIRST[path]] for path in ("A", "B", "C")]
        else:
            source_ids = [
                "air_a_combiner_lane",
                "air_b_combiner_lane",
                "air_c_combiner_lane",
                "air_output_match",
                "air_output_lead",
            ]
            common_port = _port_from_design(design.ports[1], "port_common")
            branch_ports = []
            for path in ("A", "B", "C"):
                lane = boxes_by_id[f"air_{path.lower()}_combiner_lane"]
                low, high = lane.bounds_mm
                branch_ports.append(
                    _port_record(
                        f"port_branch_{path.lower()}",
                        float(low[0]),
                        float(lane.center_mm[1]),
                        float(lane.center_mm[2]),
                        float(lane.size_mm[1]),
                        float(lane.size_mm[2]),
                        "-x",
                    )
                )
            target_edges = [[PATH_SECOND[path], "L"] for path in ("A", "B", "C")]
        evidence_contract = {
            "accepted_route": "hfss_unrenormalized_s4p",
            "port_order": ["common", "A", "B", "C"],
            "branch_extraction": "S(branch,common)",
            "reference_planes": "deembedded_to_declared_junction_planes",
            "reciprocity_complex_residual_max": RECIPROCITY_RESIDUAL_LIMIT,
            "fit_complex_residual_max": FIT_RESIDUAL_LIMIT,
            "unmodeled_in_band_poles_max": 0,
            "campaign_gauge_compatibility_required": True,
            "maximum_branch_phase_residual_deg": BRANCH_PHASE_RESIDUAL_LIMIT_DEG,
        }
        cases.append(
            _make_case(
                coupon_id=f"coupon_branch_{side}",
                family="complex_branch_map",
                targets=[side],
                boxes=[_source_box_record(boxes_by_id[value]) for value in source_ids],
                ports=[common_port, *branch_ports],
                sweeps=[_sweep("CouponWide", *VERIFICATION_BAND_HZ, 5.0e6)],
                source_geometry_ids=source_ids,
                target_contract={
                    "side": side,
                    "target_circuit_edges": target_edges,
                    "reference_frequency_hz": float(design.circuit_spec["f0_hz"]),
                    "complex_branch_map_required": True,
                    "gauge_compatibility_evaluated_with_signed_pair_campaign": True,
                },
                evidence_contract=evidence_contract,
                promotion_gates=common_gates
                | {
                    "reciprocity_complex_residual_max": RECIPROCITY_RESIDUAL_LIMIT,
                    "maximum_branch_phase_residual_deg": BRANCH_PHASE_RESIDUAL_LIMIT_DEG,
                },
                design_bindings=bindings,
            )
        )

    promotion_gates = {
        "schema": "metaclaw.hydra-r3d-v2-coupon-promotion-gates/1.1",
        "encoding": ENCODING,
        "required_case_count": 20,
        "required_family_counts": {
            "isolated_cavity": 6,
            "resonator_pair_signed_k": 6,
            "external_q_end_to_end": 6,
            "complex_branch_map": 2,
        },
        "signed_k_abs_error_rule": "max(0.0005, 0.03*abs(target_k))",
        "external_q_relative_error_max": QE_RELATIVE_LIMIT,
        "fit_complex_residual_max": FIT_RESIDUAL_LIMIT,
        "unmodeled_in_band_poles_max": 0,
        "pair_cycle_parity_required": True,
        "input_output_branch_maps_gauge_compatible": True,
        "synthetic_evidence_promotable": False,
        "coupon_pass_promotes_assembly": False,
    }
    return HydraR3DV2CouponCampaign(
        design_bindings=bindings,
        cases=tuple(cases),
        promotion_gates=promotion_gates,
    )


class CouponEvidenceError(ValueError):
    """Raised when evidence is malformed, stale, ambiguous, or unbound."""


@dataclass(frozen=True)
class TouchstoneData:
    path: Path
    sha256: str
    n_ports: int
    frequency_hz: np.ndarray
    s: np.ndarray
    data_format: str
    reference_ohm: float
    option_line: str


def parse_solver_touchstone(path: str | Path) -> TouchstoneData:
    """Parse strict Touchstone v1 S-parameter data for arbitrary port count.

    HFSS commonly wraps four-port rows over continuation lines.  Numeric tokens
    are therefore consumed as complete ``1 + 2*N*N`` records rather than one
    physical line at a time.  Touchstone 2 keyword files are deliberately
    refused until their reference-impedance semantics are separately covered.
    """

    source = Path(path)
    if not source.is_absolute() or not source.is_file() or source.is_symlink():
        raise CouponEvidenceError("Touchstone artifact must be an absolute regular non-symlink file")
    match = re.search(r"\.s([1-9][0-9]*)p$", source.name, flags=re.IGNORECASE)
    if not match:
        raise CouponEvidenceError("Touchstone extension must encode a positive port count")
    n_ports = int(match.group(1))
    option_line = ""
    numeric_tokens: list[float] = []
    for line_number, raw in enumerate(source.read_text(encoding="utf-8-sig").splitlines(), start=1):
        line = raw.split("!", 1)[0].strip()
        if not line:
            continue
        if line.startswith("["):
            raise CouponEvidenceError("Touchstone 2 keyword syntax is not admitted")
        if line.startswith("#"):
            if option_line:
                raise CouponEvidenceError("Touchstone must contain exactly one option line")
            option_line = line
            continue
        if not option_line:
            raise CouponEvidenceError("Touchstone option line must precede numeric data")
        try:
            values = [float(token) for token in line.replace(",", " ").split()]
        except ValueError as exc:
            raise CouponEvidenceError(
                f"Touchstone line {line_number} contains nonnumeric data"
            ) from exc
        if not values or not all(math.isfinite(value) for value in values):
            raise CouponEvidenceError(f"Touchstone line {line_number} is empty or nonfinite")
        numeric_tokens.extend(values)
    if not option_line:
        raise CouponEvidenceError("Touchstone option line is required")
    fields = option_line[1:].upper().split()
    if len(fields) < 3 or fields[1] != "S":
        raise CouponEvidenceError("Touchstone must contain S-parameters")
    unit = fields[0]
    multipliers = {"HZ": 1.0, "KHZ": 1.0e3, "MHZ": 1.0e6, "GHZ": 1.0e9}
    if unit not in multipliers:
        raise CouponEvidenceError(f"unsupported Touchstone frequency unit {unit!r}")
    data_format = fields[2]
    if data_format not in {"RI", "MA", "DB"}:
        raise CouponEvidenceError(f"unsupported Touchstone data format {data_format!r}")
    reference_ohm = 50.0
    if "R" in fields:
        index = fields.index("R")
        if index + 1 >= len(fields):
            raise CouponEvidenceError("Touchstone R option lacks an impedance")
        try:
            reference_ohm = float(fields[index + 1])
        except ValueError as exc:
            raise CouponEvidenceError("Touchstone reference impedance is nonnumeric") from exc
    if not math.isfinite(reference_ohm) or reference_ohm <= 0.0:
        raise CouponEvidenceError("Touchstone reference impedance must be positive and finite")

    record_width = 1 + 2 * n_ports * n_ports
    if not numeric_tokens or len(numeric_tokens) % record_width:
        raise CouponEvidenceError(
            f"Touchstone numeric token count is not divisible by {record_width}"
        )
    rows = len(numeric_tokens) // record_width
    frequency = np.empty(rows, dtype=float)
    matrices = np.empty((rows, n_ports, n_ports), dtype=complex)
    for row in range(rows):
        record = numeric_tokens[row * record_width : (row + 1) * record_width]
        frequency[row] = record[0] * multipliers[unit]
        cursor = 1
        for source_port in range(n_ports):
            for response_port in range(n_ports):
                first, second = record[cursor], record[cursor + 1]
                cursor += 2
                if data_format == "RI":
                    value = complex(first, second)
                else:
                    magnitude = first if data_format == "MA" else 10.0 ** (first / 20.0)
                    value = magnitude * np.exp(1j * math.radians(second))
                matrices[row, response_port, source_port] = value
    if not np.all(np.isfinite(frequency)) or not np.all(np.isfinite(matrices)):
        raise CouponEvidenceError("Touchstone contains NaN or Inf")
    if np.any(frequency <= 0.0) or np.any(np.diff(frequency) <= 0.0):
        raise CouponEvidenceError("Touchstone frequency must be positive and strictly increasing")
    return TouchstoneData(
        path=source.resolve(),
        sha256=_sha256_file(source),
        n_ports=n_ports,
        frequency_hz=frequency,
        s=matrices,
        data_format=data_format,
        reference_ohm=reference_ohm,
        option_line=option_line,
    )


def parse_hfss_eigenmode_csv(
    path: str | Path, *, frequency_unit: str | None = None
) -> tuple[dict[str, float | int], ...]:
    """Parse a solver-native HFSS eigenmode table without inventing units."""

    source = Path(path)
    if not source.is_absolute() or not source.is_file() or source.is_symlink():
        raise CouponEvidenceError("eigenmode artifact must be an absolute regular non-symlink file")
    with source.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not reader.fieldnames:
            raise CouponEvidenceError("eigenmode CSV has no header")
        headers = {re.sub(r"\s+", " ", name.strip().casefold()): name for name in reader.fieldnames}
        mode_header = next((headers[key] for key in headers if key in {"mode", "mode number", "mode index"}), None)
        frequency_header = next((headers[key] for key in headers if "frequency" in key), None)
        q_header = next((headers[key] for key in headers if key in {"q", "quality factor", "qualityfactor"}), None)
        if mode_header is None or frequency_header is None:
            raise CouponEvidenceError("eigenmode CSV requires Mode and Frequency columns")
        normalized_frequency_header = re.sub(r"\s+", " ", frequency_header.strip().casefold())
        unit_match = re.search(r"(?:\[|\(|\s)(ghz|mhz|khz|hz)(?:\]|\)|$)", normalized_frequency_header)
        if frequency_unit is not None and not isinstance(frequency_unit, str):
            raise CouponEvidenceError("eigenmode frequency_unit must be a string")
        unit = unit_match.group(1) if unit_match else (frequency_unit.casefold() if frequency_unit else None)
        multipliers = {"hz": 1.0, "khz": 1.0e3, "mhz": 1.0e6, "ghz": 1.0e9}
        if unit not in multipliers:
            raise CouponEvidenceError("eigenmode frequency unit must be explicit")
        rows: list[dict[str, float | int]] = []
        for row_index, raw in enumerate(reader, start=2):
            try:
                mode_value = float(str(raw[mode_header]).strip())
                frequency_value = float(str(raw[frequency_header]).strip()) * multipliers[unit]
            except (TypeError, ValueError) as exc:
                raise CouponEvidenceError(f"invalid eigenmode row {row_index}") from exc
            if not mode_value.is_integer() or mode_value < 1.0:
                raise CouponEvidenceError(f"invalid mode index at row {row_index}")
            if not math.isfinite(frequency_value) or frequency_value <= 0.0:
                raise CouponEvidenceError(f"invalid eigenfrequency at row {row_index}")
            item: dict[str, float | int] = {
                "mode": int(mode_value),
                "frequency_hz": frequency_value,
            }
            if q_header and str(raw.get(q_header, "")).strip():
                try:
                    q_value = float(str(raw[q_header]).strip())
                except ValueError as exc:
                    raise CouponEvidenceError(f"invalid Q at row {row_index}") from exc
                if not math.isfinite(q_value) or q_value <= 0.0:
                    raise CouponEvidenceError(f"invalid Q at row {row_index}")
                item["q"] = q_value
            rows.append(item)
    if not rows:
        raise CouponEvidenceError("eigenmode CSV has no numeric rows")
    modes = [int(row["mode"]) for row in rows]
    frequencies = [float(row["frequency_hz"]) for row in rows]
    if len(modes) != len(set(modes)) or any(
        frequencies[index] >= frequencies[index + 1] for index in range(len(frequencies) - 1)
    ):
        raise CouponEvidenceError("eigenmode rows must have unique modes and increasing frequency")
    return tuple(rows)


def _validate_common_evidence(
    case: HydraR3DV2CouponCase, evidence: Mapping[str, Any]
) -> str:
    case.validate_integrity()
    if evidence.get("schema") != EVIDENCE_SCHEMA or evidence.get("encoding") != ENCODING:
        raise CouponEvidenceError("coupon evidence schema mismatch")
    if evidence.get("coupon_id") != case.coupon_id:
        raise CouponEvidenceError("coupon evidence ID mismatch")
    evidence_class = str(evidence.get("evidence_class", ""))
    if evidence_class not in {"solver_native", "synthetic_only"}:
        raise CouponEvidenceError("evidence_class must be solver_native or synthetic_only")
    if evidence_class == "synthetic_only":
        if evidence.get("synthetic_fixture") is not True:
            raise CouponEvidenceError("synthetic evidence must be explicitly marked synthetic_fixture")
    else:
        runtime = evidence.get("runtime_evidence")
        if not isinstance(runtime, Mapping):
            raise CouponEvidenceError("solver-native evidence requires runtime_evidence")
        for field_name in ("solve_verified", "release_verified", "pre_solve_checkpoint_verified"):
            if runtime.get(field_name) is not True:
                raise CouponEvidenceError(f"solver-native runtime {field_name} is not true")
        for field_name in ("run_report_sha256", "input_manifest_sha256", "project_sha256"):
            value = runtime.get(field_name)
            if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
                raise CouponEvidenceError(f"solver-native runtime {field_name} is invalid")
    actual_bindings = evidence.get("bindings")
    if not isinstance(actual_bindings, Mapping) or dict(actual_bindings) != case.evidence_bindings:
        raise CouponEvidenceError("coupon evidence bindings are stale or incomplete")
    artifacts = evidence.get("artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        raise CouponEvidenceError("coupon evidence requires artifacts")
    return evidence_class


def _artifact(
    evidence: Mapping[str, Any], kind: str, *, role: str | None = None
) -> tuple[Mapping[str, Any], Path]:
    matches = [
        item
        for item in evidence.get("artifacts", [])
        if isinstance(item, Mapping)
        and item.get("kind") == kind
        and (role is None or item.get("role") == role)
    ]
    if len(matches) != 1:
        suffix = f" with role {role!r}" if role is not None else ""
        raise CouponEvidenceError(f"expected exactly one {kind!r} artifact{suffix}")
    item = matches[0]
    path_value = item.get("path")
    if not isinstance(path_value, str):
        raise CouponEvidenceError("artifact path is missing")
    path = Path(path_value)
    if not path.is_absolute() or not path.is_file() or path.is_symlink():
        raise CouponEvidenceError("artifact path must be an absolute regular non-symlink file")
    actual_sha = _sha256_file(path)
    if item.get("sha256") != actual_sha:
        raise CouponEvidenceError(f"artifact hash mismatch for {path}")
    evidence_class = evidence.get("evidence_class")
    required_origin = "synthetic_fixture" if evidence_class == "synthetic_only" else "hfss_solver_export"
    if item.get("origin") != required_origin:
        raise CouponEvidenceError("artifact origin contradicts evidence_class")
    return item, path.resolve()


def _touchstone_artifact(
    evidence: Mapping[str, Any], expected_ports: int, *, role: str
) -> TouchstoneData:
    item, path = _artifact(evidence, "touchstone", role=role)
    export = item.get("export_contract")
    if not isinstance(export, Mapping):
        raise CouponEvidenceError("Touchstone artifact lacks export_contract")
    if export.get("renormalized") is not False or export.get("characteristic_impedance") != "Zpi":
        raise CouponEvidenceError("Touchstone must be unrenormalized modal Zpi evidence")
    parsed = parse_solver_touchstone(path)
    if parsed.n_ports != expected_ports:
        raise CouponEvidenceError(
            f"expected .s{expected_ports}p evidence, got .s{parsed.n_ports}p"
        )
    return parsed


def _require_band_coverage(data: TouchstoneData) -> None:
    low, high = VERIFICATION_BAND_HZ
    tolerance = 1.0
    if data.frequency_hz[0] > low + tolerance or data.frequency_hz[-1] < high - tolerance:
        raise CouponEvidenceError("Touchstone does not cover the full verification band")


def _fit_gate(evidence: Mapping[str, Any], expected_modeled_poles: int | None) -> tuple[Mapping[str, Any], list[str]]:
    fit = evidence.get("fit")
    if not isinstance(fit, Mapping):
        raise CouponEvidenceError("coupon evidence lacks a fit record")
    residual = _finite(fit.get("complex_residual"), "fit.complex_residual")
    if residual < 0.0:
        raise CouponEvidenceError("fit residual cannot be negative")
    modeled = fit.get("modeled_in_band_poles_hz")
    unmodeled = fit.get("unmodeled_in_band_poles_hz")
    if not isinstance(modeled, list) or not isinstance(unmodeled, list):
        raise CouponEvidenceError("fit pole inventories must be arrays")
    modeled_values = [_finite(value, "modeled pole") for value in modeled]
    unmodeled_values = [_finite(value, "unmodeled pole") for value in unmodeled]
    if len(set(modeled_values)) != len(modeled_values) or len(set(unmodeled_values)) != len(unmodeled_values):
        raise CouponEvidenceError("fit pole inventories contain duplicate frequencies")
    if expected_modeled_poles is not None and len(modeled_values) != expected_modeled_poles:
        raise CouponEvidenceError(
            f"fit expected {expected_modeled_poles} modeled poles, got {len(modeled_values)}"
        )
    if any(not VERIFICATION_BAND_HZ[0] <= value <= VERIFICATION_BAND_HZ[1] for value in modeled_values + unmodeled_values):
        raise CouponEvidenceError("in-band pole inventory contains an out-of-band frequency")
    blockers = []
    if residual > FIT_RESIDUAL_LIMIT:
        blockers.append("fit_complex_residual_exceeds_1_percent")
    if unmodeled_values:
        blockers.append("unmodeled_in_band_poles_present")
    return fit, blockers


def _analysis_result(
    case: HydraR3DV2CouponCase,
    evidence: Mapping[str, Any],
    evidence_class: str,
    metrics: Mapping[str, Any],
    blockers: Iterable[str],
) -> dict[str, Any]:
    blocker_list = list(dict.fromkeys(str(item) for item in blockers))
    result = {
        "schema": ANALYSIS_SCHEMA,
        "encoding": ENCODING,
        "coupon_id": case.coupon_id,
        "family": case.family,
        "evidence_class": evidence_class,
        "evidence_sha256": canonical_sha256(dict(evidence)),
        "bindings": case.evidence_bindings,
        "metrics": dict(metrics),
        "numeric_gates_passed": not blocker_list,
        "blockers": blocker_list,
        "coupon_promotion_eligible": not blocker_list and evidence_class == "solver_native",
        "assembly_scientific_promotion_admitted": False,
    }
    result["analysis_sha256"] = canonical_sha256(result)
    return result


def _normalized_frequency(frequency_hz: float, f0_hz: float, fbw: float) -> float:
    frequency = _finite(frequency_hz, "frequency_hz")
    f0 = _finite(f0_hz, "f0_hz")
    bandwidth = _finite(fbw, "fbw")
    if frequency <= 0.0 or f0 <= 0.0 or bandwidth <= 0.0:
        raise CouponEvidenceError("frequency normalization inputs must be positive")
    ratio = frequency / f0
    return (ratio - 1.0 / ratio) / bandwidth


def _frequency_from_normalized(omega: float, f0_hz: float, fbw: float) -> float:
    term = _finite(omega, "omega") * _finite(fbw, "fbw")
    return _finite(f0_hz, "f0_hz") * (term + math.sqrt(term * term + 4.0)) / 2.0


def analyze_cavity_coupon(
    case: HydraR3DV2CouponCase, evidence: Mapping[str, Any]
) -> dict[str, Any]:
    if case.family != "isolated_cavity":
        raise CouponEvidenceError("cavity analyzer received a different coupon family")
    evidence_class = _validate_common_evidence(case, evidence)
    fit, blockers = _fit_gate(evidence, 1)
    route = evidence.get("route")
    target = case.definition["target_contract"]
    target_frequency = float(target["target_frequency_hz"])
    if route == "hfss_eigenmode_csv":
        item, path = _artifact(evidence, "hfss_eigenmode_csv", role="primary")
        rows = parse_hfss_eigenmode_csv(path, frequency_unit=item.get("frequency_unit"))
        in_band = [
            float(row["frequency_hz"])
            for row in rows
            if VERIFICATION_BAND_HZ[0] <= float(row["frequency_hz"]) <= VERIFICATION_BAND_HZ[1]
        ]
        if len(in_band) != 1:
            blockers.append("isolated_cavity_does_not_have_exactly_one_in_band_mode")
        measured_frequency = min(in_band or [float(row["frequency_hz"]) for row in rows], key=lambda value: abs(value - target_frequency))
        artifact_kind = "hfss_eigenmode_csv"
    elif route == "hfss_touchstone_with_pole_fit":
        data = _touchstone_artifact(evidence, 2, role="wide")
        _require_band_coverage(data)
        measured_frequency = float(fit["modeled_in_band_poles_hz"][0])
        artifact_kind = "touchstone"
    else:
        raise CouponEvidenceError("unsupported isolated-cavity evidence route")
    if abs(float(fit["modeled_in_band_poles_hz"][0]) - measured_frequency) > 5.0e4:
        raise CouponEvidenceError("fit pole does not match solver-native cavity frequency")

    f0 = float(target["f0_hz"])
    design_fbw = float(
        case.definition["target_contract"].get(
            "fractional_bandwidth",
            819_672_131.147541 / 10.0e9,
        )
    )
    measured_omega = _normalized_frequency(measured_frequency, f0, design_fbw)
    target_omega = float(target["target_normalized_self_detuning"])
    frequency_error = measured_frequency - target_frequency
    if abs(frequency_error) > float(target["frequency_abs_error_hz_max"]):
        blockers.append("isolated_cavity_frequency_error_exceeds_limit")
    metrics = {
        "artifact_kind": artifact_kind,
        "target_frequency_hz": target_frequency,
        "measured_frequency_hz": measured_frequency,
        "frequency_error_hz": frequency_error,
        "frequency_abs_error_hz_max": float(target["frequency_abs_error_hz_max"]),
        "target_normalized_self_detuning": target_omega,
        "measured_normalized_self_detuning": measured_omega,
        "normalized_self_detuning_error": measured_omega - target_omega,
        "fit_complex_residual": float(fit["complex_residual"]),
        "unmodeled_in_band_pole_count": len(fit["unmodeled_in_band_poles_hz"]),
    }
    return _analysis_result(case, evidence, evidence_class, metrics, blockers)


def _load_bound_yaml_artifact(
    case: HydraR3DV2CouponCase,
    evidence: Mapping[str, Any],
    kind: str,
    role: str,
    schema: str,
) -> Mapping[str, Any]:
    _, path = _artifact(evidence, kind, role=role)
    try:
        payload = yaml_io.loads(path.read_text(encoding="utf-8"))
    except yaml_io.YamlError as exc:
        raise CouponEvidenceError(f"invalid YAML artifact {path}") from exc
    if not isinstance(payload, Mapping) or payload.get("schema") != schema or payload.get("encoding") != ENCODING:
        raise CouponEvidenceError(f"{kind} schema mismatch")
    if payload.get("coupon_id") != case.coupon_id:
        raise CouponEvidenceError(f"{kind} coupon ID mismatch")
    if payload.get("bindings") != case.evidence_bindings:
        raise CouponEvidenceError(f"{kind} bindings mismatch")
    return payload


def _pair_parity_sign(
    case: HydraR3DV2CouponCase,
    evidence: Mapping[str, Any],
    eigenfrequencies_hz: Sequence[float],
) -> tuple[int, dict[str, Any]]:
    payload = _load_bound_yaml_artifact(
        case,
        evidence,
        "hfss_parity_yaml",
        "parity",
        PARITY_SCHEMA,
    )
    if payload.get("field_component") != "Ez" or payload.get("probe_gauge") != "positive_real_at_first_resonator":
        raise CouponEvidenceError("pair parity gauge/component contract mismatch")
    modes = payload.get("modes")
    if not isinstance(modes, list) or len(modes) != 2:
        raise CouponEvidenceError("pair parity artifact requires two modes")
    ordered = sorted(modes, key=lambda item: float(item.get("frequency_hz", math.nan)))
    parities: list[int] = []
    phase_residuals: list[float] = []
    for index, item in enumerate(ordered):
        frequency = _finite(item.get("frequency_hz"), f"parity mode {index} frequency")
        if abs(frequency - float(eigenfrequencies_hz[index])) > 5.0e4:
            raise CouponEvidenceError("parity frequency does not match eigenmode frequency")
        first = _as_complex(item.get("probe_u"), f"parity mode {index}.probe_u")
        second = _as_complex(item.get("probe_v"), f"parity mode {index}.probe_v")
        if abs(first) <= 1.0e-12 or abs(second) <= 1.0e-12:
            raise CouponEvidenceError("parity probe amplitude is zero")
        phase = math.atan2((second / first).imag, (second / first).real)
        residual_zero = abs(_wrap_phase(phase))
        residual_pi = abs(abs(_wrap_phase(phase)) - math.pi)
        residual = min(residual_zero, residual_pi)
        phase_residuals.append(math.degrees(residual))
        parities.append(1 if residual_zero <= residual_pi else -1)
    if max(phase_residuals) > BRANCH_PHASE_RESIDUAL_LIMIT_DEG:
        raise CouponEvidenceError("pair parity phase is not sufficiently close to 0 or 180 degrees")
    if parities[0] != -parities[1]:
        raise CouponEvidenceError("lower and upper eigenmodes do not have opposite parity")
    signed_k_sign = -parities[0]
    return signed_k_sign, {
        "lower_mode_parity": parities[0],
        "upper_mode_parity": parities[1],
        "phase_residual_deg": phase_residuals,
        "signed_k_sign_rule": "-lower_mode_parity",
    }


def _verify_sidecar_pole_audit(
    case: HydraR3DV2CouponCase,
    evidence: Mapping[str, Any],
    eigenfrequencies_hz: Sequence[float],
) -> dict[str, Any]:
    payload = _load_bound_yaml_artifact(
        case,
        evidence,
        "sidecar_pole_audit_yaml",
        "sidecar_poles",
        SIDECAR_POLE_SCHEMA,
    )
    loaded = payload.get("loaded_intended_poles_hz")
    unmodeled = payload.get("unmodeled_in_band_poles_hz")
    if not isinstance(loaded, list) or len(loaded) != 2 or not isinstance(unmodeled, list):
        raise CouponEvidenceError("sidecar pole audit must classify exactly two intended poles")
    loaded_values = sorted(_finite(value, "sidecar loaded pole") for value in loaded)
    if any(abs(loaded_values[index] - float(eigenfrequencies_hz[index])) > 5.0e4 for index in range(2)):
        raise CouponEvidenceError("sidecar loaded poles do not match eigenmodes")
    if unmodeled:
        raise CouponEvidenceError("sidecar audit reports an unmodeled in-band pole")
    if payload.get("b_lane_and_feed_contact_exclusions_verified") is not True:
        raise CouponEvidenceError("sidecar exclusion readback is absent")
    cutoff = _finite(payload.get("isolated_sidecar_cutoff_hz"), "sidecar cutoff")
    if cutoff <= VERIFICATION_BAND_HZ[1]:
        raise CouponEvidenceError("sidecar isolated cutoff is not above the band")
    return {
        "loaded_intended_poles_hz": loaded_values,
        "unmodeled_in_band_pole_count": 0,
        "isolated_sidecar_cutoff_hz": cutoff,
    }


def analyze_signed_k_coupon(
    case: HydraR3DV2CouponCase,
    evidence: Mapping[str, Any],
    *,
    isolated_frequencies_hz: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    if case.family != "resonator_pair_signed_k":
        raise CouponEvidenceError("signed-k analyzer received a different coupon family")
    evidence_class = _validate_common_evidence(case, evidence)
    fit, blockers = _fit_gate(evidence, 2)
    route = evidence.get("route")
    if route == "hfss_eigenmode_csv_plus_parity":
        item, path = _artifact(evidence, "hfss_eigenmode_csv", role="primary")
        rows = parse_hfss_eigenmode_csv(path, frequency_unit=item.get("frequency_unit"))
        eigenfrequencies = sorted(
            float(row["frequency_hz"])
            for row in rows
            if VERIFICATION_BAND_HZ[0] <= float(row["frequency_hz"]) <= VERIFICATION_BAND_HZ[1]
        )
        if len(eigenfrequencies) != 2:
            blockers.append("pair_does_not_have_exactly_two_in_band_eigenmodes")
            modeled = sorted(float(value) for value in fit["modeled_in_band_poles_hz"])
            eigenfrequencies = modeled
    elif route == "hfss_touchstone_pole_fit_plus_parity":
        data = _touchstone_artifact(evidence, 2, role="wide")
        _require_band_coverage(data)
        eigenfrequencies = sorted(float(value) for value in fit["modeled_in_band_poles_hz"])
    else:
        raise CouponEvidenceError("unsupported signed-k evidence route")
    modeled = sorted(float(value) for value in fit["modeled_in_band_poles_hz"])
    if any(abs(modeled[index] - eigenfrequencies[index]) > 5.0e4 for index in range(2)):
        raise CouponEvidenceError("pair fit poles do not match solver-native eigenfrequencies")

    edge = tuple(str(value) for value in case.definition["target_contract"]["circuit_edge"])
    if isolated_frequencies_hz is None:
        raw = evidence.get("uncoupled_frequencies_hz")
        if not isinstance(raw, Mapping):
            raise CouponEvidenceError("pair analysis requires isolated-cavity frequencies")
        isolated_frequencies_hz = {str(key): _finite(value, str(key)) for key, value in raw.items()}
    if any(mode not in isolated_frequencies_hz for mode in edge):
        raise CouponEvidenceError("pair analysis lacks one of its isolated-cavity frequencies")

    f0_hz = float(case.definition["target_contract"]["f0_hz"])
    fbw = float(case.definition["target_contract"]["fractional_bandwidth"])
    uncoupled_omega = [
        _normalized_frequency(float(isolated_frequencies_hz[mode]), f0_hz, fbw)
        for mode in edge
    ]
    coupled_omega = [
        _normalized_frequency(value, f0_hz, fbw) for value in eigenfrequencies
    ]
    radicand = (coupled_omega[1] - coupled_omega[0]) ** 2 - (
        uncoupled_omega[1] - uncoupled_omega[0]
    ) ** 2
    if radicand < -1.0e-9:
        raise CouponEvidenceError("pair splitting is smaller than isolated self-detuning separation")
    physical_abs_k = fbw * 0.5 * math.sqrt(max(radicand, 0.0))
    sign, parity_metrics = _pair_parity_sign(case, evidence, eigenfrequencies)
    signed_k = sign * physical_abs_k
    target = case.definition["target_contract"]
    target_abs_k = abs(float(target["target_signed_physical_k"]))
    abs_k_error = abs(physical_abs_k - target_abs_k)
    tolerance = max(K_ABS_FLOOR, K_RELATIVE_LIMIT * target_abs_k)
    if abs_k_error > tolerance:
        blockers.append("signed_k_magnitude_error_exceeds_max_0p0005_or_3_percent")
    sidecar_metrics = None
    if bool(target.get("sidecar_pair")):
        sidecar_metrics = _verify_sidecar_pole_audit(case, evidence, eigenfrequencies)
    metrics: dict[str, Any] = {
        "circuit_edge": list(edge),
        "uncoupled_frequencies_hz": [float(isolated_frequencies_hz[mode]) for mode in edge],
        "coupled_eigenfrequencies_hz": eigenfrequencies,
        "target_signed_physical_k": float(target["target_signed_physical_k"]),
        "measured_signed_physical_k": signed_k,
        "measured_abs_physical_k": physical_abs_k,
        "abs_k_error": abs_k_error,
        "abs_k_error_max": tolerance,
        "fit_complex_residual": float(fit["complex_residual"]),
        "unmodeled_in_band_pole_count": len(fit["unmodeled_in_band_poles_hz"]),
        "parity": parity_metrics,
        "sign_status": "requires_campaign_diagonal_gauge",
    }
    if sidecar_metrics is not None:
        metrics["sidecar_loaded_pole_audit"] = sidecar_metrics
    return _analysis_result(case, evidence, evidence_class, metrics, blockers)


def _phase_edge_baseline_slope(data: TouchstoneData) -> float:
    phase = np.unwrap(np.angle(data.s[:, 0, 0]))
    slope = np.gradient(phase, data.frequency_hz)
    edge_count = max(3, len(slope) // 10)
    return float(np.median(np.concatenate((slope[:edge_count], slope[-edge_count:]))))


def _estimate_external_q_from_s1p(
    data: TouchstoneData, *, baseline_slope_rad_per_hz: float | None = None
) -> tuple[float, float, float]:
    if data.n_ports != 1 or len(data.frequency_hz) < 21:
        raise CouponEvidenceError("external-Q extraction requires at least 21 one-port samples")
    values = data.s[:, 0, 0]
    magnitude_error = float(np.max(np.abs(np.abs(values) - 1.0)))
    phase = np.unwrap(np.angle(values))
    slope = np.gradient(phase, data.frequency_hz)
    baseline = (
        _phase_edge_baseline_slope(data)
        if baseline_slope_rad_per_hz is None
        else _finite(baseline_slope_rad_per_hz, "baseline_slope_rad_per_hz")
    )
    resonant_slope = slope - baseline
    index = int(np.argmax(np.abs(resonant_slope)))
    frequency = float(data.frequency_hz[index])
    qe = abs(float(resonant_slope[index])) * frequency / 4.0
    if not math.isfinite(qe) or qe <= 0.0:
        raise CouponEvidenceError("external-Q group-delay extraction is nonfinite")
    return qe, frequency, magnitude_error


def analyze_external_q_coupon(
    case: HydraR3DV2CouponCase, evidence: Mapping[str, Any]
) -> dict[str, Any]:
    if case.family != "external_q_end_to_end":
        raise CouponEvidenceError("external-Q analyzer received a different coupon family")
    evidence_class = _validate_common_evidence(case, evidence)
    fit, blockers = _fit_gate(evidence, 1)
    if evidence.get("route") != "hfss_unrenormalized_s1p":
        raise CouponEvidenceError("external-Q evidence route must be hfss_unrenormalized_s1p")
    wide = _touchstone_artifact(evidence, 1, role="wide")
    _require_band_coverage(wide)
    local = _touchstone_artifact(evidence, 1, role="fit")
    extracted_qe, extracted_frequency, magnitude_error = _estimate_external_q_from_s1p(
        local,
        baseline_slope_rad_per_hz=_phase_edge_baseline_slope(wide),
    )
    fit_qe = _finite(fit.get("external_q"), "fit.external_q")
    fit_frequency = _finite(fit.get("resonance_frequency_hz"), "fit.resonance_frequency_hz")
    if abs(fit_frequency - extracted_frequency) > max(0.51e6, 0.001 * fit_frequency):
        raise CouponEvidenceError("external-Q fit frequency disagrees with group-delay evidence")
    fit_crosscheck_error = abs(fit_qe - extracted_qe) / fit_qe
    if fit_crosscheck_error > QE_RELATIVE_LIMIT:
        blockers.append("external_q_group_delay_and_fit_disagree")
    target = case.definition["target_contract"]
    target_qe = float(target["target_qe"])
    # The complex rational fit is the primary estimate because it uses the full
    # pole neighborhood.  Group delay is retained as an independent raw-S1P
    # cross-check and must agree within the same five-percent Qe budget.
    relative_error = abs(fit_qe - target_qe) / target_qe
    if relative_error > QE_RELATIVE_LIMIT:
        blockers.append("external_q_relative_error_exceeds_5_percent")
    if magnitude_error > 0.02:
        blockers.append("ideal_pec_one_port_is_not_lossless_within_2_percent")
    metrics = {
        "circuit_edge": list(target["circuit_edge"]),
        "target_qe": target_qe,
        "measured_qe": fit_qe,
        "measured_qe_group_delay": extracted_qe,
        "measured_qe_rational_fit": fit_qe,
        "relative_qe_error": relative_error,
        "relative_qe_error_max": QE_RELATIVE_LIMIT,
        "fit_group_delay_relative_disagreement": fit_crosscheck_error,
        "resonance_frequency_hz": extracted_frequency,
        "lossless_s11_magnitude_max_error": magnitude_error,
        "fit_complex_residual": float(fit["complex_residual"]),
        "unmodeled_in_band_pole_count": len(fit["unmodeled_in_band_poles_hz"]),
        "junction_matching_lane_included": bool(target["includes_complete_junction_match_lane_and_iris"]),
    }
    return _analysis_result(case, evidence, evidence_class, metrics, blockers)


def analyze_branch_map_coupon(
    case: HydraR3DV2CouponCase, evidence: Mapping[str, Any]
) -> dict[str, Any]:
    if case.family != "complex_branch_map":
        raise CouponEvidenceError("branch-map analyzer received a different coupon family")
    evidence_class = _validate_common_evidence(case, evidence)
    fit, blockers = _fit_gate(evidence, None)
    if evidence.get("route") != "hfss_unrenormalized_s4p":
        raise CouponEvidenceError("branch-map evidence route must be hfss_unrenormalized_s4p")
    data = _touchstone_artifact(evidence, 4, role="wide")
    _require_band_coverage(data)
    reference = float(case.definition["target_contract"]["reference_frequency_hz"])
    index = int(np.argmin(np.abs(data.frequency_hz - reference)))
    if abs(float(data.frequency_hz[index]) - reference) > 2.51e6:
        raise CouponEvidenceError("branch-map data lacks the reference frequency")
    branch_values = {
        path: complex(data.s[index, port_index, 0])
        for path, port_index in zip(("A", "B", "C"), (1, 2, 3))
    }
    if any(abs(value) <= 1.0e-9 for value in branch_values.values()):
        blockers.append("branch_map_contains_zero_branch")
    forward = data.s[:, 1:4, 0]
    reverse = data.s[:, 0, 1:4]
    denominator = max(float(np.linalg.norm(forward)), 1.0e-15)
    reciprocity_residual = float(np.linalg.norm(forward - reverse) / denominator)
    if reciprocity_residual > RECIPROCITY_RESIDUAL_LIMIT:
        blockers.append("branch_map_reciprocity_residual_exceeds_1_percent")
    common_power = np.sum(np.abs(data.s[:, :, 0]) ** 2, axis=1)
    maximum_power = float(np.max(common_power))
    if maximum_power > 1.02:
        blockers.append("branch_map_violates_passivity_tolerance")
    metrics = {
        "side": case.targets[0],
        "reference_frequency_hz": float(data.frequency_hz[index]),
        "complex_branch_map": {
            path: _complex_pair(value) for path, value in branch_values.items()
        },
        "branch_magnitudes": {path: abs(value) for path, value in branch_values.items()},
        "branch_phases_deg": {
            path: math.degrees(math.atan2(value.imag, value.real))
            for path, value in branch_values.items()
        },
        "reciprocity_complex_residual": reciprocity_residual,
        "reciprocity_complex_residual_max": RECIPROCITY_RESIDUAL_LIMIT,
        "maximum_common_excitation_power_sum": maximum_power,
        "fit_complex_residual": float(fit["complex_residual"]),
        "unmodeled_in_band_pole_count": len(fit["unmodeled_in_band_poles_hz"]),
        "gauge_compatibility_state": "pending_signed_pair_and_mate_branch_maps",
    }
    return _analysis_result(case, evidence, evidence_class, metrics, blockers)


def analyze_branch_gauge_compatibility(
    campaign: HydraR3DV2CouponCampaign,
    pair_results: Sequence[Mapping[str, Any]],
    input_branch_result: Mapping[str, Any],
    output_branch_result: Mapping[str, Any],
) -> dict[str, Any]:
    """Check signed pair parities and both complex branch maps in one gauge.

    Pair signs determine a diagonal ``+/-1`` resonator gauge up to one global
    flip.  After applying that gauge and the target terminal-edge signs, all
    input branch phases must share one common phase and all output branch
    phases another.  The two common phases are allowed because the two WR-90
    reference planes are independent.
    """

    campaign.validate_integrity()
    pair_cases = {
        case.coupon_id: case
        for case in campaign.cases
        if case.family == "resonator_pair_signed_k"
    }
    adjacency: dict[str, list[tuple[str, int, str]]] = {
        mode: [] for mode in RESONATOR_MODES
    }
    pair_edges: list[dict[str, Any]] = []
    for result in pair_results:
        coupon_id = str(result.get("coupon_id", ""))
        if coupon_id not in pair_cases:
            raise CouponEvidenceError("gauge analysis received an unknown pair result")
        metrics = result.get("metrics")
        if not isinstance(metrics, Mapping):
            raise CouponEvidenceError("pair result lacks metrics")
        edge = tuple(str(value) for value in metrics.get("circuit_edge", []))
        if len(edge) != 2:
            raise CouponEvidenceError("pair result edge is invalid")
        observed = _finite(metrics.get("measured_signed_physical_k"), "measured signed k")
        target = float(
            pair_cases[coupon_id].definition["target_contract"]["target_signed_physical_k"]
        )
        if observed == 0.0 or target == 0.0:
            raise CouponEvidenceError("gauge analysis cannot use a zero coupling")
        ratio = 1 if observed * target > 0.0 else -1
        adjacency[edge[0]].append((edge[1], ratio, coupon_id))
        adjacency[edge[1]].append((edge[0], ratio, coupon_id))
        pair_edges.append(
            {
                "coupon_id": coupon_id,
                "edge": list(edge),
                "observed_sign": 1 if observed > 0.0 else -1,
                "target_sign": 1 if target > 0.0 else -1,
                "gauge_product_required": ratio,
            }
        )
    if len(pair_edges) != 6:
        raise CouponEvidenceError("gauge analysis requires all six pair results")

    gauge: dict[str, int] = {}
    contradictions: list[dict[str, Any]] = []
    for seed in RESONATOR_MODES:
        if seed in gauge:
            continue
        gauge[seed] = 1
        stack = [seed]
        while stack:
            current = stack.pop()
            for neighbor, ratio, coupon_id in adjacency[current]:
                expected = gauge[current] * ratio
                if neighbor in gauge:
                    if gauge[neighbor] != expected:
                        contradictions.append(
                            {
                                "coupon_id": coupon_id,
                                "edge": [current, neighbor],
                                "existing": gauge[neighbor],
                                "required": expected,
                            }
                        )
                else:
                    gauge[neighbor] = expected
                    stack.append(neighbor)

    qe_cases = {
        tuple(case.definition["target_contract"]["circuit_edge"]): case
        for case in campaign.cases
        if case.family == "external_q_end_to_end"
    }

    def terminal_target(left: str, right: str) -> float:
        for edge, case in qe_cases.items():
            if set(edge) == {left, right}:
                return float(case.definition["target_contract"]["normalized_matrix_value"])
        raise CouponEvidenceError(f"missing terminal target edge {left}-{right}")

    def branch_values(result: Mapping[str, Any]) -> dict[str, complex]:
        metrics = result.get("metrics")
        if not isinstance(metrics, Mapping) or not isinstance(metrics.get("complex_branch_map"), Mapping):
            raise CouponEvidenceError("branch result lacks a complex branch map")
        return {
            path: _as_complex(metrics["complex_branch_map"].get(path), f"branch {path}")
            for path in ("A", "B", "C")
        }

    input_values = branch_values(input_branch_result)
    output_values = branch_values(output_branch_result)

    def phase_residuals(
        values: Mapping[str, complex], *, terminal: str
    ) -> tuple[float, dict[str, float], float]:
        adjusted: dict[str, complex] = {}
        for path in ("A", "B", "C"):
            mode = PATH_FIRST[path] if terminal == "S" else PATH_SECOND[path]
            target = terminal_target(terminal, mode)
            correction = (1 if target > 0.0 else -1) * gauge[mode]
            adjusted[path] = values[path] / correction
        unit_values = np.asarray([value / abs(value) for value in adjusted.values()])
        mean = complex(np.sum(unit_values))
        if abs(mean) <= 1.0e-12:
            common_phase = 0.0
            residuals = {path: 180.0 for path in adjusted}
        else:
            common_phase = math.atan2(mean.imag, mean.real)
            residuals = {
                path: abs(math.degrees(_wrap_phase(math.atan2(value.imag, value.real) - common_phase)))
                for path, value in adjusted.items()
            }
        return max(residuals.values()), residuals, math.degrees(common_phase)

    input_max, input_residuals, input_common = phase_residuals(input_values, terminal="S")
    output_max, output_residuals, output_common = phase_residuals(output_values, terminal="L")
    blockers: list[str] = []
    if contradictions:
        blockers.append("pair_cycle_parity_is_not_diagonal_gauge_compatible")
    if input_max > BRANCH_PHASE_RESIDUAL_LIMIT_DEG:
        blockers.append("input_branch_map_is_not_gauge_compatible")
    if output_max > BRANCH_PHASE_RESIDUAL_LIMIT_DEG:
        blockers.append("output_branch_map_is_not_gauge_compatible")
    result = {
        "schema": "metaclaw.hydra-r3d-v2-gauge-compatibility/1.1",
        "encoding": ENCODING,
        "diagonal_resonator_gauge": gauge,
        "pair_edges": pair_edges,
        "pair_cycle_contradictions": contradictions,
        "input": {
            "common_phase_deg": input_common,
            "branch_phase_residual_deg": input_residuals,
            "maximum_branch_phase_residual_deg": input_max,
        },
        "output": {
            "common_phase_deg": output_common,
            "branch_phase_residual_deg": output_residuals,
            "maximum_branch_phase_residual_deg": output_max,
        },
        "maximum_allowed_phase_residual_deg": BRANCH_PHASE_RESIDUAL_LIMIT_DEG,
        "passed": not blockers,
        "blockers": blockers,
    }
    result["gauge_analysis_sha256"] = canonical_sha256(result)
    return result


def analyze_hydra_r3d_v2_coupon_campaign(
    campaign: HydraR3DV2CouponCampaign,
    evidence_by_coupon_id: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Analyze a complete campaign and keep assembly promotion fail-closed."""

    campaign.validate_integrity()
    expected_ids = {case.coupon_id for case in campaign.cases}
    actual_ids = set(evidence_by_coupon_id)
    campaign_blockers: list[str] = []
    if actual_ids != expected_ids:
        if expected_ids - actual_ids:
            campaign_blockers.append("missing_coupon_evidence")
        if actual_ids - expected_ids:
            campaign_blockers.append("unexpected_coupon_evidence")

    analyses: dict[str, dict[str, Any]] = {}
    isolated_frequencies: dict[str, float] = {}
    structural_failures: dict[str, str] = {}

    def retain_failure(case: HydraR3DV2CouponCase, exc: Exception) -> None:
        structural_failures[case.coupon_id] = str(exc)
        analyses[case.coupon_id] = {
            "schema": ANALYSIS_SCHEMA,
            "encoding": ENCODING,
            "coupon_id": case.coupon_id,
            "family": case.family,
            "numeric_gates_passed": False,
            "coupon_promotion_eligible": False,
            "assembly_scientific_promotion_admitted": False,
            "blockers": ["malformed_or_unbound_evidence"],
            "diagnostic": str(exc),
        }

    for case in campaign.cases:
        if case.family != "isolated_cavity" or case.coupon_id not in evidence_by_coupon_id:
            continue
        try:
            result = analyze_cavity_coupon(case, evidence_by_coupon_id[case.coupon_id])
            analyses[case.coupon_id] = result
            isolated_frequencies[case.targets[0]] = float(result["metrics"]["measured_frequency_hz"])
        except (CouponEvidenceError, TypeError, ValueError, KeyError) as exc:
            retain_failure(case, exc)

    pair_results: list[dict[str, Any]] = []
    for case in campaign.cases:
        if case.family != "resonator_pair_signed_k" or case.coupon_id not in evidence_by_coupon_id:
            continue
        try:
            result = analyze_signed_k_coupon(
                case,
                evidence_by_coupon_id[case.coupon_id],
                isolated_frequencies_hz=isolated_frequencies,
            )
            analyses[case.coupon_id] = result
            pair_results.append(result)
        except (CouponEvidenceError, TypeError, ValueError, KeyError) as exc:
            retain_failure(case, exc)

    branch_results: dict[str, dict[str, Any]] = {}
    for case in campaign.cases:
        if case.coupon_id not in evidence_by_coupon_id or case.family in {
            "isolated_cavity",
            "resonator_pair_signed_k",
        }:
            continue
        try:
            if case.family == "external_q_end_to_end":
                result = analyze_external_q_coupon(case, evidence_by_coupon_id[case.coupon_id])
            elif case.family == "complex_branch_map":
                result = analyze_branch_map_coupon(case, evidence_by_coupon_id[case.coupon_id])
                branch_results[case.targets[0]] = result
            else:
                raise CouponEvidenceError("unsupported campaign family")
            analyses[case.coupon_id] = result
        except (CouponEvidenceError, TypeError, ValueError, KeyError) as exc:
            retain_failure(case, exc)

    gauge: dict[str, Any]
    if len(pair_results) == 6 and set(branch_results) == {"input", "output"}:
        try:
            gauge = analyze_branch_gauge_compatibility(
                campaign,
                pair_results,
                branch_results["input"],
                branch_results["output"],
            )
        except (CouponEvidenceError, TypeError, ValueError, KeyError) as exc:
            gauge = {
                "passed": False,
                "blockers": ["gauge_analysis_evidence_invalid"],
                "diagnostic": str(exc),
            }
    else:
        gauge = {
            "passed": False,
            "blockers": ["gauge_analysis_dependencies_incomplete"],
        }

    if structural_failures:
        campaign_blockers.append("malformed_or_unbound_coupon_evidence")
    if len(analyses) != 20:
        campaign_blockers.append("not_all_twenty_coupon_analyses_exist")
    failed_numeric = sorted(
        coupon_id
        for coupon_id, result in analyses.items()
        if result.get("numeric_gates_passed") is not True
    )
    if failed_numeric:
        campaign_blockers.append("one_or_more_coupon_numeric_gates_failed")
    if gauge.get("passed") is not True:
        campaign_blockers.append("branch_maps_or_pair_parity_are_not_gauge_compatible")

    evidence_classes = {
        str(result.get("evidence_class"))
        for result in analyses.values()
        if result.get("evidence_class") is not None
    }
    all_solver_native = (
        len(analyses) == 20
        and not structural_failures
        and evidence_classes == {"solver_native"}
    )
    numeric_passed = not campaign_blockers
    coupon_promotion_eligible = numeric_passed and all_solver_native
    if numeric_passed and not all_solver_native:
        campaign_blockers.append("synthetic_or_non_solver_evidence_is_not_promotable")

    result = {
        "schema": "metaclaw.hydra-r3d-v2-coupon-campaign-analysis/1.1",
        "encoding": ENCODING,
        "campaign_sha256": campaign.campaign_sha256,
        "design_bindings": dict(campaign.design_bindings),
        "analysis_count": len(analyses),
        "case_analyses": analyses,
        "gauge_compatibility": gauge,
        "structural_failures": structural_failures,
        "all_numeric_coupon_gates_passed": numeric_passed,
        "all_evidence_solver_native": all_solver_native,
        "coupon_stage_promotion_eligible": coupon_promotion_eligible,
        "assembly_scientific_promotion_admitted": False,
        "assembly_promotion_blockers": [
            "assembled ideal-PEC two-port tuning and acceptance are separate",
            "assembled mesh/sweep convergence is separate",
            "finite conductivity, roughness, seams, tolerance, and measurement are separate",
        ],
        "blockers": list(dict.fromkeys(campaign_blockers)),
        "claim_scope": (
            "coupon numeric admission only; never a successful assembled Hydra-R3D response"
        ),
    }
    result["campaign_analysis_sha256"] = canonical_sha256(result)
    return result


def hydra_r3d_v2_coupon_stage(
    campaign: HydraR3DV2CouponCampaign,
    analysis: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    campaign.validate_integrity()
    if analysis is None:
        stage = "coupon_models_generated"
        numeric = False
        promotion = False
        evidence_state = "not_run"
    else:
        if analysis.get("campaign_sha256") != campaign.campaign_sha256:
            raise CouponEvidenceError("stage analysis is bound to another campaign")
        numeric = analysis.get("all_numeric_coupon_gates_passed") is True
        promotion = analysis.get("coupon_stage_promotion_eligible") is True
        evidence_state = "solver_native" if analysis.get("all_evidence_solver_native") is True else "non_promotable"
        stage = "coupon_calibration_promoted" if promotion else "coupon_calibration_failed_or_diagnostic"
    payload = {
        "schema": "metaclaw.hydra-r3d-v2-coupon-stage/1.1",
        "encoding": ENCODING,
        "campaign_sha256": campaign.campaign_sha256,
        "design_bindings": dict(campaign.design_bindings),
        "stage": stage,
        "diagnostic_case_model_launch_admitted": True,
        "runtime_launch_admission": "per_attempt_only",
        "coupon_numeric_gates_passed": numeric,
        "coupon_stage_promotion_eligible": promotion,
        "evidence_state": evidence_state,
        "assembly_scientific_promotion_admitted": False,
    }
    payload["stage_sha256"] = canonical_sha256(payload)
    return payload


def write_hydra_r3d_v2_coupon_bundle(
    campaign: HydraR3DV2CouponCampaign,
    output_directory: str | Path,
) -> dict[str, Any]:
    """Materialize a new, non-overwritten campaign bundle for translation.

    The semantic SimIR hash and the actual serialized-file hash are both kept;
    neither is substituted for the other in later evidence bindings.
    """

    campaign.validate_integrity()
    root = Path(output_directory)
    if not root.is_absolute():
        root = root.resolve()
    if root.exists():
        raise FileExistsError(f"coupon bundle target already exists: {root}")
    existing_parent = root.parent
    while not existing_parent.exists() and existing_parent != existing_parent.parent:
        existing_parent = existing_parent.parent
    if existing_parent.is_symlink():
        raise ValueError("coupon bundle parent cannot be a symlink")
    root.mkdir(parents=True, exist_ok=False)
    case_inventory: dict[str, Any] = {}
    for case in campaign.cases:
        case_root = root / "cases" / case.coupon_id
        case_root.mkdir(parents=True, exist_ok=False)
        simir_path = case_root / "simir.yaml"
        case_path = case_root / "case.yaml"
        simir_bytes = (
            yaml_io.dumps(plain_data(case.simir), sort_keys=True) + "\n"
        ).encode("utf-8")
        case_bytes = (
            yaml_io.dumps(plain_data(case.to_dict(include_simir=False)), sort_keys=True)
            + "\n"
        ).encode("utf-8")
        simir_path.write_bytes(simir_bytes)
        case_path.write_bytes(case_bytes)
        case_inventory[case.coupon_id] = {
            "family": case.family,
            "simir_path": simir_path.relative_to(root).as_posix(),
            "simir_file_sha256": hashlib.sha256(simir_bytes).hexdigest(),
            "simir_semantic_sha256": case.simir_sha256,
            "case_path": case_path.relative_to(root).as_posix(),
            "case_file_sha256": hashlib.sha256(case_bytes).hexdigest(),
            "evidence_bindings": case.evidence_bindings,
        }
    manifest = {
        "schema": "metaclaw.hydra-r3d-v2-coupon-bundle/1.1",
        "encoding": ENCODING,
        "created_at": CREATED_AT,
        "campaign_sha256": campaign.campaign_sha256,
        "design_bindings": dict(campaign.design_bindings),
        "case_count": len(campaign.cases),
        "cases": case_inventory,
        "launch_performed": False,
        "license_checkout_performed": False,
        "claim_scope": "deterministic translation inputs only",
    }
    manifest_path = root / "campaign.yaml"
    manifest_bytes = (
        yaml_io.dumps(plain_data(manifest), sort_keys=True) + "\n"
    ).encode("utf-8")
    manifest_path.write_bytes(manifest_bytes)
    return manifest | {
        "bundle_root": str(root),
        "manifest_path": str(manifest_path),
        "manifest_file_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
    }


__all__ = [
    "ANALYSIS_SCHEMA",
    "BRANCH_PHASE_RESIDUAL_LIMIT_DEG",
    "CAMPAIGN_SCHEMA",
    "CASE_SCHEMA",
    "CAVITY_FREQUENCY_ABS_LIMIT_HZ",
    "CouponEvidenceError",
    "EVIDENCE_SCHEMA",
    "FIT_RESIDUAL_LIMIT",
    "HydraR3DV2CouponCampaign",
    "HydraR3DV2CouponCase",
    "K_ABS_FLOOR",
    "K_RELATIVE_LIMIT",
    "PARITY_SCHEMA",
    "QE_RELATIVE_LIMIT",
    "SIDECAR_POLE_SCHEMA",
    "TouchstoneData",
    "analyze_branch_gauge_compatibility",
    "analyze_branch_map_coupon",
    "analyze_cavity_coupon",
    "analyze_external_q_coupon",
    "analyze_hydra_r3d_v2_coupon_campaign",
    "analyze_signed_k_coupon",
    "generate_hydra_r3d_v2_coupon_campaign",
    "hydra_r3d_v2_coupon_stage",
    "parse_hfss_eigenmode_csv",
    "parse_solver_touchstone",
    "write_hydra_r3d_v2_coupon_bundle",
]
