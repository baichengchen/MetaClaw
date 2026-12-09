"""Hydra-R3D v2: single-mode-port, septated three-path physical seed.

This module repairs the v1 geometry's electrically ambiguous 47.72 x 22.32 mm
input/output plenums.  Exact WR-90 reference planes feed a short, single-mode
matching guide and a finite E-plane trifurcation into three reduced-height
lanes stacked inside the original 10.16 mm WR-90 height.  The reverse structure
recombines the lanes.  The junctions are *characterized discontinuities*, not
ideal scalar circuit nodes, and therefore remain calibration blockers.

The output is deterministic, schema-valid SimIR for no-launch translation.  It
does not claim that the circuit response survives the physical mapping.  That
claim requires the coupon sequence and a fresh hash-bound HFSS run described in
``physical_spec['calibration_plan']``.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np

from .artifact_io import ENCODING

from .hydra_r3d import NODE_LABELS, R3DBox, R3DPort, canonical_sha256, hydra_r3d_spec
from .parallel_paths import ThreePathResult, synthesize_hydra6
from .spec import FilterSpec


C0_M_PER_S = 299_792_458.0
V2_SCHEMA = "metaclaw.hydra-r3d-design/2.1"
V2_GEOMETRY_SCHEMA = "metaclaw.hydra-r3d-geometry/2.1"
V2_CONSTRUCTION_SCHEMA = "metaclaw.hydra-r3d-construction-validation/2.1"
V2_STAGE_SCHEMA = "metaclaw.hydra-r3d-stage/2.1"
V2_CALIBRATION_SCHEMA = "metaclaw.hydra-r3d-calibration-plan/2.1"

PATH_NAMES = ("A", "B", "C")
PATH_MODES = (("Ax", "Ay"), ("Bx", "By"), ("Cx", "Cy"))
MODE_INDEX = {label: index for index, label in enumerate(NODE_LABELS)}


def _finite(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be a finite real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def _round(value: float) -> float:
    return round(float(value), 9)


def rectangular_waveguide_cutoff_hz(
    broad_mm: float, narrow_mm: float, m: int, n: int
) -> float:
    """Return the vacuum cutoff for rectangular-guide TE/TM index ``m,n``."""

    broad = _finite(broad_mm, "broad_mm") * 1.0e-3
    narrow = _finite(narrow_mm, "narrow_mm") * 1.0e-3
    if broad <= 0.0 or narrow <= 0.0:
        raise ValueError("waveguide dimensions must be positive")
    if isinstance(m, bool) or isinstance(n, bool) or not isinstance(m, int) or not isinstance(n, int):
        raise TypeError("mode indices must be integers")
    if m < 0 or n < 0 or (m == 0 and n == 0):
        raise ValueError("mode indices must be nonnegative and not both zero")
    return 0.5 * C0_M_PER_S * math.sqrt((m / broad) ** 2 + (n / narrow) ** 2)


def _single_mode_rectangular_contract(
    broad_mm: float,
    narrow_mm: float,
    band_hz: Sequence[float],
) -> dict[str, Any]:
    low, high = (float(item) for item in band_hz)
    te10 = rectangular_waveguide_cutoff_hz(broad_mm, narrow_mm, 1, 0)
    candidates = {
        "TE20": rectangular_waveguide_cutoff_hz(broad_mm, narrow_mm, 2, 0),
        "TE01": rectangular_waveguide_cutoff_hz(broad_mm, narrow_mm, 0, 1),
        "TE11": rectangular_waveguide_cutoff_hz(broad_mm, narrow_mm, 1, 1),
    }
    next_name, next_cutoff = min(candidates.items(), key=lambda item: item[1])
    return {
        "cross_section_mm": [_round(broad_mm), _round(narrow_mm)],
        "band_hz": [low, high],
        "dominant_mode": "TE10",
        "te10_cutoff_hz": te10,
        "next_mode": next_name,
        "next_mode_cutoff_hz": next_cutoff,
        "single_mode_over_band": te10 < low and next_cutoff > high,
        "lower_cutoff_margin_hz": low - te10,
        "upper_cutoff_margin_hz": next_cutoff - high,
    }


def _bandpass_frequency(f0_hz: float, fbw: float, omega: float) -> float:
    term = float(omega) * float(fbw)
    return float(f0_hz) * (term + math.sqrt(term * term + 4.0)) / 2.0


def _te101_length_mm(frequency_hz: float, broad_mm: float) -> float:
    broad_m = float(broad_mm) * 1.0e-3
    radicand = (2.0 * float(frequency_hz) / C0_M_PER_S) ** 2 - (1.0 / broad_m) ** 2
    if radicand <= 0.0:
        raise ValueError("target is below the TE10 guide cutoff")
    return 1.0e3 / math.sqrt(radicand)


def _cavity_mode_frequency_hz(
    broad_mm: float,
    height_mm: float,
    length_mm: float,
    m: int,
    n: int,
    p: int,
) -> float:
    """Sharp-wall rectangular-cavity seed spectrum.

    ``m`` is the broad-wall index, ``n`` the height index, and ``p`` the
    longitudinal standing-wave index.  The production seed is TE101.  Only
    ``p >= 1`` is admitted because both longitudinal end walls are PEC shorts.
    """

    if p < 1 or m < 0 or n < 0 or (m == 0 and n == 0):
        raise ValueError("invalid rectangular-cavity mode indices")
    a = broad_mm * 1.0e-3
    b = height_mm * 1.0e-3
    d = length_mm * 1.0e-3
    return 0.5 * C0_M_PER_S * math.sqrt((m / a) ** 2 + (n / b) ** 2 + (p / d) ** 2)


def _cavity_spectrum_contract(
    broad_mm: float, height_mm: float, length_mm: float, band_hz: Sequence[float]
) -> dict[str, Any]:
    modes: list[tuple[str, float]] = []
    for m in range(0, 4):
        for n in range(0, 3):
            if m == 0 and n == 0:
                continue
            for p in range(1, 4):
                modes.append(
                    (
                        f"TE{m}{n}{p}",
                        _cavity_mode_frequency_hz(
                            broad_mm, height_mm, length_mm, m, n, p
                        ),
                    )
                )
    desired = _cavity_mode_frequency_hz(broad_mm, height_mm, length_mm, 1, 0, 1)
    spurious = sorted((item for item in modes if item[0] != "TE101"), key=lambda item: item[1])
    next_name, next_frequency = spurious[0]
    return {
        "seed_mode": "TE101",
        "seed_frequency_hz": desired,
        "next_seed_mode": next_name,
        "next_seed_frequency_hz": next_frequency,
        "next_seed_above_verification_band": next_frequency > float(band_hz[1]),
        "analytic_scope": "isolated_sharp_wall_empty_cavity_only",
    }


@dataclass(frozen=True)
class HydraR3DV2Parameters:
    """Nominal construction parameters with hard reviewed bounds."""

    septum_thickness_mm: float = 1.0
    junction_match_width_mm: float = 19.0
    junction_bridge_length_mm: float = 2.4
    straight_lane_length_mm: float = 40.0
    sidecar_width_mm: float = 4.5
    adjacent_slot_x_mm: float = 3.5

    BOUNDS = {
        "septum_thickness_mm": (0.8, 1.2),
        "junction_match_width_mm": (18.0, 22.0),
        "junction_bridge_length_mm": (1.5, 4.0),
        "straight_lane_length_mm": (38.5, 55.0),
        "sidecar_width_mm": (3.0, 5.5),
        "adjacent_slot_x_mm": (2.0, 6.0),
    }

    def __post_init__(self) -> None:
        for name, (minimum, maximum) in self.BOUNDS.items():
            value = _finite(getattr(self, name), name)
            if not minimum <= value <= maximum:
                raise ValueError(f"{name} must be within [{minimum}, {maximum}] mm")

    @property
    def lane_height_mm(self) -> float:
        return (10.16 - 2.0 * self.septum_thickness_mm) / 3.0

    def to_dict(self) -> dict[str, Any]:
        return {
            name: {
                "value_mm": _round(getattr(self, name)),
                "minimum_mm": minimum,
                "maximum_mm": maximum,
            }
            for name, (minimum, maximum) in self.BOUNDS.items()
        } | {"derived_lane_height_mm": _round(self.lane_height_mm)}


def _box(
    primitive_id: str,
    role: str,
    bounds: Sequence[float],
    *,
    circuit_edge: tuple[str, str] | None = None,
    machining_access: str = "laminate_plate",
) -> R3DBox:
    if len(bounds) != 6:
        raise TypeError("bounds must contain x0,x1,y0,y1,z0,z1")
    x0, x1, y0, y1, z0, z1 = (float(item) for item in bounds)
    if not (x1 > x0 and y1 > y0 and z1 > z0):
        raise ValueError(f"{primitive_id} bounds must be strictly ordered")
    return R3DBox(
        id=primitive_id,
        role=role,
        center_mm=((x0 + x1) / 2.0, (y0 + y1) / 2.0, (z0 + z1) / 2.0),
        size_mm=(x1 - x0, y1 - y0, z1 - z0),
        circuit_edge=circuit_edge,
        machining_access=machining_access,
    )


@dataclass(frozen=True)
class HydraR3DV2Design:
    circuit_spec: Mapping[str, Any]
    circuit_matrix: tuple[tuple[float, ...], ...]
    circuit_payload: Mapping[str, Any]
    circuit_design_sha256: str
    physical_spec: Mapping[str, Any]
    boxes: tuple[R3DBox, ...]
    ports: tuple[R3DPort, ...]
    intended_contacts: tuple[tuple[str, str], ...]
    coupling_bindings: tuple[Mapping[str, Any], ...]
    geometry_parameter_refs: tuple[Mapping[str, Any], ...]
    _creation_integrity_sha256: str = field(init=False, repr=False)

    def __post_init__(self) -> None:
        matrix = np.asarray(self.circuit_matrix, dtype=float)
        if matrix.shape != (8, 8) or not np.all(np.isfinite(matrix)):
            raise ValueError("Hydra-R3D v2 requires a finite 8x8 matrix")
        if float(np.max(np.abs(matrix - matrix.T))) > 1.0e-12:
            raise ValueError("Hydra-R3D v2 matrix must be symmetric")
        if len(self.ports) != 2:
            raise ValueError("Hydra-R3D v2 requires exactly two ports")
        if len({item.id for item in self.boxes}) != len(self.boxes):
            raise ValueError("air-volume primitive IDs must be unique")
        object.__setattr__(self, "_creation_integrity_sha256", canonical_sha256(self._integrity_payload()))

    def _integrity_payload(self) -> dict[str, Any]:
        return {
            "circuit_spec": dict(self.circuit_spec),
            "circuit_matrix": [list(row) for row in self.circuit_matrix],
            "circuit_payload": dict(self.circuit_payload),
            "circuit_design_sha256": self.circuit_design_sha256,
            "physical_spec": dict(self.physical_spec),
            "boxes": [item.to_dict() for item in self.boxes],
            "ports": [item.to_dict() for item in self.ports],
            "intended_contacts": [list(item) for item in self.intended_contacts],
            "coupling_bindings": [dict(item) for item in self.coupling_bindings],
            "geometry_parameter_refs": [dict(item) for item in self.geometry_parameter_refs],
        }

    @property
    def integrity_sha256(self) -> str:
        return self._creation_integrity_sha256

    def validate_integrity(self) -> None:
        if canonical_sha256(self._integrity_payload()) != self._creation_integrity_sha256:
            raise ValueError("Hydra-R3D v2 mutated after construction")

    @property
    def geometry_payload(self) -> dict[str, Any]:
        return {
            "schema": V2_GEOMETRY_SCHEMA,
            "encoding": ENCODING,
            "design_id": "hydra-r3d-xband-v2-septated",
            "units": "mm",
            "air_void_primitives": [item.to_dict() for item in self.boxes],
            "ports": [item.to_dict() for item in self.ports],
            "intended_contacts": [list(item) for item in self.intended_contacts],
            "geometry_parameter_refs": [dict(item) for item in self.geometry_parameter_refs],
            "solver_contract": {
                "interior_material": "vacuum",
                "all_exterior_nonport_faces": "PEC",
                "port_faces": ["port_sheet_p1", "port_sheet_p2"],
                "finite_conductivity": False,
                "surface_roughness": False,
                "seam_impedance": False,
            },
        }

    @property
    def geometry_sha256(self) -> str:
        return canonical_sha256(self.geometry_payload)

    @property
    def artifact_id(self) -> str:
        return f"hydra-r3d-v2-{self.geometry_sha256[:16]}"

    def to_dict(self) -> dict[str, Any]:
        self.validate_integrity()
        return {
            "schema": V2_SCHEMA,
            "encoding": ENCODING,
            "design_id": "hydra-r3d-xband-v2-septated",
            "artifact_id": self.artifact_id,
            "circuit_spec": dict(self.circuit_spec),
            "circuit_matrix": [list(row) for row in self.circuit_matrix],
            "circuit_payload": dict(self.circuit_payload),
            "circuit_design_sha256": self.circuit_design_sha256,
            "physical_spec": dict(self.physical_spec),
            "geometry": self.geometry_payload,
            "intended_contacts": [list(item) for item in self.intended_contacts],
            "coupling_bindings": [dict(item) for item in self.coupling_bindings],
            "geometry_parameter_refs": [dict(item) for item in self.geometry_parameter_refs],
            "geometry_sha256": self.geometry_sha256,
            "design_integrity_sha256": self.integrity_sha256,
            "claim_scope": "analytic construction and no-launch solver translation only",
        }


def _parameter_spec(
    parameter_id: str,
    backend_name: str,
    value: float,
    minimum: float,
    maximum: float,
    description: str,
) -> dict[str, Any]:
    return {
        "id": parameter_id,
        "dimension": "length",
        "value": _round(value),
        "unit": "mm",
        "minimum": minimum,
        "maximum": maximum,
        "description": description,
        "backend_names": {"hfss": backend_name},
    }


def generate_hydra_r3d_v2_design(
    *,
    result: ThreePathResult | None = None,
    spec: FilterSpec | None = None,
    parameters: HydraR3DV2Parameters | None = None,
) -> HydraR3DV2Design:
    """Generate the septated three-lane physical seed without launching AEDT."""

    chosen_spec = hydra_r3d_spec() if spec is None else spec
    chosen = parameters or HydraR3DV2Parameters()
    if result is None:
        result = synthesize_hydra6(spec=chosen_spec, n_starts=1)
    result.validate_integrity()
    if not result.exact:
        raise ValueError("v2 generation requires the promoted circuit-exact Hydra matrix")
    if chosen_spec.order != 6 or chosen_spec.topology != "parallel_3x2_6":
        raise ValueError("v2 requires order-6 parallel_3x2_6")
    if abs(float(chosen_spec.f0_hz) - 10.0e9) > 1.0:
        raise ValueError("v2 is bound to the reviewed 10 GHz X-band seed")

    matrix = np.asarray(result.M, dtype=float)
    fbw = float(chosen_spec.bw_hz) / float(chosen_spec.f0_hz)
    band_hz = (8.5e9, 11.8e9)
    broad = 22.86
    total_height = 10.16
    lane_height = chosen.lane_height_mm
    septum = chosen.septum_thickness_mm
    layers = {
        "A": (0.0, lane_height),
        "B": (lane_height + septum, 2.0 * lane_height + septum),
        "C": (2.0 * (lane_height + septum), total_height),
    }

    cavity_lengths: dict[str, float] = {}
    cavity_frequencies: dict[str, float] = {}
    normalized_detunings: dict[str, float] = {}
    for mode in NODE_LABELS[1:-1]:
        omega = -float(matrix[MODE_INDEX[mode], MODE_INDEX[mode]])
        frequency = _bandpass_frequency(chosen_spec.f0_hz, fbw, omega)
        normalized_detunings[mode] = omega
        cavity_frequencies[mode] = frequency
        cavity_lengths[mode] = _round(_te101_length_mm(frequency, broad))

    source_widths = {"A": 3.0, "B": 10.5, "C": 7.5}
    internal_widths = {"A": 10.0, "B": 8.5, "C": 4.5}
    load_widths = {"A": 10.0, "B": 1.2, "C": 8.5}
    aperture_bounds = {
        "source": (0.8, 14.0),
        "internal": (1.0, 16.0),
        "load": (0.6, 16.0),
    }

    boxes: list[R3DBox] = []
    contacts: set[tuple[str, str]] = set()
    bindings: list[dict[str, Any]] = []
    parameter_refs: list[dict[str, Any]] = []
    solver_parameters: list[dict[str, Any]] = []

    def add_contact(a: str, b: str) -> None:
        contacts.add(tuple(sorted((a, b))))

    def add_box(item: R3DBox) -> None:
        boxes.append(item)

    def bind_width(
        primitive_id: str,
        parameter_id: str,
        backend_name: str,
        value: float,
        bounds: tuple[float, float],
        description: str,
        *,
        axis: int = 1,
    ) -> None:
        parameter_refs.append(
            {"primitive_id": primitive_id, "size_axis": axis, "parameter_id": parameter_id}
        )
        solver_parameters.append(
            _parameter_spec(parameter_id, backend_name, value, bounds[0], bounds[1], description)
        )

    def add_binding(
        edge: tuple[str, str],
        feature_id: str,
        feature_ids: Sequence[str],
        feature_kind: str,
        coupon_id: str,
    ) -> None:
        i, j = MODE_INDEX[edge[0]], MODE_INDEX[edge[1]]
        value = float(matrix[i, j])
        terminal = "S" in edge or "L" in edge
        target = (
            {"target_kind": "external_quality_factor", "target_qe_seed": 1.0 / (fbw * value * value)}
            if terminal
            else {
                "target_kind": "resonator_coupling",
                "physical_bandpass_k_seed": fbw * value,
                "physical_bandpass_abs_k_seed": fbw * abs(value),
            }
        )
        bindings.append(
            {
                "circuit_edge": list(edge),
                "normalized_matrix_value": value,
                **target,
                "feature_id": feature_id,
                "feature_ids": list(feature_ids),
                "feature_kind": feature_kind,
                "calibration_coupon_id": coupon_id,
                "calibrated": False,
                "fullwave_verified": False,
                "sign_contract": "extract signed coupling up to diagonal gauge and preserve cycle parity",
            }
        )

    source_iris_x0, source_iris_x1 = -2.2, 0.2
    lane_x0 = source_iris_x0 + 0.2 - chosen.straight_lane_length_mm
    bridge_x1 = lane_x0 + 0.2
    bridge_x0 = bridge_x1 - chosen.junction_bridge_length_mm
    input_lead_end = bridge_x0 + 0.2
    input_port_x = input_lead_end - 25.0

    add_box(_box("air_input_lead", "wr90_single_mode_input_lead", [input_port_x, input_lead_end, -11.43, 11.43, 0.0, 10.16], machining_access="through_port"))
    add_box(_box("air_input_match", "single_mode_trifurcation_bridge", [bridge_x0, bridge_x1, -chosen.junction_match_width_mm / 2.0, chosen.junction_match_width_mm / 2.0, 0.0, 10.16], machining_access="laminate_stack_end"))
    add_contact("air_input_lead", "air_input_match")
    bind_width("air_input_match", "InputMatchWidth", "v2_in_match_w", chosen.junction_match_width_mm, HydraR3DV2Parameters.BOUNDS["junction_match_width_mm"], "Input trifurcation matching-guide broad width")

    path_records: dict[str, dict[str, Any]] = {}
    for path, (first, second) in zip(PATH_NAMES, PATH_MODES):
        z0, z1 = layers[path]
        first_x0 = 0.0
        first_x1 = cavity_lengths[first]
        second_x0 = first_x1 + 2.0
        second_x1 = second_x0 + cavity_lengths[second]
        lane_id = f"air_{path.lower()}_divider_lane"
        source_id = f"air_{path.lower()}_source_iris"
        first_id = f"air_{path.lower()}1_cavity"
        internal_id = f"air_{path.lower()}_internal_iris"
        second_id = f"air_{path.lower()}2_cavity"
        load_id = f"air_{path.lower()}_load_iris"
        output_id = f"air_{path.lower()}_combiner_lane"

        add_box(_box(lane_id, "reduced_height_single_mode_divider_lane", [lane_x0, source_iris_x0 + 0.2, -11.43, 11.43, z0, z1]))
        add_box(_box(source_id, "source_external_q_iris", [source_iris_x0, source_iris_x1, -source_widths[path] / 2.0, source_widths[path] / 2.0, z0, z1], circuit_edge=("S", first)))
        add_box(_box(first_id, "reduced_height_te101_cavity", [first_x0, first_x1, -11.43, 11.43, z0, z1]))
        add_box(_box(internal_id, "inter_resonator_iris", [first_x1 - 0.2, second_x0 + 0.2, -internal_widths[path] / 2.0, internal_widths[path] / 2.0, z0, z1], circuit_edge=(first, second)))
        add_box(_box(second_id, "reduced_height_te101_cavity", [second_x0, second_x1, -11.43, 11.43, z0, z1]))
        add_box(_box(load_id, "load_external_q_iris", [second_x1 - 0.2, second_x1 + 2.2, -load_widths[path] / 2.0, load_widths[path] / 2.0, z0, z1], circuit_edge=(second, "L")))

        add_contact("air_input_match", lane_id)
        add_contact(lane_id, source_id)
        add_contact(source_id, first_id)
        add_contact(first_id, internal_id)
        add_contact(internal_id, second_id)
        add_contact(second_id, load_id)

        bind_width(source_id, f"{path}SourceIrisWidth", f"v2_{path.lower()}_src_w", source_widths[path], aperture_bounds["source"], f"Path {path} source external-Q iris width")
        bind_width(internal_id, f"{path}InternalIrisWidth", f"v2_{path.lower()}_int_w", internal_widths[path], aperture_bounds["internal"], f"Path {path} inter-resonator iris width")
        bind_width(load_id, f"{path}LoadIrisWidth", f"v2_{path.lower()}_load_w", load_widths[path], aperture_bounds["load"], f"Path {path} load external-Q iris width")

        add_binding(("S", first), source_id, ("air_input_lead", "air_input_match", lane_id, source_id), "characterized_trifurcation_lane_and_source_iris", f"coupon_qe_source_{path.lower()}")
        add_binding((first, second), internal_id, (internal_id,), "reduced_height_inter_resonator_iris", f"coupon_k_{first.lower()}_{second.lower()}")
        add_binding((second, "L"), load_id, (load_id, output_id, "air_output_match", "air_output_lead"), "load_iris_lane_and_characterized_recombiner", f"coupon_qe_load_{path.lower()}")
        path_records[path] = {
            "first": first_id,
            "second": second_id,
            "load": load_id,
            "output": output_id,
            "second_bounds_x": (second_x0, second_x1),
            "output_start": second_x1 + 2.0,
        }

    common_second_x0 = max(item["second_bounds_x"][0] for item in path_records.values())
    common_second_x1 = min(item["second_bounds_x"][1] for item in path_records.values())
    if common_second_x1 - common_second_x0 < 10.0:
        raise ValueError("second-cavity overlap is too short for reviewed cross-coupling placement")
    cross_center = (common_second_x0 + common_second_x1) / 2.0

    adjacent_crosses = (
        ("Ay", "By", "air_cross_ay_by", cross_center - 4.0, layers["A"][1], layers["B"][0]),
        ("By", "Cy", "air_cross_by_cy", cross_center + 4.0, layers["B"][1], layers["C"][0]),
    )
    for lower, upper, feature_id, x_center, lower_top, upper_bottom in adjacent_crosses:
        add_box(_box(feature_id, "adjacent_layer_cross_coupling_slot", [x_center - chosen.adjacent_slot_x_mm / 2.0, x_center + chosen.adjacent_slot_x_mm / 2.0, -2.5, 2.5, lower_top - 0.2, upper_bottom + 0.2], circuit_edge=(lower, upper), machining_access="removable_septum_shim"))
        add_contact(path_records[lower[0]]["second"], feature_id)
        add_contact(path_records[upper[0]]["second"], feature_id)
        parameter_id = f"{lower}{upper}SlotX"
        bind_width(feature_id, parameter_id, f"v2_{lower.lower()}_{upper.lower()}_slot_x", chosen.adjacent_slot_x_mm, HydraR3DV2Parameters.BOUNDS["adjacent_slot_x_mm"], f"Adjacent-layer {lower}-{upper} coupling-slot x length", axis=0)
        add_binding((lower, upper), feature_id, (feature_id,), "adjacent_layer_broad_wall_slot", f"coupon_k_{lower.lower()}_{upper.lower()}")

    side_w = chosen.sidecar_width_mm
    tap_y0, tap_y1 = 11.23, 12.63
    riser_y0, riser_y1 = 12.43, 12.43 + side_w
    tap_x0, tap_x1 = cross_center - side_w / 2.0, cross_center + side_w / 2.0
    a_z0, a_z1 = layers["A"]
    c_z0, c_z1 = layers["C"]
    a_tap = "air_cross_ay_cy_a_tap"
    riser = "air_cross_ay_cy_sidecar"
    c_tap = "air_cross_ay_cy_c_tap"
    add_box(_box(a_tap, "nonadjacent_sidecar_tap", [tap_x0, tap_x1, tap_y0, tap_y1, a_z0 + 0.8, a_z1 - 0.8], circuit_edge=("Ay", "Cy"), machining_access="lane_a_plate_side"))
    add_box(_box(riser, "below_cutoff_nonadjacent_sidecar", [tap_x0, tap_x1, riser_y0, riser_y1, a_z0 + 0.8, c_z1 - 0.8], circuit_edge=("Ay", "Cy"), machining_access="stack_edge_drill_and_broach"))
    add_box(_box(c_tap, "nonadjacent_sidecar_tap", [tap_x0, tap_x1, tap_y0, tap_y1, c_z0 + 0.8, c_z1 - 0.8], circuit_edge=("Ay", "Cy"), machining_access="lane_c_plate_side"))
    add_contact(path_records["A"]["second"], a_tap)
    add_contact(a_tap, riser)
    add_contact(riser, c_tap)
    add_contact(c_tap, path_records["C"]["second"])
    add_binding(("Ay", "Cy"), riser, (a_tap, riser, c_tap), "outside_b_lane_below_cutoff_sidecar", "coupon_k_ay_cy_sidecar")

    max_output_start = max(float(item["output_start"]) for item in path_records.values())
    output_bridge_x0 = max_output_start + chosen.straight_lane_length_mm
    output_bridge_x1 = output_bridge_x0 + chosen.junction_bridge_length_mm
    output_port_x = output_bridge_x1 + 25.0
    for path in PATH_NAMES:
        z0, z1 = layers[path]
        output_id = path_records[path]["output"]
        add_box(_box(output_id, "reduced_height_single_mode_combiner_lane", [path_records[path]["output_start"], output_bridge_x0 + 0.2, -11.43, 11.43, z0, z1]))
        add_contact(path_records[path]["load"], output_id)

    add_box(_box("air_output_match", "single_mode_recombination_bridge", [output_bridge_x0, output_bridge_x1, -chosen.junction_match_width_mm / 2.0, chosen.junction_match_width_mm / 2.0, 0.0, 10.16], machining_access="laminate_stack_end"))
    add_box(_box("air_output_lead", "wr90_single_mode_output_lead", [output_bridge_x1 - 0.2, output_port_x, -11.43, 11.43, 0.0, 10.16], machining_access="through_port"))
    for path in PATH_NAMES:
        add_contact(path_records[path]["output"], "air_output_match")
    add_contact("air_output_match", "air_output_lead")
    bind_width("air_output_match", "OutputMatchWidth", "v2_out_match_w", chosen.junction_match_width_mm, HydraR3DV2Parameters.BOUNDS["junction_match_width_mm"], "Output recombination matching-guide broad width")

    ports = (
        R3DPort("P1", input_port_x, (0.0, 5.08), (22.86, 10.16), ((input_port_x, 0.0, 0.0), (input_port_x, 0.0, 10.16)), "-x"),
        R3DPort("P2", output_port_x, (0.0, 5.08), (22.86, 10.16), ((output_port_x, 0.0, 0.0), (output_port_x, 0.0, 10.16)), "+x"),
    )

    zero_frequencies = [_bandpass_frequency(chosen_spec.f0_hz, fbw, float(item)) for item in chosen_spec.tx_zeros]
    port_contract = _single_mode_rectangular_contract(22.86, 10.16, band_hz)
    lane_contract = _single_mode_rectangular_contract(22.86, lane_height, band_hz)
    match_contract = _single_mode_rectangular_contract(chosen.junction_match_width_mm, 10.16, band_hz)
    worst_match_contracts = [
        _single_mode_rectangular_contract(width, 10.16, band_hz)
        for width in HydraR3DV2Parameters.BOUNDS["junction_match_width_mm"]
    ]
    sidecar_cutoff_at_max = rectangular_waveguide_cutoff_hz(
        HydraR3DV2Parameters.BOUNDS["sidecar_width_mm"][1],
        HydraR3DV2Parameters.BOUNDS["sidecar_width_mm"][1],
        1,
        0,
    )
    te20_cutoff = rectangular_waveguide_cutoff_hz(22.86, lane_height, 2, 0)
    alpha_te20 = (2.0 * math.pi / C0_M_PER_S) * math.sqrt(te20_cutoff**2 - band_hz[1] ** 2)
    te20_decay_db = 20.0 * math.log10(math.exp(-alpha_te20 * chosen.straight_lane_length_mm * 1.0e-3))
    cavity_records = []
    for mode in NODE_LABELS[1:-1]:
        spectrum = _cavity_spectrum_contract(broad, lane_height, cavity_lengths[mode], band_hz)
        cavity_records.append(
            {
                "mode": mode,
                "physical_id": f"air_{mode[0].lower()}{1 if mode[1] == 'x' else 2}_cavity",
                "seed_mode": "TE101",
                "normalized_detuning_omega": normalized_detunings[mode],
                "target_frequency_hz": cavity_frequencies[mode],
                "broad_mm": broad,
                "height_mm": lane_height,
                "length_mm": cavity_lengths[mode],
                "spectrum": spectrum,
                "calibrated": False,
            }
        )

    cutoff_contract = {
        "vacuum_speed_m_per_s": C0_M_PER_S,
        "verification_band_hz": list(band_hz),
        "port_wr90": port_contract,
        "reduced_height_lanes": lane_contract,
        "matching_bridges_nominal": match_contract,
        "matching_bridge_bounds_all_single_mode": all(item["single_mode_over_band"] for item in worst_match_contracts),
        "matching_bridge_bound_contracts": worst_match_contracts,
        "sidecar": {
            "maximum_cross_section_mm": [HydraR3DV2Parameters.BOUNDS["sidecar_width_mm"][1]] * 2,
            "first_mode_cutoff_hz": sidecar_cutoff_at_max,
            "minimum_required_cutoff_hz": 14.75e9,
            "below_cutoff_gate_passed": sidecar_cutoff_at_max > 14.75e9,
            "loaded_resonant_tunneling_still_requires_coupon": True,
            "minimum_end_and_tap_ligament_mm": 0.8,
        },
        "lane_te20_evanescent_decay": {
            "frequency_hz": band_hz[1],
            "straight_length_mm": chosen.straight_lane_length_mm,
            "amplitude_decay_db": te20_decay_db,
            "external_q_coupon_includes_full_lane_and_junction": True,
        },
        "cavities": cavity_records,
    }

    calibration_plan = {
        "schema": V2_CALIBRATION_SCHEMA,
        "encoding": ENCODING,
        "status": "required_not_run",
        "promotion_order": [
            "isolated_cavity_frequency_and_self_detuning",
            "four_port_input_trifurcation_complex_branch_map",
            "four_port_output_recombiner_reciprocity_map",
            "six_external_q_end_to_end_lane_coupons",
            "six_resonator_pair_signed_k_coupons",
            "assembled_pec_two_port_tuning",
            "mesh_and_sweep_convergence",
            "finite_conductivity_seam_and_tolerance_campaign",
        ],
        "divider_combiner_coupon": {
            "ports": "one WR90 TE10 plus three reduced-height TE10 lanes",
            "band_hz": list(band_hz),
            "extract": ["complex branch amplitudes", "relative phases", "input match", "group delay", "rational poles"],
            "admission": {
                "unmodeled_poles_in_band": 0,
                "fit_complex_residual_max": 0.02,
                "branch_map_used_in_external_q_inverse_model": True,
            },
        },
        "pair_coupon_requirements": {
            "edges": [list(item["circuit_edge"]) for item in bindings if item["target_kind"] == "resonator_coupling"],
            "extract_loaded_self_detuning": True,
            "signed_coupling_up_to_diagonal_gauge": True,
            "cycle_parity_must_match_circuit": True,
            "abs_k_error_rule": "max(0.0005, 0.03*abs(target_k))",
            "per_edge_abs_k_error_max": {
                "-".join(item["circuit_edge"]): max(0.0005, 0.03 * abs(float(item["physical_bandpass_k_seed"])))
                for item in bindings
                if item["target_kind"] == "resonator_coupling"
            },
        },
        "external_q_coupon_requirements": {
            "edges": [list(item["circuit_edge"]) for item in bindings if item["target_kind"] == "external_quality_factor"],
            "includes_complete_junction_match_lane_and_iris": True,
            "relative_qe_error_max": 0.05,
        },
        "output_phase_gauge_compatibility_gate": {
            "independent_physical_phase_trims_present": False,
            "method": "deembed the three combiner lanes, search the allowed diagonal mode gauge, and compare complex branch phases plus all coupling-cycle invariants",
            "maximum_branch_phase_residual_deg": 3.0,
            "cycle_parity_must_match": True,
            "failure_action": "reject this geometry family before assembled scientific promotion; do not absorb the error into a scalar coupling fit",
        },
        "sidecar_specific_gate": {
            "must_not_contact": ["Bx", "By", "input feed", "output feed"],
            "unmodeled_loaded_poles_in_band": 0,
            "signed_Ay_Cy_k_extracted": True,
        },
        "not_a_guarantee": "coupon admission is necessary but assembled-model HFSS convergence remains required",
    }

    bounds = [item.bounds_mm for item in boxes]
    envelope_low = [min(item[0][axis] for item in bounds) for axis in range(3)]
    envelope_high = [max(item[1][axis] for item in bounds) for axis in range(3)]
    circuit_payload = result.to_payload()
    circuit_spec = {
        "f0_hz": float(chosen_spec.f0_hz),
        "bw_hz": float(chosen_spec.bw_hz),
        "fractional_bandwidth": fbw,
        "order": 6,
        "return_loss_db": float(chosen_spec.return_loss_db),
        "tx_zeros_normalized": [float(item) for item in chosen_spec.tx_zeros],
        "tx_zero_frequencies_hz": zero_frequencies,
        "topology": chosen_spec.topology,
        "circuit_exact": True,
        "dense_complex_residual": float(result.residual),
    }
    physical_spec = {
        "schema": "metaclaw.hydra-r3d-physical-spec/2.1",
        "encoding": ENCODING,
        "architecture": "wr90__single_mode_bridge__e_plane_trifurcation__three_reduced_height_2_cavity_lanes__recombination__wr90",
        "topology_preserved": {
            "one_to_three": True,
            "parallel_two_resonator_paths": ["Ax-Ay", "Bx-By", "Cx-Cy"],
            "three_to_one": True,
            "cross_couplings": ["Ay-By", "Ay-Cy", "By-Cy"],
        },
        "parameters": chosen.to_dict(),
        "solver_parameters": solver_parameters,
        "compound_rebuild_parameters": {
            "cavity_length_delta_mm": {"minimum": -1.5, "maximum": 1.5, "reason": "downstream positions must rebuild together"},
            "septum_thickness_mm": {"minimum": 0.8, "maximum": 1.2, "reason": "all layer frames must rebuild together"},
            "sidecar_width_mm": {"minimum": 3.0, "maximum": 5.5, "reason": "both cavity taps and the exterior riser must rebuild together"},
            "junction_bridge_length_mm": {"minimum": 1.5, "maximum": 4.0, "reason": "lead, bridge, and lane frames must rebuild together"},
            "straight_lane_length_mm": {"minimum": 38.5, "maximum": 55.0, "reason": "port and junction frames must rebuild together; minimum retains about 40 dB TE20 evanescent decay at 11.8 GHz"},
        },
        "layers": {key: [_round(value) for value in values] for key, values in layers.items()},
        "envelope": {
            "air_origin_mm": [_round(item) for item in envelope_low],
            "air_size_mm": [_round(envelope_high[axis] - envelope_low[axis]) for axis in range(3)],
        },
        "ports": {
            "count": 2,
            "reference_plane": "exact_WR90_end_face",
            "requested_modes_each": 1,
            "reported_mode": "TE10",
            "characteristic_impedance": "Zpi",
            "renormalize": False,
            "touchstone_port_count": 2,
        },
        "mode_contract": cutoff_contract,
        "cavities": cavity_records,
        "calibration_plan": calibration_plan,
        "materials_and_boundaries": {
            "interior": "vacuum",
            "all_exterior_nonport_air_faces": "ideal PEC",
            "port_faces": ["P1", "P2"],
            "radiation_boundary": False,
            "finite_conductivity_run_required_later": True,
        },
        "manufacturing": {
            "concept": "seven_piece_precision_laminate_split_block",
            "parts": ["bottom cover", "lane A plate", "septum AB shim", "lane B plate", "septum BC shim", "lane C plate", "top cover"],
            "alignment": "dowel_pins_and_bolted_perimeter",
            "minimum_wall_mm": 0.8,
            "dimensional_tolerance_mm": 0.025,
            "cam_validated": False,
            "seam_loss_validated": False,
        },
        "sweep_contract": {
            "wide": {"start_hz": band_hz[0], "stop_hz": band_hz[1], "spacing_hz": 5.0e6, "type": "Discrete"},
            "notch_refinement": {"half_span_hz": 50.0e6, "spacing_hz": 0.5e6, "max_verification_spacing_hz": 0.51e6, "targets_hz": zero_frequencies, "type": "Discrete"},
        },
        "mesh_contract": {
            "policy_id": "hydra-r3d-v2-preunion-feature-mesh-v1",
            "global_air_max_mm": 2.0,
            "junction_max_mm": 0.25,
            "ordinary_iris_max_mm": 0.20,
            "cross_coupling_max_mm": 0.15,
            "basis_order": 1,
            "max_delta_s": 0.005,
            "minimum_passes": 2,
            "minimum_converged_passes": 2,
            "maximum_passes": 12,
            "percent_refinement": 20.0,
            "maximum_elements": None,
            "native_named_selection_readback_required": True,
        },
        "performance_verified": False,
        "known_residual_risks": [
            "finite trifurcations can add frequency-dependent phase or an unmodeled pole",
            "reduced height increases conductor loss and seam sensitivity",
            "below-cutoff sidecar can support loaded resonant tunneling despite its isolated cutoff",
            "apertures detune cavities and coupling signs require gauge-aware extraction",
        ],
    }

    return HydraR3DV2Design(
        circuit_spec=circuit_spec,
        circuit_matrix=tuple(tuple(float(value) for value in row) for row in matrix),
        circuit_payload=circuit_payload,
        circuit_design_sha256=canonical_sha256(circuit_payload),
        physical_spec=physical_spec,
        boxes=tuple(boxes),
        ports=ports,
        intended_contacts=tuple(sorted(contacts)),
        coupling_bindings=tuple(bindings),
        geometry_parameter_refs=tuple(parameter_refs),
    )


def _boxes_contact(a: R3DBox, b: R3DBox, tolerance_mm: float = 1.0e-8) -> bool:
    a_low, a_high = a.bounds_mm
    b_low, b_high = b.bounds_mm
    overlaps = [min(a_high[i], b_high[i]) - max(a_low[i], b_low[i]) for i in range(3)]
    if any(value < -tolerance_mm for value in overlaps):
        return False
    return sum(value > tolerance_mm for value in overlaps) >= 2


def _actual_contacts(boxes: Sequence[R3DBox]) -> set[tuple[str, str]]:
    result: set[tuple[str, str]] = set()
    for index, a in enumerate(boxes):
        for b in boxes[index + 1 :]:
            if _boxes_contact(a, b):
                result.add(tuple(sorted((a.id, b.id))))
    return result


def validate_hydra_r3d_v2_construction(design: HydraR3DV2Design) -> dict[str, Any]:
    """Run deterministic analytic/topological gates; never infer EM performance."""

    checks: list[dict[str, Any]] = []

    def record(check_id: str, passed: bool, evidence: Any) -> None:
        checks.append({"id": check_id, "passed": bool(passed), "evidence": evidence})

    try:
        design.validate_integrity()
        integrity = True
    except ValueError as exc:
        integrity = False
        integrity_evidence: Any = str(exc)
    else:
        integrity_evidence = design.integrity_sha256
    record("design_creation_integrity_recomputes", integrity, integrity_evidence)

    matrix = np.asarray(design.circuit_matrix, dtype=float)
    record("circuit_exact_and_symmetric", bool(design.circuit_spec.get("circuit_exact")) and float(design.circuit_spec.get("dense_complex_residual", 1.0)) < 1.0e-6 and float(np.max(np.abs(matrix - matrix.T))) <= 1.0e-12, {"residual": design.circuit_spec.get("dense_complex_residual")})
    record("unique_primitive_ids", len({item.id for item in design.boxes}) == len(design.boxes), len(design.boxes))
    record("all_air_primitives_positive", all(all(value > 0.0 for value in item.size_mm) for item in design.boxes), [item.to_dict() for item in design.boxes])

    actual = _actual_contacts(design.boxes)
    intended = set(design.intended_contacts)
    record("all_and_only_intended_contacts_exist", actual == intended, {"missing": sorted(intended - actual), "unexpected": sorted(actual - intended), "count": len(actual)})

    adjacency = {item.id: set() for item in design.boxes}
    for a, b in actual:
        adjacency[a].add(b)
        adjacency[b].add(a)
    visited: set[str] = set()
    pending = ["air_input_lead"]
    while pending:
        current = pending.pop()
        if current in visited:
            continue
        visited.add(current)
        pending.extend(adjacency[current] - visited)
    record("air_network_connected", visited == set(adjacency), {"visited": len(visited), "total": len(adjacency), "missing": sorted(set(adjacency) - visited)})

    port_contract = design.physical_spec["mode_contract"]["port_wr90"]
    lane_contract = design.physical_spec["mode_contract"]["reduced_height_lanes"]
    match_contract = design.physical_spec["mode_contract"]["matching_bridges_nominal"]
    record("exact_two_single_mode_te10_ports", len(design.ports) == 2 and design.physical_spec["ports"]["requested_modes_each"] == 1 and design.physical_spec["ports"]["touchstone_port_count"] == 2 and port_contract["single_mode_over_band"], {"ports": [item.to_dict() for item in design.ports], "cutoff": port_contract})
    record("all_uniform_feed_regions_single_mode", lane_contract["single_mode_over_band"] and match_contract["single_mode_over_band"] and design.physical_spec["mode_contract"]["matching_bridge_bounds_all_single_mode"], {"lane": lane_contract, "match": match_contract})
    record("no_overmoded_common_plenum", not any("manifold" in item.role or "plenum" in item.role for item in design.boxes) and all(item.role not in {"one_to_three_divider", "three_to_one_recombiner"} for item in design.boxes), [item.role for item in design.boxes])

    input_lead = next(item for item in design.boxes if item.id == "air_input_lead")
    output_lead = next(item for item in design.boxes if item.id == "air_output_lead")
    port_faces_match = (
        design.ports[0].x_mm == input_lead.bounds_mm[0][0]
        and design.ports[1].x_mm == output_lead.bounds_mm[1][0]
        and all(item.size_yz_mm == (22.86, 10.16) and item.center_yz_mm == (0.0, 5.08) for item in design.ports)
    )
    record("port_sheets_match_only_wr90_end_faces", port_faces_match, [item.to_dict() for item in design.ports])

    sidecar_ids = {"air_cross_ay_cy_a_tap", "air_cross_ay_cy_sidecar", "air_cross_ay_cy_c_tap"}
    sidecar_contacts = {pair for pair in actual if sidecar_ids.intersection(pair)}
    allowed_sidecar = {
        tuple(sorted(pair))
        for pair in (
            ("air_a2_cavity", "air_cross_ay_cy_a_tap"),
            ("air_cross_ay_cy_a_tap", "air_cross_ay_cy_sidecar"),
            ("air_cross_ay_cy_sidecar", "air_cross_ay_cy_c_tap"),
            ("air_cross_ay_cy_c_tap", "air_c2_cavity"),
        )
    }
    record("ay_cy_sidecar_avoids_b_and_feeds", sidecar_contacts == allowed_sidecar and design.physical_spec["mode_contract"]["sidecar"]["below_cutoff_gate_passed"], {"contacts": sorted(sidecar_contacts), "cutoff": design.physical_spec["mode_contract"]["sidecar"]})

    active_edges = {
        tuple(sorted((NODE_LABELS[i], NODE_LABELS[j])))
        for i in range(8)
        for j in range(i + 1, 8)
        if abs(float(matrix[i, j])) > 1.0e-10
    }
    binding_edges = [tuple(sorted(item["circuit_edge"])) for item in design.coupling_bindings]
    values_match = True
    for item in design.coupling_bindings:
        a, b = item["circuit_edge"]
        values_match &= abs(float(item["normalized_matrix_value"]) - float(matrix[MODE_INDEX[a], MODE_INDEX[b]])) <= 1.0e-12
    record("every_circuit_edge_has_one_uncalibrated_binding", set(binding_edges) == active_edges and len(binding_edges) == len(set(binding_edges)) == 12 and values_match and all(not item["calibrated"] and not item["fullwave_verified"] for item in design.coupling_bindings), {"active": sorted(active_edges), "bound": sorted(binding_edges)})

    cavity_contracts = design.physical_spec["mode_contract"]["cavities"]
    record("isolated_cavity_seed_modes_separated_from_sweep", all(item["spectrum"]["next_seed_above_verification_band"] for item in cavity_contracts), [{"mode": item["mode"], **item["spectrum"]} for item in cavity_contracts])
    record("sidecar_cutoff_and_loaded_pole_gate_present", design.physical_spec["mode_contract"]["sidecar"]["first_mode_cutoff_hz"] > 14.75e9 and design.physical_spec["mode_contract"]["sidecar"]["loaded_resonant_tunneling_still_requires_coupon"] and design.physical_spec["calibration_plan"]["sidecar_specific_gate"]["unmodeled_loaded_poles_in_band"] == 0, {"mode": design.physical_spec["mode_contract"]["sidecar"], "coupon": design.physical_spec["calibration_plan"]["sidecar_specific_gate"]})
    record("straight_lane_controls_junction_evanescence", design.physical_spec["mode_contract"]["lane_te20_evanescent_decay"]["straight_length_mm"] >= 38.5 and design.physical_spec["mode_contract"]["lane_te20_evanescent_decay"]["amplitude_decay_db"] <= -40.0 and design.physical_spec["mode_contract"]["lane_te20_evanescent_decay"]["external_q_coupon_includes_full_lane_and_junction"], design.physical_spec["mode_contract"]["lane_te20_evanescent_decay"])
    gauge_gate = design.physical_spec["calibration_plan"]["output_phase_gauge_compatibility_gate"]
    record("output_lane_phase_gauge_gate_is_explicit", gauge_gate["maximum_branch_phase_residual_deg"] <= 3.0 and gauge_gate["cycle_parity_must_match"] and "reject" in gauge_gate["failure_action"], gauge_gate)
    materials = design.physical_spec["materials_and_boundaries"]
    record("vacuum_and_pec_contract_explicit", materials["interior"] == "vacuum" and materials["all_exterior_nonport_air_faces"] == "ideal PEC" and materials["port_faces"] == ["P1", "P2"] and materials["radiation_boundary"] is False, materials)
    record("mesh_and_discrete_sweep_contract_complete", design.physical_spec["sweep_contract"]["wide"]["type"] == "Discrete" and design.physical_spec["sweep_contract"]["notch_refinement"]["type"] == "Discrete" and len(design.physical_spec["sweep_contract"]["notch_refinement"]["targets_hz"]) == 4 and design.physical_spec["mesh_contract"]["maximum_elements"] is None and design.physical_spec["mesh_contract"]["native_named_selection_readback_required"], {"sweep": design.physical_spec["sweep_contract"], "mesh": design.physical_spec["mesh_contract"]})
    record("coupon_calibration_is_mandatory_and_unrun", design.physical_spec["calibration_plan"]["status"] == "required_not_run" and len(design.physical_spec["calibration_plan"]["promotion_order"]) == 8 and design.physical_spec["performance_verified"] is False, design.physical_spec["calibration_plan"])

    blockers = [item["id"] for item in checks if not item["passed"]]
    payload = {
        "schema": V2_CONSTRUCTION_SCHEMA,
        "encoding": ENCODING,
        "artifact_id": design.artifact_id,
        "geometry_sha256": design.geometry_sha256,
        "passed": not blockers,
        "checks": checks,
        "blockers": blockers,
        "claims": {
            "analytic_cutoff_checked": not blockers,
            "topology_and_connectivity_checked": not blockers,
            "electromagnetic_performance_validated": False,
            "hfss_run": "not_run",
        },
    }
    payload["validation_sha256"] = canonical_sha256(payload)
    return payload


def _simir_box_size(design: HydraR3DV2Design, box: R3DBox) -> list[Any]:
    size: list[Any] = list(box.size_mm)
    for item in design.geometry_parameter_refs:
        if item["primitive_id"] == box.id:
            size[int(item["size_axis"])] = {"parameter_id": item["parameter_id"]}
    return size


def hydra_r3d_v2_simir(
    design: HydraR3DV2Design, *, profile: str = "production"
) -> dict[str, Any]:
    """Lower v2 to the exact production or non-promoting diagnostic profile."""

    if profile == "diagnostic":
        return hydra_r3d_v2_diagnostic_simir(design)
    if profile != "production":
        raise ValueError("profile must be exactly 'production' or 'diagnostic'")

    construction = validate_hydra_r3d_v2_construction(design)
    if not construction["passed"]:
        raise ValueError(f"Hydra-R3D v2 construction failed: {construction['blockers']}")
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
    for box in design.boxes:
        frame_id = f"frame_{box.id}"
        frames.append(
            {
                "id": frame_id,
                "parent": "world",
                "transform": {
                    "translation": list(box.center_mm),
                    "rotation": {"kind": "euler_xyz", "value": [0.0, 0.0, 0.0]},
                    "scale": [1.0, 1.0, 1.0],
                },
            }
        )
        nodes.append(
            {
                "id": box.id,
                "kind": "fixture",
                "label": box.id,
                "semantic_tags": ["hydra_r3d_v2", "air_void", box.role],
                "frame": frame_id,
                "geometry": {"kind": "box", "parameters": {"size": _simir_box_size(design, box)}},
                "material_slots": [{"slot": "bulk", "material_id": "vacuum"}],
            }
        )
    for port in design.ports:
        frame_id = f"frame_port_{port.id.lower()}"
        node_id = f"port_sheet_{port.id.lower()}"
        frames.append(
            {
                "id": frame_id,
                "parent": "world",
                "transform": {
                    "translation": [port.x_mm, port.center_yz_mm[0], port.center_yz_mm[1]],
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
                "semantic_tags": ["hydra_r3d_v2", "exact_wr90_wave_port", port.outward_normal],
                "frame": frame_id,
                "geometry": {"kind": "plane", "parameters": {"orientation": "YZ", "size": list(port.size_yz_mm)}},
                "material_slots": [],
            }
        )

    root_id = "air_input_lead"
    relations = [
        {
            "id": f"union_{index:02d}_{box.id}",
            "kind": "boolean_union",
            "source": box.id,
            "target": root_id,
            "properties": {"keep_originals": False},
        }
        for index, box in enumerate(design.boxes)
        if box.id != root_id
    ]
    excitations = []
    for index, port in enumerate(design.ports):
        excitations.append(
            {
                "id": f"wave_port_{index + 1}",
                "kind": "wave_port",
                "frame": "world",
                "target_node": f"port_sheet_{port.id.lower()}",
                "frequency": {"value": 10.0, "unit": "GHz"},
                "waveform": {
                    "integration_line": {"start": list(port.integration_line_mm[0]), "end": list(port.integration_line_mm[1])},
                    "signal_node": root_id,
                    "reference_node": "air_output_lead",
                    "impedance_ohm": 50.0,
                    "modes": 1,
                    "characteristic_impedance": "Zpi",
                    "renormalize": False,
                    "deembed_distance": {"value": 0.0, "unit": "mm"},
                    "create_pec_cap": False,
                },
            }
        )

    zero_frequencies = design.circuit_spec["tx_zero_frequencies_hz"]
    sweeps: list[dict[str, Any]] = [
        {
            "name": "HydraWide",
            "type": "linear_count",
            "sweep_type": "Discrete",
            "start": {"value": 8.5, "unit": "GHz"},
            "stop": {"value": 11.8, "unit": "GHz"},
            "points": 661,
            "save_fields": False,
            "save_rad_fields": False,
        }
    ]
    for index, frequency_hz in enumerate(zero_frequencies, start=1):
        sweeps.append(
            {
                "name": f"HydraNotch{index}",
                "type": "linear_count",
                "sweep_type": "Discrete",
                "start": {"value": (float(frequency_hz) - 50.0e6) / 1.0e9, "unit": "GHz"},
                "stop": {"value": (float(frequency_hz) + 50.0e6) / 1.0e9, "unit": "GHz"},
                "points": 201,
                "save_fields": False,
                "save_rad_fields": False,
            }
        )
    outputs: list[dict[str, Any]] = []
    for sweep in sweeps:
        outputs.append(
            {
                "kind": "s_parameters",
                "target": f"network_{sweep['name'].lower()}",
                "format": "touchstone",
                "properties": {"sweep": sweep["name"]},
            }
        )
    outputs.extend(
        [
            {"kind": "s_parameters", "target": "S11_wide", "format": "csv", "properties": {"expression": "dB(S(1,1))", "report_name": "HydraV2_S11_Wide", "setup_sweep": "HydraWide", "report_category": "modal_solution", "primary_sweep": "Freq"}},
            {"kind": "s_parameters", "target": "S21_wide", "format": "csv", "properties": {"expression": "dB(S(2,1))", "report_name": "HydraV2_S21_Wide", "setup_sweep": "HydraWide", "report_category": "modal_solution", "primary_sweep": "Freq"}},
        ]
    )

    coupling_feature_ids = [
        item.id
        for item in design.boxes
        if "iris" in item.role or "cross_coupling" in item.role or "sidecar" in item.role
    ]
    local_refinements = [
        {"id": "v2_global_air", "target": root_id, "max_length": {"value": 2.0, "unit": "mm"}, "maximum_elements": None, "inside_selection": True}
    ]
    for index, feature_id in enumerate(coupling_feature_ids):
        max_length = 0.15 if "cross" in feature_id else 0.20
        local_refinements.append(
            {"id": f"v2_feature_{index:02d}", "target": feature_id, "max_length": {"value": max_length, "unit": "mm"}, "maximum_elements": None, "inside_selection": True, "requires_pre_union_named_selection": True}
        )
    for feature_id in ("air_input_match", "air_output_match"):
        local_refinements.append(
            {"id": f"v2_junction_{feature_id}", "target": feature_id, "max_length": {"value": 0.25, "unit": "mm"}, "maximum_elements": None, "inside_selection": True, "requires_pre_union_named_selection": True}
        )

    calibration_sha = canonical_sha256(design.physical_spec["calibration_plan"])
    parameter_sha = canonical_sha256(design.physical_spec["solver_parameters"])
    cutoff_sha = canonical_sha256(design.physical_spec["mode_contract"])
    return {
        "schema": {"name": "metaclaw.simir", "version": "0.1"},
        "metadata": {
            "id": "hydra_r3d_xband_v2_septated",
            "created_at": "2026-08-16T00:00:00Z",
            "title": "Hydra-R3D v2 septated three-path six-cavity filter seed",
            "description": "Exact single-mode WR-90 ports and no overmoded common plenum; physical EM response remains uncalibrated and unsolved.",
            "version": "2.0.0",
            "intent": {"task_type": "custom", "summary": "Calibrate and verify a one-to-three, three-path, cross-coupled X-band filter.", "audience": "engineer", "metrics": ["S11", "S21", "branch amplitude and phase", "signed coupling matrix fit"]},
            "source_refs": [{"id": "hydra_v2_generated", "kind": "generated", "label": "MetaClaw Hydra-R3D v2 deterministic construction"}],
            "bindings": {
                "artifact_id": design.artifact_id,
                "circuit_design_sha256": design.circuit_design_sha256,
                "geometry_sha256": design.geometry_sha256,
                "construction_validation_sha256": construction["validation_sha256"],
                "calibration_plan_sha256": calibration_sha,
                "solver_parameter_sha256": parameter_sha,
                "analytic_mode_contract_sha256": cutoff_sha,
            },
            "execution_admission": {
                "hfss_launch_admitted": True,
                "state": "diagnostic_only",
                "admission_scope": "uncalibrated_full_assembly_diagnostic",
                "strict_case_packaging_and_all_runtime_readback_gates_required": True,
                "scientific_promotion_admitted": False,
                "diagnostic_execution_requirements": [
                    "hash-bound case-local runtime bootstrap",
                    "fresh v242 dual-feature license gate",
                    "pre-union named local-mesh selections with native survival readback",
                    "native Boolean, vacuum, PEC-exclusion, and exact one-mode port readbacks",
                    "immutable pre-solve native project checkpoint",
                ],
                "scientific_promotion_blockers": [
                    "input trifurcation and output recombiner four-port coupons have not run",
                    "six external-Q and six signed-k coupon calibrations have not run",
                    "assembled ideal-PEC response, mesh convergence, finite-conductivity seams, tolerance, and measurement are unverified",
                ],
            },
        },
        "units": {"length": "mm", "frequency": "GHz", "time": "ns", "temperature": "K", "angle": "deg", "coordinate_system": "right_handed_z_up"},
        "parameters": list(design.physical_spec["solver_parameters"]),
        "frames": frames,
        "materials": [
            {
                "id": "vacuum",
                "name": "Vacuum",
                "domains": {
                    "em": {
                        "relative_permittivity": {"kind": "constant", "value": 1.0, "unit": "1", "valid_range": {"frequency": {"start": {"value": 8.5, "unit": "GHz"}, "stop": {"value": 11.8, "unit": "GHz"}}}},
                        "relative_permeability": {"kind": "constant", "value": 1.0, "unit": "1", "valid_range": {"frequency": {"start": {"value": 8.5, "unit": "GHz"}, "stop": {"value": 11.8, "unit": "GHz"}}}},
                        "conductivity": {"kind": "constant", "value": 0.0, "unit": "S/m", "valid_range": {"frequency": {"start": {"value": 8.5, "unit": "GHz"}, "stop": {"value": 11.8, "unit": "GHz"}}}},
                        "loss_tangent": {"kind": "constant", "value": 0.0, "unit": "1", "valid_range": {"frequency": {"start": {"value": 8.5, "unit": "GHz"}, "stop": {"value": 11.8, "unit": "GHz"}}}},
                    }
                },
                "provenance": [{"id": "vacuum_exact", "kind": "assumption", "label": "Exact lossless vacuum model for first ideal-PEC run"}],
                "backend_names": {"hfss": "vacuum"},
            }
        ],
        "nodes": nodes,
        "relations": relations,
        "excitations": excitations,
        "sensors": [],
        "boundaries": [{"id": "hydra_v2_pec_walls", "kind": "pec", "target": root_id, "properties": {"selection": "exterior_faces_except_ports", "exclude_nodes": ["port_sheet_p1", "port_sheet_p2"]}}],
        "studies": [
            {
                "id": "hydra_r3d_v2_setup",
                "kind": "fem_frequency_domain",
                "target_nodes": [root_id],
                "frequency": {"value": 10.0, "unit": "GHz"},
                "sweeps": sweeps,
                "mesh": {"resolution": "adaptive", "local_refinements": local_refinements},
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
                        "local_mesh_policy_id": "hydra-r3d-v2-preunion-feature-mesh-v1",
                        "current_adapter_applies_setup_policy": True,
                        "native_readback_required": True,
                    },
                },
                "outputs": outputs,
            }
        ],
        "adapter_policy": {"preferred_targets": ["hfss"], "accuracy_mode": "engineering", "max_runtime_s": 21600.0, "max_memory_gb": 64.0, "require_loss_report": True, "allow_surrogates": False},
    }


def hydra_r3d_v2_diagnostic_simir(design: HydraR3DV2Design) -> dict[str, Any]:
    """Return a bounded coarse full-assembly profile for first-look diagnosis.

    This profile intentionally omits the four dense notch sweeps.  It can show
    whether the physical assembly is remotely in-family, but it cannot resolve
    or promote the transmission-zero, return-loss, or circuit-fit claims.
    """

    production = hydra_r3d_v2_simir(design, profile="production")
    diagnostic = copy.deepcopy(production)
    diagnostic_contract = {
        "profile_id": "hydra-r3d-v2-coarse-diagnostic-v1",
        "frequency_hz": 10.0e9,
        "sweep_start_hz": 8.5e9,
        "sweep_stop_hz": 11.8e9,
        "sweep_points": 101,
        "nominal_frequency_spacing_hz": 33.0e6,
        "sweep_type": "Interpolating",
        "notch_refinement_included": False,
        "scientific_promotion_eligible": False,
        "mesh_policy_id": "hydra-r3d-v2-preunion-feature-mesh-diagnostic-v1",
        "mesh_length_scale_from_production": 2.0,
    }
    metadata = diagnostic["metadata"]
    metadata["id"] = "hydra_r3d_xband_v2_septated_coarse_diagnostic"
    metadata["title"] = "Hydra-R3D v2 coarse full-assembly diagnostic"
    metadata["description"] = (
        "Non-promoting interpolating first-look profile; dense notch verification and "
        "scientific promotion require the unchanged production profile."
    )
    metadata["version"] = "2.0.0-diagnostic.1"
    metadata["bindings"]["production_simir_sha256"] = canonical_sha256(production)
    metadata["bindings"]["diagnostic_profile_sha256"] = canonical_sha256(diagnostic_contract)
    admission = metadata["execution_admission"]
    admission["state"] = "diagnostic_only"
    admission["admission_scope"] = "uncalibrated_full_assembly_coarse_diagnostic"
    admission["diagnostic_profile"] = diagnostic_contract
    admission["scientific_promotion_admitted"] = False
    admission["scientific_promotion_blockers"] = list(
        admission["scientific_promotion_blockers"]
    ) + [
        "interpolating first-look sampling cannot verify the four transmission-zero depths or frequencies",
        "production 661-point wide sweep and four 0.5 MHz notch sweeps have not run",
    ]

    study = diagnostic["studies"][0]
    study["sweeps"] = [
        {
            "name": "HydraDiagnosticCoarse",
            "type": "linear_count",
            "sweep_type": "Interpolating",
            "start": {"value": 8.5, "unit": "GHz"},
            "stop": {"value": 11.8, "unit": "GHz"},
            "points": 101,
            "save_fields": False,
            "save_rad_fields": False,
        }
    ]
    study["solver_hints"]["evidence_policy"].update(
        {
            "profile_id": diagnostic_contract["profile_id"],
            "non_promoting": True,
            "notch_verification_enabled": False,
            "all_sweeps_discrete": False,
            "final_sweep_type": "Interpolating",
            "local_mesh_policy_id": diagnostic_contract["mesh_policy_id"],
            "production_mesh_policy_satisfied": False,
            "diagnostic_mesh_length_scale": 2.0,
        }
    )
    for refinement in study["mesh"]["local_refinements"]:
        max_length = refinement.get("max_length")
        if isinstance(max_length, dict) and isinstance(max_length.get("value"), (int, float)):
            max_length["value"] = 2.0 * float(max_length["value"])
    study["outputs"] = [
        {
            "kind": "s_parameters",
            "target": "network_hydra_diagnostic_coarse",
            "format": "touchstone",
            "properties": {"sweep": "HydraDiagnosticCoarse"},
        },
        {
            "kind": "s_parameters",
            "target": "S11_diagnostic",
            "format": "csv",
            "properties": {
                "expression": "dB(S(1,1))",
                "report_name": "HydraV2_S11_Diagnostic",
                "setup_sweep": "HydraDiagnosticCoarse",
                "report_category": "modal_solution",
                "primary_sweep": "Freq",
            },
        },
        {
            "kind": "s_parameters",
            "target": "S21_diagnostic",
            "format": "csv",
            "properties": {
                "expression": "dB(S(2,1))",
                "report_name": "HydraV2_S21_Diagnostic",
                "setup_sweep": "HydraDiagnosticCoarse",
                "report_category": "modal_solution",
                "primary_sweep": "Freq",
            },
        },
    ]
    return diagnostic


def hydra_r3d_v2_stage(design: HydraR3DV2Design) -> dict[str, Any]:
    construction = validate_hydra_r3d_v2_construction(design)
    return {
        "schema": V2_STAGE_SCHEMA,
        "encoding": ENCODING,
        "artifact_id": design.artifact_id,
        "stage": "construction_validated" if construction["passed"] else "construction_failed",
        "construction_validation_sha256": construction["validation_sha256"],
        "analytic_mode_contract_sha256": canonical_sha256(design.physical_spec["mode_contract"]),
        "calibration": "required_not_run",
        "hfss": "not_run",
        "electromagnetic_performance_validated": False,
    }


__all__ = [
    "HydraR3DV2Design",
    "HydraR3DV2Parameters",
    "V2_CALIBRATION_SCHEMA",
    "V2_CONSTRUCTION_SCHEMA",
    "V2_GEOMETRY_SCHEMA",
    "V2_SCHEMA",
    "V2_STAGE_SCHEMA",
    "generate_hydra_r3d_v2_design",
    "hydra_r3d_v2_diagnostic_simir",
    "hydra_r3d_v2_simir",
    "hydra_r3d_v2_stage",
    "rectangular_waveguide_cutoff_hz",
    "validate_hydra_r3d_v2_construction",
]
