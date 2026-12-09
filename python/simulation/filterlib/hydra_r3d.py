"""Dimensioned 3-D physical seed for the Hydra-6 three-path filter.

The module deliberately stops at *construction validation*.  It maps the
dimensionless Hydra-6 coupling matrix to a machinable rectangular-waveguide
grammar, produces a solver-neutral geometry/layout contract, and lowers that
contract to SimIR.  The aperture sizing law is an uncalibrated monotone seed;
only an admitted full-wave run may make an electromagnetic performance claim.

The IR split follows the useful parts of the sibling RFfabDT project: circuit
truth, layout truth, fabrication truth, deterministic DRC, and a hash-bound
solver view remain separate.  No RFfabDT runtime code is imported and its
legacy Ansys seam is not used.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .artifact_io import ENCODING, artifact_identity

from .parallel_paths import ThreePathResult, hydra6_spec, synthesize_hydra6
from .spec import FilterSpec


R3D_SCHEMA = "metaclaw.hydra-r3d-design/1.1"
GEOMETRY_SCHEMA = "metaclaw.hydra-r3d-geometry/1.1"
LAYOUT_SCHEMA = "metaclaw.hydra-r3d-layout/1.1"
FABRICATION_SCHEMA = "metaclaw.hydra-r3d-fabrication/1.1"
CONSTRUCTION_SCHEMA = "metaclaw.hydra-r3d-construction-validation/1.1"
STAGE_SCHEMA = "metaclaw.hydra-r3d-stage/1.1"
OPTIMIZATION_SCHEMA = "metaclaw.hydra-r3d-optimization-contract/1.1"
SIMIR_SCHEMA = "metaclaw.simir/0.1"

NODE_LABELS = ("S", "Ax", "Ay", "Bx", "By", "Cx", "Cy", "L")
PATH_MODES = (("Ax", "Ay"), ("Bx", "By"), ("Cx", "Cy"))
PATH_NAMES = ("A", "B", "C")
MODE_INDEX = {label: index for index, label in enumerate(NODE_LABELS)}

RFABDT_PROVENANCE = {
    "repository": "https://github.com/baichengchen/RFfabDT",
    "commit": "4b2055347718803c50e7fcb9c0294e2ebd9d1d06",
    "license": "MIT",
    "borrowed_concepts": [
        "separate circuit/layout/fabrication intermediate representations",
        "stable physical references and explicit routes",
        "deterministic DRC before fabrication or solver export",
        "hash-bound circuit/layout/geometry solver input",
    ],
    "runtime_code_imported": False,
    "ansys_translator_reused": False,
}


def _finite(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{label} must be a finite real number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def canonical_sha256(value: Any) -> str:
    """Fresh, explicitly versioned filter-artifact YAML identity."""
    return artifact_identity(value)


def _round(value: float) -> float:
    return round(float(value), 9)


def _tuple3(value: Sequence[float], label: str) -> tuple[float, float, float]:
    if not isinstance(value, (tuple, list)) or len(value) != 3:
        raise TypeError(f"{label} must contain exactly three numbers")
    return tuple(_finite(item, f"{label}[{index}]") for index, item in enumerate(value))  # type: ignore[return-value]


@dataclass(frozen=True)
class R3DBox:
    """One axis-aligned air-void or non-solver construction primitive."""

    id: str
    role: str
    center_mm: tuple[float, float, float]
    size_mm: tuple[float, float, float]
    circuit_edge: tuple[str, str] | None = None
    machining_access: str = "split_plane_z0"
    include_in_simir: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id:
            raise ValueError("R3DBox.id must be nonempty")
        if not isinstance(self.role, str) or not self.role:
            raise ValueError("R3DBox.role must be nonempty")
        center = _tuple3(self.center_mm, f"{self.id}.center_mm")
        size = _tuple3(self.size_mm, f"{self.id}.size_mm")
        if any(item <= 0.0 for item in size):
            raise ValueError(f"{self.id}.size_mm must be positive")
        object.__setattr__(self, "center_mm", center)
        object.__setattr__(self, "size_mm", size)
        if self.circuit_edge is not None:
            if (
                not isinstance(self.circuit_edge, tuple)
                or len(self.circuit_edge) != 2
                or any(label not in MODE_INDEX for label in self.circuit_edge)
                or self.circuit_edge[0] == self.circuit_edge[1]
            ):
                raise ValueError(f"{self.id}.circuit_edge is invalid")

    @property
    def bounds_mm(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        low = tuple(self.center_mm[axis] - self.size_mm[axis] / 2.0 for axis in range(3))
        high = tuple(self.center_mm[axis] + self.size_mm[axis] / 2.0 for axis in range(3))
        return low, high  # type: ignore[return-value]

    def to_dict(self) -> dict[str, Any]:
        low, high = self.bounds_mm
        result: dict[str, Any] = {
            "id": self.id,
            "kind": "box",
            "role": self.role,
            "center_mm": [_round(item) for item in self.center_mm],
            "size_mm": [_round(item) for item in self.size_mm],
            "bounds_mm": [[_round(item) for item in low], [_round(item) for item in high]],
            "machining_access": self.machining_access,
            "include_in_simir": self.include_in_simir,
        }
        if self.circuit_edge is not None:
            result["circuit_edge"] = list(self.circuit_edge)
        return result


@dataclass(frozen=True)
class R3DCylinder:
    """Axis-aligned cylindrical air passage; v1 intentionally supports x only."""

    id: str
    role: str
    center_mm: tuple[float, float, float]
    radius_mm: float
    length_mm: float
    axis: str = "x"
    circuit_edge: tuple[str, str] | None = None
    machining_access: str = "drill_from_output_plenum"
    include_in_simir: bool = True

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not self.id:
            raise ValueError("R3DCylinder.id must be nonempty")
        if not isinstance(self.role, str) or not self.role:
            raise ValueError("R3DCylinder.role must be nonempty")
        object.__setattr__(self, "center_mm", _tuple3(self.center_mm, f"{self.id}.center_mm"))
        object.__setattr__(self, "radius_mm", _finite(self.radius_mm, f"{self.id}.radius_mm"))
        object.__setattr__(self, "length_mm", _finite(self.length_mm, f"{self.id}.length_mm"))
        if self.radius_mm <= 0.0 or self.length_mm <= 0.0:
            raise ValueError(f"{self.id} radius and length must be positive")
        if self.axis != "x":
            raise ValueError("Hydra-R3D v1 cylinders must use the x axis")
        if self.circuit_edge is not None:
            if (
                not isinstance(self.circuit_edge, tuple)
                or len(self.circuit_edge) != 2
                or any(label not in MODE_INDEX for label in self.circuit_edge)
                or self.circuit_edge[0] == self.circuit_edge[1]
            ):
                raise ValueError(f"{self.id}.circuit_edge is invalid")

    @property
    def size_mm(self) -> tuple[float, float, float]:
        return (self.length_mm, 2.0 * self.radius_mm, 2.0 * self.radius_mm)

    @property
    def bounds_mm(self) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
        half = (self.length_mm / 2.0, self.radius_mm, self.radius_mm)
        low = tuple(self.center_mm[axis] - half[axis] for axis in range(3))
        high = tuple(self.center_mm[axis] + half[axis] for axis in range(3))
        return low, high  # type: ignore[return-value]

    def to_dict(self) -> dict[str, Any]:
        low, high = self.bounds_mm
        result: dict[str, Any] = {
            "id": self.id,
            "kind": "cylinder",
            "role": self.role,
            "center_mm": [_round(item) for item in self.center_mm],
            "axis": self.axis,
            "radius_mm": _round(self.radius_mm),
            "length_mm": _round(self.length_mm),
            "bounds_mm": [[_round(item) for item in low], [_round(item) for item in high]],
            "machining_access": self.machining_access,
            "include_in_simir": self.include_in_simir,
        }
        if self.circuit_edge is not None:
            result["circuit_edge"] = list(self.circuit_edge)
        return result


@dataclass(frozen=True)
class R3DPort:
    id: str
    x_mm: float
    center_yz_mm: tuple[float, float]
    size_yz_mm: tuple[float, float]
    integration_line_mm: tuple[tuple[float, float, float], tuple[float, float, float]]
    outward_normal: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "x_mm", _finite(self.x_mm, f"{self.id}.x_mm"))
        if len(self.center_yz_mm) != 2:
            raise TypeError(f"{self.id}.center_yz_mm must contain two values")
        center = tuple(
            _finite(item, f"{self.id}.center_yz_mm") for item in self.center_yz_mm
        )
        object.__setattr__(self, "center_yz_mm", center)
        if len(self.size_yz_mm) != 2:
            raise TypeError(f"{self.id}.size_yz_mm must contain two values")
        size = tuple(_finite(item, f"{self.id}.size_yz_mm") for item in self.size_yz_mm)
        if any(item <= 0.0 for item in size):
            raise ValueError(f"{self.id}.size_yz_mm must be positive")
        object.__setattr__(self, "size_yz_mm", size)
        if self.outward_normal not in {"-x", "+x"}:
            raise ValueError(f"{self.id}.outward_normal must be -x or +x")
        if len(self.integration_line_mm) != 2:
            raise TypeError(f"{self.id}.integration_line_mm must contain two points")
        points = tuple(
            _tuple3(point, f"{self.id}.integration_line_mm[{index}]")
            for index, point in enumerate(self.integration_line_mm)
        )
        if points[0] == points[1]:
            raise ValueError(f"{self.id}.integration line must be nonzero")
        object.__setattr__(self, "integration_line_mm", points)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "kind": "rectangular_waveguide_port",
            "plane": "YZ",
            "x_mm": _round(self.x_mm),
            "center_yz_mm": [_round(item) for item in self.center_yz_mm],
            "size_yz_mm": [_round(item) for item in self.size_yz_mm],
            "integration_line_mm": [
                [_round(item) for item in point] for point in self.integration_line_mm
            ],
            "outward_normal": self.outward_normal,
            "requested_mode": "TE10",
            "solved_modes": 1,
            "renormalize_ohm": 50.0,
        }


@dataclass(frozen=True)
class HydraR3DDesign:
    circuit_spec: Mapping[str, Any]
    circuit_matrix: tuple[tuple[float, ...], ...]
    circuit_design_sha256: str
    physical_spec: Mapping[str, Any]
    boxes: tuple[R3DBox | R3DCylinder, ...]
    ports: tuple[R3DPort, ...]
    intended_contacts: tuple[tuple[str, str], ...]
    coupling_bindings: tuple[Mapping[str, Any], ...]
    provenance: Mapping[str, Any]
    _creation_integrity_sha256: str = field(init=False, repr=False)

    def __post_init__(self) -> None:
        matrix = np.asarray(self.circuit_matrix, dtype=float)
        if matrix.shape != (8, 8) or not np.all(np.isfinite(matrix)):
            raise ValueError("HydraR3DDesign requires a finite 8x8 circuit matrix")
        if np.max(np.abs(matrix - matrix.T)) > 1.0e-12:
            raise ValueError("HydraR3DDesign circuit matrix must be symmetric")
        if len({box.id for box in self.boxes}) != len(self.boxes):
            raise ValueError("HydraR3DDesign box IDs must be unique")
        if len({port.id for port in self.ports}) != len(self.ports):
            raise ValueError("HydraR3DDesign port IDs must be unique")
        if len(self.ports) != 2:
            raise ValueError("HydraR3DDesign requires exactly two ports")
        if not isinstance(self.circuit_design_sha256, str) or len(self.circuit_design_sha256) != 64:
            raise ValueError("circuit_design_sha256 must be SHA-256 hex")
        object.__setattr__(
            self,
            "_creation_integrity_sha256",
            canonical_sha256(self._integrity_payload()),
        )

    def _integrity_payload(self) -> dict[str, Any]:
        return {
            "circuit_spec": dict(self.circuit_spec),
            "circuit_matrix": [list(row) for row in self.circuit_matrix],
            "circuit_design_sha256": self.circuit_design_sha256,
            "physical_spec": dict(self.physical_spec),
            "primitives": [item.to_dict() for item in self.boxes],
            "ports": [item.to_dict() for item in self.ports],
            "intended_contacts": [list(item) for item in self.intended_contacts],
            "coupling_bindings": [dict(item) for item in self.coupling_bindings],
            "provenance": dict(self.provenance),
        }

    @property
    def integrity_sha256(self) -> str:
        return self._creation_integrity_sha256

    @property
    def integrity_valid(self) -> bool:
        return canonical_sha256(self._integrity_payload()) == self._creation_integrity_sha256

    def validate_integrity(self) -> None:
        if not self.integrity_valid:
            raise ValueError("HydraR3DDesign mutated after construction; evidence promotion refused")

    @property
    def geometry_payload(self) -> dict[str, Any]:
        return {
            "schema": GEOMETRY_SCHEMA,
            "encoding": ENCODING,
            "design_id": "hydra-r3d-xband-v1",
            "units": "mm",
            "coordinate_system": "right_handed_z_up",
            "envelope": self.physical_spec["envelope"],
            "circuit_matrix_sha256": canonical_sha256(
                [list(row) for row in self.circuit_matrix]
            ),
            "air_void_primitives": [box.to_dict() for box in self.boxes],
            "ports": [port.to_dict() for port in self.ports],
            "intended_contacts": [list(pair) for pair in self.intended_contacts],
            "coupling_bindings": [dict(item) for item in self.coupling_bindings],
            "solver_model": {
                "interior_medium": "vacuum",
                "exposed_nonport_air_faces": "ideal_perfect_electric_wall",
                "finite_conductivity_modeled": False,
                "roughness_modeled": False,
                "performance_claim": False,
            },
        }

    @property
    def geometry_sha256(self) -> str:
        return canonical_sha256(self.geometry_payload)

    @property
    def artifact_id(self) -> str:
        return f"hydra-r3d-{self.geometry_sha256[:16]}"

    def to_dict(self) -> dict[str, Any]:
        self.validate_integrity()
        return {
            "schema": R3D_SCHEMA,
            "encoding": ENCODING,
            "design_id": "hydra-r3d-xband-v1",
            "artifact_id": self.artifact_id,
            "circuit_spec": dict(self.circuit_spec),
            "circuit_design_sha256": self.circuit_design_sha256,
            "circuit_matrix": [list(row) for row in self.circuit_matrix],
            "physical_spec": dict(self.physical_spec),
            "geometry": self.geometry_payload,
            "geometry_sha256": self.geometry_sha256,
            "design_integrity_sha256": self.integrity_sha256,
            "provenance": dict(self.provenance),
            "claim_scope": (
                "dimensioned geometry seed only until deterministic construction checks pass; "
                "no full-wave or manufacturing-performance claim"
            ),
        }


def hydra_r3d_spec() -> FilterSpec:
    """Scale Hydra-6 to X band without changing its fractional bandwidth."""

    base = hydra6_spec()
    return FilterSpec(
        f0_hz=10.0e9,
        bw_hz=10.0e9 * float(base.bw_hz) / float(base.f0_hz),
        order=base.order,
        return_loss_db=base.return_loss_db,
        tx_zeros=list(base.tx_zeros),
        topology=base.topology,
        technology="lumped",
        substrate=None,
        z0=50.0,
    )


def _bandpass_frequency(f0_hz: float, fractional_bandwidth: float, omega: float) -> float:
    term = float(omega) * fractional_bandwidth
    return f0_hz * (term + math.sqrt(term * term + 4.0)) / 2.0


def _te101_length_mm(frequency_hz: float, broad_dimension_mm: float) -> float:
    c0 = 299_792_458.0
    width_m = broad_dimension_mm * 1.0e-3
    radicand = (2.0 * frequency_hz / c0) ** 2 - (1.0 / width_m) ** 2
    if radicand <= 0.0:
        raise ValueError("requested cavity frequency is below the TE10 cutoff seed")
    return 1.0e3 / math.sqrt(radicand)


def _aperture_width_mm(matrix_value: float) -> float:
    """Bounded monotone geometry seed; not an EM-calibrated inverse model."""

    magnitude = abs(float(matrix_value))
    return _round(max(4.0, min(11.0, 4.0 + 7.0 * math.sqrt(min(magnitude, 1.0)))))


def _box(
    box_id: str,
    role: str,
    bounds: Sequence[float],
    *,
    circuit_edge: tuple[str, str] | None = None,
    machining_access: str = "split_plane_z0",
) -> R3DBox:
    if len(bounds) != 6:
        raise TypeError("box bounds must be [x0,x1,y0,y1,z0,z1]")
    x0, x1, y0, y1, z0, z1 = (_finite(item, f"{box_id}.bounds") for item in bounds)
    if x1 <= x0 or y1 <= y0 or z1 <= z0:
        raise ValueError(f"{box_id} bounds must be strictly ordered")
    return R3DBox(
        id=box_id,
        role=role,
        center_mm=((x0 + x1) / 2.0, (y0 + y1) / 2.0, (z0 + z1) / 2.0),
        size_mm=(x1 - x0, y1 - y0, z1 - z0),
        circuit_edge=circuit_edge,
        machining_access=machining_access,
    )


def _cylinder_x(
    primitive_id: str,
    role: str,
    x0_mm: float,
    x1_mm: float,
    y_mm: float,
    z_mm: float,
    diameter_mm: float,
    *,
    circuit_edge: tuple[str, str] | None = None,
) -> R3DCylinder:
    x0 = _finite(x0_mm, f"{primitive_id}.x0_mm")
    x1 = _finite(x1_mm, f"{primitive_id}.x1_mm")
    diameter = _finite(diameter_mm, f"{primitive_id}.diameter_mm")
    if x1 <= x0 or diameter <= 0.0:
        raise ValueError(f"{primitive_id} dimensions must be positive")
    return R3DCylinder(
        id=primitive_id,
        role=role,
        center_mm=((x0 + x1) / 2.0, _finite(y_mm, "y_mm"), _finite(z_mm, "z_mm")),
        radius_mm=diameter / 2.0,
        length_mm=x1 - x0,
        circuit_edge=circuit_edge,
    )


def generate_hydra_r3d_design(
    *,
    result: ThreePathResult | None = None,
    spec: FilterSpec | None = None,
) -> HydraR3DDesign:
    """Generate a dimensioned stacked three-path rectangular-waveguide seed.

    Six single-mode TE101 cavities realize the six electrical nodes.  Paths A
    and B sit side-by-side in the lower body; path C sits above them.  The
    stacked construction makes the Ay-By, Ay-Cy, and By-Cy output-side cross
    couplings local shared-wall apertures rather than decorative long routes.
    """

    chosen_spec = hydra_r3d_spec() if spec is None else spec
    if result is None:
        result = synthesize_hydra6(spec=chosen_spec, n_starts=1)
    result.validate_integrity()
    if not result.exact:
        raise ValueError("Hydra-R3D generation requires a promoted circuit-exact Hydra result")
    if chosen_spec.order != 6 or chosen_spec.topology != "parallel_3x2_6":
        raise ValueError("Hydra-R3D requires the order-6 parallel_3x2_6 circuit contract")
    if abs(float(chosen_spec.f0_hz) - 10.0e9) > 1.0:
        raise ValueError("Hydra-R3D v1 is bound to the reviewed 10 GHz physical envelope")
    expected_bw_hz = float(hydra_r3d_spec().bw_hz)
    if abs(float(chosen_spec.bw_hz) - expected_bw_hz) > 1.0:
        raise ValueError(
            "Hydra-R3D v1 preserves the exact Hydra-6 fractional bandwidth "
            f"({expected_bw_hz:.6f} Hz at 10 GHz)"
        )

    matrix = np.asarray(result.M, dtype=float)
    fbw = float(chosen_spec.bw_hz) / float(chosen_spec.f0_hz)
    cavity_width = 22.86
    cavity_height = 10.16
    path_regions = {
        "A": {"y": (-23.86, -1.0), "z": (3.0, 13.16), "access": "lower_body_top_face"},
        "B": {"y": (1.0, 23.86), "z": (3.0, 13.16), "access": "lower_body_top_face"},
        "C": {"y": (-11.43, 11.43), "z": (15.16, 25.32), "access": "upper_body_bottom_face"},
    }
    source_widths = {"A": 3.0, "B": 10.5, "C": 7.5}
    internal_widths = {"A": 10.0, "B": 8.5, "C": 4.5}
    load_widths = {"A": 10.0, "C": 8.5}

    cavity_lengths: dict[str, float] = {}
    resonant_frequencies: dict[str, float] = {}
    normalized_detunings: dict[str, float] = {}
    for label in NODE_LABELS[1:-1]:
        index = MODE_INDEX[label]
        # filterlib's matrix convention is Omega_i = -M_ii.
        omega_i = -float(matrix[index, index])
        frequency = _bandpass_frequency(chosen_spec.f0_hz, fbw, omega_i)
        normalized_detunings[label] = omega_i
        resonant_frequencies[label] = frequency
        cavity_lengths[label] = _round(_te101_length_mm(frequency, cavity_width))

    boxes: list[R3DBox | R3DCylinder] = []
    contacts: set[tuple[str, str]] = set()
    bindings: list[dict[str, Any]] = []

    def add_contact(a: str, b: str) -> None:
        contacts.add(tuple(sorted((a, b))))

    def add_binding(
        edge: tuple[str, str],
        feature_id: str,
        kind: str,
        geometry_parameter: Mapping[str, Any],
        mechanism_hypothesis: str,
    ) -> None:
        i, j = MODE_INDEX[edge[0]], MODE_INDEX[edge[1]]
        value = float(matrix[i, j])
        terminal_edge = "S" in edge or "L" in edge
        target: dict[str, Any]
        if terminal_edge:
            target = {
                "target_kind": "external_quality_factor",
                "target_qe_seed": 1.0 / (fbw * value * value),
            }
        else:
            target = {
                "target_kind": "resonator_coupling",
                "physical_bandpass_k_seed": fbw * value,
                "physical_bandpass_abs_k_seed": fbw * abs(value),
            }
        bindings.append(
            {
                "circuit_edge": list(edge),
                "normalized_matrix_value": value,
                **target,
                "feature_id": feature_id,
                "feature_kind": kind,
                "geometry_parameter": dict(geometry_parameter),
                "sizing_method": "reviewed_first_geometry_seed_not_inverse_em_calibration",
                "mechanism_hypothesis": mechanism_hypothesis,
                "sign_contract": (
                    "matrix signs are gauge-dependent; full-wave extraction must compare "
                    "up to a diagonal sign transform D*M*D and preserve cycle invariants"
                ),
                "calibration_hash": None,
                "calibrated": False,
                "fullwave_verified": False,
            }
        )

    boxes.extend(
        [
            _box(
                "air_input_lead",
                "wr90_input_lead",
                [-40.0, -9.8, -11.43, 11.43, 9.08, 19.24],
                machining_access="through_port",
            ),
            _box(
                "air_input_manifold",
                "one_to_three_divider",
                [-10.0, 0.0, -23.86, 23.86, 3.0, 25.32],
                machining_access="lower_and_upper_split_faces",
            ),
        ]
    )
    add_contact("air_input_lead", "air_input_manifold")

    path_records: dict[str, dict[str, Any]] = {}
    for path_name, modes in zip(PATH_NAMES, PATH_MODES):
        first, second = modes
        region = path_regions[path_name]
        y0, y1 = region["y"]
        z0, z1 = region["z"]
        y_center = (y0 + y1) / 2.0
        first_x0 = 2.0
        first_x1 = first_x0 + cavity_lengths[first]
        second_x0 = first_x1 + 2.0
        second_x1 = second_x0 + cavity_lengths[second]

        source_id = f"air_{path_name.lower()}_source_iris"
        first_id = f"air_{path_name.lower()}1_cavity"
        internal_id = f"air_{path_name.lower()}_internal_iris"
        second_id = f"air_{path_name.lower()}2_cavity"
        load_id = f"air_{path_name.lower()}_load_iris"
        duct_id = f"air_{path_name.lower()}_output_branch"

        source_width = source_widths[path_name]
        boxes.append(
            _box(
                source_id,
                "source_coupling_iris",
                [-0.2, 2.2, y_center - source_width / 2.0, y_center + source_width / 2.0, z0, z1],
                circuit_edge=("S", first),
                machining_access=region["access"],
            )
        )
        boxes.append(
            _box(
                first_id,
                "rectangular_te101_cavity",
                [first_x0, first_x1, y0, y1, z0, z1],
                machining_access=region["access"],
            )
        )
        internal_width = internal_widths[path_name]
        boxes.append(
            _box(
                internal_id,
                "inter_resonator_iris",
                [first_x1 - 0.2, second_x0 + 0.2, y_center - internal_width / 2.0, y_center + internal_width / 2.0, z0, z1],
                circuit_edge=(first, second),
                machining_access=region["access"],
            )
        )
        boxes.append(
            _box(
                second_id,
                "rectangular_te101_cavity",
                [second_x0, second_x1, y0, y1, z0, z1],
                machining_access=region["access"],
            )
        )

        if path_name == "B":
            boxes.append(
                _cylinder_x(
                    load_id,
                    "weak_output_circular_bore",
                    second_x1 - 0.2,
                    second_x1 + 2.0,
                    12.43,
                    8.08,
                    1.2,
                    circuit_edge=(second, "L"),
                )
            )
            load_parameter = {"diameter_mm": 1.2, "center_yz_mm": [12.43, 8.08]}
            load_mechanism = "drilled weak external-Q bore"
        else:
            load_width = load_widths[path_name]
            boxes.append(
                _box(
                    load_id,
                    "load_coupling_iris",
                    [second_x1 - 0.2, second_x1 + 2.0, y_center - load_width / 2.0, y_center + load_width / 2.0, z0, z1],
                    circuit_edge=(second, "L"),
                    machining_access=region["access"],
                )
            )
            load_parameter = {"width_mm": load_width, "wall_thickness_mm": 2.0}
            load_mechanism = "full-height output-wall aperture"

        boxes.append(
            _box(
                duct_id,
                "output_branch_duct",
                [second_x1 + 1.8, 47.2, y0, y1, z0, z1],
                machining_access=region["access"],
            )
        )

        add_contact("air_input_manifold", source_id)
        add_contact(source_id, first_id)
        add_contact(first_id, internal_id)
        add_contact(internal_id, second_id)
        add_contact(second_id, load_id)
        add_contact(load_id, duct_id)
        add_contact(duct_id, "air_output_manifold")

        add_binding(
            ("S", first),
            source_id,
            "divider_iris",
            {"width_mm": source_width, "wall_thickness_mm": 2.0},
            "full-height source-wall aperture",
        )
        add_binding(
            (first, second),
            internal_id,
            "inter_resonator_iris",
            {"width_mm": internal_width, "wall_thickness_mm": 2.0},
            "full-height inter-resonator end-wall aperture",
        )
        add_binding(
            (second, "L"),
            load_id,
            "recombiner_coupling",
            load_parameter,
            load_mechanism,
        )
        path_records[path_name] = {
            "first": first_id,
            "second": second_id,
            "first_x": [first_x0, first_x1],
            "second_x": [second_x0, second_x1],
            "region": {"y": [y0, y1], "z": [z0, z1]},
        }

    boxes.extend(
        [
            _box(
                "air_output_manifold",
                "three_to_one_recombiner",
                [47.0, 57.0, -23.86, 23.86, 3.0, 25.32],
                machining_access="lower_and_upper_split_faces",
            ),
            _box(
                "air_output_lead",
                "wr90_output_lead",
                [56.8, 87.0, -11.43, 11.43, 9.08, 19.24],
                machining_access="through_port",
            ),
        ]
    )
    add_contact("air_output_manifold", "air_output_lead")

    boxes.append(
        _box(
            "air_cross_ay_by",
            "lower_shared_wall_cross_coupling_window",
            [31.5, 36.5, -1.2, 1.2, 3.0, 13.16],
            circuit_edge=("Ay", "By"),
            machining_access="lower_body_top_face",
        )
    )
    add_contact(path_records["A"]["second"], "air_cross_ay_by")
    add_contact(path_records["B"]["second"], "air_cross_ay_by")
    add_binding(
        ("Ay", "By"),
        "air_cross_ay_by",
        "vertical_shared_wall_window",
        {"x_span_mm": [31.5, 36.5], "wall_thickness_mm": 2.0, "height_mm": 10.16},
        "magnetic-dominant side-wall window hypothesis",
    )

    vertical_crosses = (
        (
            "Ay",
            "Cy",
            "air_cross_ay_cy",
            [32.0, 36.0, -8.0, -5.0, 12.96, 15.36],
        ),
        (
            "By",
            "Cy",
            "air_cross_by_cy",
            [30.0, 38.0, 4.0, 9.0, 12.96, 15.36],
        ),
    )
    for lower_mode, upper_mode, feature_id, bounds in vertical_crosses:
        boxes.append(
            _box(
                feature_id,
                "interlayer_septum_cross_coupling_slot",
                bounds,
                circuit_edge=(lower_mode, upper_mode),
                machining_access="removable_coupling_septum",
            )
        )
        lower_path = lower_mode[0]
        add_contact(path_records[lower_path]["second"], feature_id)
        add_contact(path_records["C"]["second"], feature_id)
        add_binding(
            (lower_mode, upper_mode),
            feature_id,
            "horizontal_septum_slot",
            {"x_span_mm": bounds[:2], "y_span_mm": bounds[2:4], "septum_thickness_mm": 2.0},
            "electric-dominant broad-wall slot hypothesis",
        )

    port_center_yz = (0.0, 14.16)
    ports = (
        R3DPort(
            id="P1",
            x_mm=-40.0,
            center_yz_mm=port_center_yz,
            size_yz_mm=(22.86, 10.16),
            integration_line_mm=((-40.0, 0.0, 9.08), (-40.0, 0.0, 19.24)),
            outward_normal="-x",
        ),
        R3DPort(
            id="P2",
            x_mm=87.0,
            center_yz_mm=port_center_yz,
            size_yz_mm=(22.86, 10.16),
            integration_line_mm=((87.0, 0.0, 9.08), (87.0, 0.0, 19.24)),
            outward_normal="+x",
        ),
    )

    zero_frequencies = [
        _bandpass_frequency(chosen_spec.f0_hz, fbw, float(omega))
        for omega in chosen_spec.tx_zeros
    ]
    passband_hz = [
        _bandpass_frequency(chosen_spec.f0_hz, fbw, -1.0),
        _bandpass_frequency(chosen_spec.f0_hz, fbw, 1.0),
    ]
    circuit_payload = result.to_payload()
    circuit_spec = {
        "f0_hz": float(chosen_spec.f0_hz),
        "bw_hz": float(chosen_spec.bw_hz),
        "fractional_bandwidth": fbw,
        "order": chosen_spec.order,
        "return_loss_db": float(chosen_spec.return_loss_db),
        "tx_zeros_normalized": [float(item) for item in chosen_spec.tx_zeros],
        "tx_zero_frequencies_hz": zero_frequencies,
        "topology": chosen_spec.topology,
        "technology": chosen_spec.technology,
        "z0_ohm": float(chosen_spec.z0),
        "circuit_exact": True,
        "dense_complex_residual": float(result.residual),
        "frequency_scaling": "exact_same_fractional_bandwidth_as_2p44_ghz_hydra6",
    }
    physical_spec = {
        "schema": "metaclaw.hydra-r3d-physical-spec/1.1",
        "encoding": ENCODING,
        "architecture": "one_to_three__three_parallel_two_cavity_paths__three_to_one",
        "path_stack": {"lower": ["A", "B"], "upper": ["C"]},
        "electrical_modes": 6,
        "physical_resonators": 6,
        "dual_mode_cavity_claim": False,
        "envelope": {
            "origin_mm": [-40.0, -33.86, 0.0],
            "size_mm": [127.0, 67.72, 28.32],
            "lower_body_z_mm": [0.0, 13.16],
            "coupling_septum_z_mm": [13.16, 15.16],
            "upper_body_z_mm": [15.16, 28.32],
        },
        "manufacturing": {
            "process": "three_piece_cnc_split_block_with_removable_interlayer_septum",
            "parts": 3,
            "lower_upper_path_wall_mm": 2.0,
            "interlayer_septum_mm": 2.0,
            "min_retained_ligament_mm": 1.5,
            "min_milled_slot_mm": 1.0,
            "min_drilled_hole_mm": 0.8,
            "cavity_pocket_fillet_mm": 1.0,
            "aperture_fillet_mm": 0.5,
            "cad_tolerance_mm": 0.001,
            "dimensional_tolerance_mm": 0.025,
            "plate_thickness_tolerance_mm": 0.010,
            "registration_tolerance_mm": 0.015,
            "trapped_voids_forbidden": True,
            "cam_tool_access_validated": False,
        },
        "waveguide": {
            "standard": "WR-90",
            "broad_wall_mm": 22.86,
            "narrow_wall_mm": 10.16,
            "single_mode_release_band_hz": [8.2e9, 12.4e9],
            "port_solved_modes_requested": 3,
            "reported_excitation": "TE10",
        },
        "cavities": [
            {
                "mode": label,
                "physical_id": f"air_{label[0].lower()}{1 if label[1] == 'x' else 2}_cavity",
                "path_layer": "upper" if label.startswith("C") else "lower",
                "seed_mode": "TE101",
                "normalized_detuning_omega": normalized_detunings[label],
                "target_frequency_hz": resonant_frequencies[label],
                "width_mm": cavity_width,
                "height_mm": cavity_height,
                "length_mm": cavity_lengths[label],
                "frequency_mapping": "Omega_i=-M_ii_then_exact_bandpass_map_then_sharp_wall_TE101",
                "calibrated": False,
            }
            for label in NODE_LABELS[1:-1]
        ],
        "performance": {
            "mapped_passband_hz": passband_hz,
            "verification_sweep_hz": [8.5e9, 11.8e9],
            "blocker_zero_targets_hz": zero_frequencies,
            "prototype_admission": {
                "return_loss_db_min": 15.0,
                "center_s21_db_min": -1.0,
                "passband_s21_db_min": -2.5,
                "notch_db_max": -30.0,
                "notch_frequency_tolerance_hz": 25.0e6,
            },
            "hydra_target": {
                "return_loss_db_min": 20.0,
                "complex_s_error_max": 0.05,
            },
            "geometry_performance_verified": False,
        },
        "coupling_calibration": {
            "status": "required_not_run",
            "isolated_cavity_coupons": 6,
            "resonator_pair_coupons": 6,
            "external_q_coupons": 6,
            "signed_matrix_comparison": "search_diagonal_gauge_D_and_compare_DMD",
            "pair_abs_k_tolerance": 0.002,
            "external_q_relative_tolerance": 0.10,
        },
        "optimization_bounds": {
            "cavity_length_delta_mm": [-1.5, 1.5],
            "ordinary_aperture_width_mm": [1.0, 16.0],
            "weak_output_bore_diameter_mm": [0.6, 3.0],
            "cross_slot_x_shift_mm": [-4.0, 4.0],
            "cross_slot_y_shift_mm": [-2.0, 2.0],
            "septum_thickness_mm": [1.5, 3.0],
            "plenum_length_mm": [8.0, 15.0],
            "off_template_aperture_creation": "forbidden",
        },
        "material_candidate": {
            "alloy": "6061-T6 aluminum",
            "conductivity_s_per_m": 2.5e7,
            "relative_permeability": 1.0,
            "roughness_ra_um": 1.6,
            "interior_anodization": False,
            "characterized": False,
        },
        "housing_model": {
            "hfss_wall": "ideal_perfect_electric_exterior_of_unioned_air_volume",
            "finite_conductivity": False,
            "surface_roughness": False,
            "seam_loss": False,
        },
        "known_feasibility_risks": [
            "input and output plenums are overmoded and may create extra poles",
            "aperture type alone does not prove coupling sign",
            "external-Q targets span roughly 18 to 1116",
            "aperture loading shifts isolated-cavity frequency seeds",
            "three-piece seams and roughness may prevent Qu=600",
            "fillets and tool radii break sharp-wall analytic scaling",
        ],
    }

    return HydraR3DDesign(
        circuit_spec=circuit_spec,
        circuit_matrix=tuple(tuple(float(value) for value in row) for row in matrix),
        circuit_design_sha256=canonical_sha256(circuit_payload),
        physical_spec=physical_spec,
        boxes=tuple(boxes),
        ports=ports,
        intended_contacts=tuple(sorted(contacts)),
        coupling_bindings=tuple(bindings),
        provenance={
            "generated_by": "MetaClaw filterlib.hydra_r3d",
            "rfabdt": RFABDT_PROVENANCE,
            "source_circuit": "filterlib.parallel_paths.synthesize_hydra6",
            "physical_review_basis": "stacked_six_single_mode_cavity_contract_2026-08-16",
        },
    )


def _intersection_lengths(
    a: R3DBox | R3DCylinder,
    b: R3DBox | R3DCylinder,
) -> tuple[float, float, float]:
    a0, a1 = a.bounds_mm
    b0, b1 = b.bounds_mm
    return tuple(min(a1[i], b1[i]) - max(a0[i], b0[i]) for i in range(3))  # type: ignore[return-value]


def _actual_contacts(
    boxes: Sequence[R3DBox | R3DCylinder],
    tolerance_mm: float = 1.0e-7,
) -> set[tuple[str, str]]:
    result: set[tuple[str, str]] = set()
    for index, left in enumerate(boxes):
        for right in boxes[index + 1 :]:
            overlap = _intersection_lengths(left, right)
            if all(value > tolerance_mm for value in overlap):
                result.add(tuple(sorted((left.id, right.id))))
    return result


def _graph_connected(ids: Iterable[str], edges: Iterable[tuple[str, str]]) -> bool:
    nodes = set(ids)
    if not nodes:
        return False
    adjacency = {node: set() for node in nodes}
    for left, right in edges:
        if left in adjacency and right in adjacency:
            adjacency[left].add(right)
            adjacency[right].add(left)
    seen = set()
    stack = [next(iter(nodes))]
    while stack:
        node = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        stack.extend(adjacency[node] - seen)
    return seen == nodes


def validate_hydra_r3d_construction(design: HydraR3DDesign) -> dict[str, Any]:
    """Run deterministic CAD/topology/manufacturing checks; never EM checks."""

    if not isinstance(design, HydraR3DDesign):
        raise TypeError("design must be a HydraR3DDesign")
    checks: list[dict[str, Any]] = []
    blockers: list[str] = []

    def record(check_id: str, passed: bool, evidence: Any) -> None:
        checks.append({"id": check_id, "passed": bool(passed), "evidence": evidence})
        if not passed:
            blockers.append(check_id)

    record(
        "design_creation_integrity_recomputes",
        design.integrity_valid,
        design.integrity_sha256,
    )
    geometry = design.geometry_payload
    record("geometry_hash_recomputes", canonical_sha256(geometry) == design.geometry_sha256, design.geometry_sha256)
    record("six_physical_resonators", len([box for box in design.boxes if box.role == "rectangular_te101_cavity"]) == 6, 6)

    envelope_origin = design.physical_spec["envelope"]["origin_mm"]
    envelope_size = design.physical_spec["envelope"]["size_mm"]
    env_low = tuple(float(item) for item in envelope_origin)
    env_high = tuple(env_low[i] + float(envelope_size[i]) for i in range(3))
    outside = []
    for box in design.boxes:
        low, high = box.bounds_mm
        if any(low[i] < env_low[i] - 1.0e-9 or high[i] > env_high[i] + 1.0e-9 for i in range(3)):
            outside.append(box.id)
    record("all_voids_inside_envelope", not outside, outside)

    actual = _actual_contacts(design.boxes)
    intended = set(design.intended_contacts)
    record("all_intended_contacts_exist", intended <= actual, sorted(intended - actual))
    record("no_unintended_void_intersections", actual <= intended, sorted(actual - intended))
    record("air_network_connected", _graph_connected((box.id for box in design.boxes), actual), {"box_count": len(design.boxes), "contact_count": len(actual)})

    allowed_edges = {
        tuple(sorted((NODE_LABELS[i], NODE_LABELS[j])))
        for i in range(8)
        for j in range(i + 1, 8)
        if abs(float(design.circuit_matrix[i][j])) > 1.0e-10
    }
    bound_edges = {tuple(sorted(tuple(item["circuit_edge"]))) for item in design.coupling_bindings}
    record("every_circuit_edge_has_one_physical_feature", allowed_edges == bound_edges, {"missing": sorted(allowed_edges - bound_edges), "extra": sorted(bound_edges - allowed_edges)})
    duplicate_edge_bindings = []
    for edge in bound_edges:
        matches = [item for item in design.coupling_bindings if tuple(sorted(tuple(item["circuit_edge"]))) == edge]
        if len(matches) != 1:
            duplicate_edge_bindings.append({"edge": list(edge), "count": len(matches)})
    record("one_primary_binding_per_circuit_edge", not duplicate_edge_bindings, duplicate_edge_bindings)

    binding_mismatches = []
    for item in design.coupling_bindings:
        left, right = item["circuit_edge"]
        expected = float(design.circuit_matrix[MODE_INDEX[left]][MODE_INDEX[right]])
        observed = float(item["normalized_matrix_value"])
        if abs(expected - observed) > 1.0e-12:
            binding_mismatches.append(
                {"edge": [left, right], "matrix": expected, "binding": observed}
            )
    record("binding_values_match_exact_matrix", not binding_mismatches, binding_mismatches)

    by_id = {primitive.id: primitive for primitive in design.boxes}
    a1, b1 = by_id["air_a1_cavity"], by_id["air_b1_cavity"]
    lower_wall = b1.bounds_mm[0][1] - a1.bounds_mm[1][1]
    lower_required = float(design.physical_spec["manufacturing"]["lower_upper_path_wall_mm"])
    record(
        "lower_paths_retain_two_mm_wall",
        abs(lower_wall - lower_required) <= 1.0e-9,
        {"observed_mm": lower_wall, "required_mm": lower_required},
    )

    c1 = by_id["air_c1_cavity"]
    interlayer = c1.bounds_mm[0][2] - max(a1.bounds_mm[1][2], b1.bounds_mm[1][2])
    interlayer_required = float(design.physical_spec["manufacturing"]["interlayer_septum_mm"])
    record(
        "upper_path_retain_two_mm_interlayer_septum",
        abs(interlayer - interlayer_required) <= 1.0e-9,
        {"observed_mm": interlayer, "required_mm": interlayer_required},
    )

    cross_contact_expectations = {
        "air_cross_ay_by": {"air_a2_cavity", "air_b2_cavity"},
        "air_cross_ay_cy": {"air_a2_cavity", "air_c2_cavity"},
        "air_cross_by_cy": {"air_b2_cavity", "air_c2_cavity"},
    }
    cross_errors = []
    for feature_id, expected_cavities in cross_contact_expectations.items():
        observed_cavities = {
            other
            for left, right in actual
            if feature_id in {left, right}
            for other in ({left, right} - {feature_id})
            if other.endswith("_cavity")
        }
        if observed_cavities != expected_cavities:
            cross_errors.append(
                {
                    "feature_id": feature_id,
                    "expected": sorted(expected_cavities),
                    "observed": sorted(observed_cavities),
                }
            )
    record("cross_slots_touch_only_named_cavities", not cross_errors, cross_errors)

    access_errors = []
    for primitive in design.boxes:
        if primitive.role != "rectangular_te101_cavity":
            continue
        lower = primitive.id.startswith(("air_a", "air_b"))
        expected_access = "lower_body_top_face" if lower else "upper_body_bottom_face"
        expected_surface = 13.16 if lower else 15.16
        actual_surface = primitive.bounds_mm[1][2] if lower else primitive.bounds_mm[0][2]
        if primitive.machining_access != expected_access or abs(actual_surface - expected_surface) > 1.0e-9:
            access_errors.append(primitive.id)
    record("all_cavities_open_to_declared_split_face", not access_errors, access_errors)

    weak_bore = by_id["air_b_load_iris"]
    bore_ok = (
        isinstance(weak_bore, R3DCylinder)
        and 2.0 * weak_bore.radius_mm
        >= float(design.physical_spec["manufacturing"]["min_drilled_hole_mm"])
    )
    record("weak_output_bore_is_drillable", bore_ok, weak_bore.to_dict())

    risk_text = " ".join(design.physical_spec.get("known_feasibility_risks", []))
    record(
        "overmoded_feed_plenum_risk_is_explicit",
        "plenums are overmoded" in risk_text,
        risk_text,
    )

    # WR-90 modal gate over the declared sweep.
    c0 = 299_792_458.0
    a = float(design.physical_spec["waveguide"]["broad_wall_mm"]) * 1.0e-3
    b = float(design.physical_spec["waveguide"]["narrow_wall_mm"]) * 1.0e-3
    cutoffs = {"TE10_hz": c0 / (2.0 * a), "TE20_hz": c0 / a, "TE01_hz": c0 / (2.0 * b)}
    sweep_low, sweep_high = design.physical_spec["performance"]["verification_sweep_hz"]
    modal_ok = cutoffs["TE10_hz"] < sweep_low and min(cutoffs["TE20_hz"], cutoffs["TE01_hz"]) > sweep_high
    record("wr90_single_mode_over_verification_sweep", modal_ok, {**cutoffs, "sweep_hz": [sweep_low, sweep_high]})

    port_ok = (
        design.ports[0].x_mm == -40.0
        and design.ports[1].x_mm == 87.0
        and design.ports[0].center_yz_mm == (0.0, 14.16)
        and design.ports[1].center_yz_mm == (0.0, 14.16)
        and design.ports[0].size_yz_mm == (22.86, 10.16)
        and design.ports[1].size_yz_mm == (22.86, 10.16)
    )
    record("ports_match_wr90_end_faces", port_ok, [port.to_dict() for port in design.ports])

    seed_only = all(item.get("calibrated") is False and item.get("fullwave_verified") is False for item in design.coupling_bindings)
    record("coupling_seed_is_not_promoted", seed_only, {"binding_count": len(design.coupling_bindings)})

    passed = not blockers
    return {
        "schema": CONSTRUCTION_SCHEMA,
        "encoding": ENCODING,
        "design_id": "hydra-r3d-xband-v1",
        "artifact_id": design.artifact_id,
        "passed": passed,
        "geometry_sha256": design.geometry_sha256,
        "circuit_design_sha256": design.circuit_design_sha256,
        "checks": checks,
        "blockers": blockers,
        "claims": {
            "dimensioned_geometry_generated": True,
            "construction_validated": passed,
            "electromagnetic_performance_validated": False,
            "manufacturing_process_validated": False,
            "hfss_run": "not_run",
            "scientific_spec_validated": False,
        },
    }


def hydra_r3d_stage(design: HydraR3DDesign, construction: Mapping[str, Any]) -> dict[str, Any]:
    passed = construction.get("passed") is True
    return {
        "schema": STAGE_SCHEMA,
        "encoding": ENCODING,
        "artifact_id": design.artifact_id,
        "circuit_design_sha256": design.circuit_design_sha256,
        "geometry_sha256": design.geometry_sha256,
        "stage": "construction_validated" if passed else "generated",
        "construction": {
            "state": "passed" if passed else "failed",
            "check_count": len(construction.get("checks", [])),
            "performance_claim": False,
        },
        "fullwave": {
            "state": "not_requested",
            "job_id": None,
            "simir_sha256": None,
            "scientific_spec_validated": False,
        },
        "blockers": list(construction.get("blockers", [])),
        "claim_scope": (
            "hash-bound dimensioned geometry passed deterministic construction checks; "
            "no full-wave or manufacturing-performance evidence"
            if passed
            else "dimensioned geometry generated; construction validation failed"
        ),
    }


def hydra_r3d_layout_payload(design: HydraR3DDesign) -> dict[str, Any]:
    """Return an RFfabDT-inspired stable-ref physical layout IR."""

    resonators = [box for box in design.boxes if box.role == "rectangular_te101_cavity"]
    routes = [box for box in design.boxes if box.circuit_edge is not None and "cavity" not in box.role]
    return {
        "schema": LAYOUT_SCHEMA,
        "encoding": ENCODING,
        "design_id": "hydra-r3d-xband-v1",
        "circuit_design_sha256": design.circuit_design_sha256,
        "geometry_sha256": design.geometry_sha256,
        "placements": [
            {
                "ref": box.id,
                "electrical_mode": next(
                    (item["mode"] for item in design.physical_spec["cavities"] if item["physical_id"] == box.id),
                    None,
                ),
                "center_mm": list(box.center_mm),
                "size_mm": list(box.size_mm),
            }
            for box in resonators
        ],
        "routes": [
            {
                "ref": box.id,
                "net": "--".join(box.circuit_edge or ()),
                "kind": box.role,
                "center_mm": list(box.center_mm),
                "size_mm": list(box.size_mm),
                "machining_access": box.machining_access,
            }
            for box in routes
        ],
        "drc": "see construction_validation.yaml",
        "provenance": RFABDT_PROVENANCE,
    }


def hydra_r3d_fabrication_payload(design: HydraR3DDesign) -> dict[str, Any]:
    return {
        "schema": FABRICATION_SCHEMA,
        "encoding": ENCODING,
        "design_id": "hydra-r3d-xband-v1",
        "geometry_sha256": design.geometry_sha256,
        "process": design.physical_spec["manufacturing"],
        "parts": [
            {"id": "lower_cavity_body", "z_mm": [0.0, 13.16], "material": "6061_t6_candidate"},
            {"id": "coupling_septum", "z_mm": [13.16, 15.16], "material": "6061_t6_candidate"},
            {"id": "upper_cavity_body", "z_mm": [15.16, 28.32], "material": "6061_t6_candidate"},
        ],
        "material_status": "candidate_only_not_characterized",
        "toolpaths_generated": False,
        "watertight_brep_generated": False,
        "manufacturing_validated": False,
    }


def hydra_r3d_optimization_contract(design: HydraR3DDesign) -> dict[str, Any]:
    """Return the bounded inverse-design and evidence contract for this seed.

    This is deliberately a workflow contract, not a claim that a trained
    surrogate or calibrated aperture inverse already exists.
    """

    design.validate_integrity()
    construction = validate_hydra_r3d_construction(design)
    cavity_variables = []
    for cavity in design.physical_spec["cavities"]:
        nominal = float(cavity["length_mm"])
        cavity_variables.append(
            {
                "id": f"length_{cavity['mode']}_mm",
                "physical_ref": cavity["physical_id"],
                "nominal": nominal,
                "lower": nominal - 1.5,
                "upper": nominal + 1.5,
                "unit": "mm",
            }
        )
    coupling_variables = []
    for binding in design.coupling_bindings:
        parameter = dict(binding["geometry_parameter"])
        if "diameter_mm" in parameter:
            variable = {
                "id": f"diameter_{binding['feature_id']}_mm",
                "physical_ref": binding["feature_id"],
                "nominal": float(parameter["diameter_mm"]),
                "lower": 0.6,
                "upper": 3.0,
                "unit": "mm",
            }
        elif "width_mm" in parameter:
            variable = {
                "id": f"width_{binding['feature_id']}_mm",
                "physical_ref": binding["feature_id"],
                "nominal": float(parameter["width_mm"]),
                "lower": 1.0,
                "upper": 16.0,
                "unit": "mm",
            }
        else:
            x0, x1 = parameter["x_span_mm"]
            variable = {
                "id": f"x_span_{binding['feature_id']}_mm",
                "physical_ref": binding["feature_id"],
                "nominal": [float(x0), float(x1)],
                "center_shift_bounds": [-4.0, 4.0],
                "unit": "mm",
            }
        coupling_variables.append(variable)

    return {
        "schema": OPTIMIZATION_SCHEMA,
        "encoding": ENCODING,
        "artifact_id": design.artifact_id,
        "geometry_sha256": design.geometry_sha256,
        "design_integrity_sha256": design.integrity_sha256,
        "input_contract": {
            "required": [
                "center frequency and bandwidth",
                "return-loss and finite-zero mask",
                "exact three-path graph plus allowed cross edges",
                "port standard and mode policy",
                "material ranges",
                "manufacturing bounds and tolerance distribution",
                "robustness objective and acceptance confidence",
            ],
            "this_fixture": {
                "circuit_spec": dict(design.circuit_spec),
                "manufacturing": dict(design.physical_spec["manufacturing"]),
                "material_candidate": dict(design.physical_spec["material_candidate"]),
            },
        },
        "decision_variables": {
            "cavity_lengths": cavity_variables,
            "coupling_features": coupling_variables,
            "plenum_length_mm": {"nominal": 10.0, "lower": 8.0, "upper": 15.0},
            "interlayer_septum_mm": {"nominal": 2.0, "lower": 1.5, "upper": 3.0},
        },
        "hard_constraints": [
            "retain exactly the 12 named circuit-to-geometry coupling bindings",
            "forbid source-load bypass and all off-template cavity contacts",
            "retain at least 1.5 mm metal ligament",
            "keep both port reference planes exact WR-90 and TE10-identifiable",
            "keep all six intended resonances and exclude unexplained extra poles",
            "satisfy reciprocity and passive power bounds",
            "pass deterministic construction validation after every geometry mutation",
        ],
        "objectives": {
            "primary": "minimize dense complex S11/S21 error to the loss-calibrated Hydra target",
            "secondary": [
                "maximize worst-case return loss in the mapped passband",
                "minimize passband insertion loss",
                "place four notches at their exact blocker frequencies",
                "minimize sensitivity under declared fabrication/material distributions",
            ],
        },
        "fast_search": {
            "stage_1": "circuit-exact topology and analytic cavity seed",
            "stage_2": "coupon-calibrated differentiable or ensemble surrogate ranks large batches",
            "stage_3": "uncertainty-aware active learning selects new truth simulations",
            "stage_4": "reduced/full-wave screens candidates; HFSS is the final numerical oracle",
            "nuhertz_role": "conventional equal-order baseline and seed only; not arbitrary branched-3D verification",
            "surrogate_current_state": "not_trained_for_this_geometry_family",
        },
        "promotion_ladder": [
            {
                "stage": "circuit_exact",
                "guarantee": "the ideal coupling matrix reproduces the requested two-port rational response",
            },
            {
                "stage": "construction_validated",
                "guarantee": "the exact hash-bound CAD graph passes deterministic topology and manufacturing-rule checks",
            },
            {
                "stage": "surrogate_screened",
                "guarantee": "only an uncertainty-bounded prediction inside its recorded calibration envelope",
            },
            {
                "stage": "fullwave_validated",
                "guarantee": "the exact model passed solver ownership, readback, convergence, mesh, and RF-result gates",
            },
            {
                "stage": "robustness_validated",
                "guarantee": (
                    "299 independent zero-failure truth trials establish a >99% success lower bound "
                    "at 95% one-sided confidence only for the sampled distribution"
                ),
            },
            {
                "stage": "measured",
                "guarantee": "fabricated hardware met the recorded calibrated measurement mask",
            },
        ],
        "current_evidence": {
            "circuit_exact": True,
            "construction_validated": construction["passed"] is True,
            "step_readback_validated": False,
            "surrogate_trained": False,
            "coupon_calibration_run": False,
            "hfss_run": "not_run",
            "measured": False,
        },
        "non_guarantees": [
            "a learned model cannot guarantee arbitrary out-of-distribution exotic geometry",
            "circuit exactness does not prove that nominal apertures realize the coupling matrix",
            "one converged solver run does not prove fabrication yield",
            "no claim of unprecedented two-port behavior or human impossibility is made",
        ],
    }


def hydra_r3d_simir(design: HydraR3DDesign) -> dict[str, Any]:
    """Lower the validated construction grammar to the production SimIR shape."""

    construction = validate_hydra_r3d_construction(design)
    if construction["passed"] is not True:
        raise ValueError(f"Hydra-R3D construction failed: {construction['blockers']}")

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
        if isinstance(box, R3DCylinder):
            geometry = {
                "kind": "cylinder",
                "parameters": {
                    "axis": box.axis,
                    "radius": box.radius_mm,
                    "height": box.length_mm,
                },
            }
        else:
            geometry = {"kind": "box", "parameters": {"size": list(box.size_mm)}}
        nodes.append(
            {
                "id": box.id,
                "kind": "fixture",
                "label": box.id,
                "semantic_tags": ["hydra_r3d", "air_void", box.role],
                "frame": frame_id,
                "geometry": geometry,
                # Keep the solved medium explicit.  The HFSS runner must
                # resolve the reviewed built-in vacuum material; an implicit
                # primitive default is not accepted as production evidence.
                "material_slots": [{"slot": "body", "material_id": "mat_vacuum"}],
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
                "semantic_tags": ["hydra_r3d", "wave_port_sheet", port.outward_normal],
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
                    "integration_line": {
                        "start": list(port.integration_line_mm[0]),
                        "end": list(port.integration_line_mm[1]),
                    },
                    # The reviewed modal wave-port lowerer does not pass these
                    # fields to PyAEDT, but its current strict schema requires
                    # two distinct existing nodes.
                    "signal_node": root_id,
                    "reference_node": "air_output_lead",
                    "impedance_ohm": 50.0,
                    # WR-90 is single-mode throughout the verification sweep.
                    # Keeping this at one makes the exported network a true
                    # two-port .s2p instead of an accidental six-modal-port
                    # .s6p file.
                    "modes": 1,
                    "characteristic_impedance": "Zpi",
                    # Retain HFSS modal Zpi normalization.  A fixed 50-ohm
                    # renormalization can hide waveguide-port impedance drift
                    # and is forbidden for the v2 verification case.
                    "renormalize": False,
                    "deembed_distance": {"value": 0.0, "unit": "mm"},
                    "create_pec_cap": False,
                },
            }
        )

    return {
        "schema": {"name": "metaclaw.simir", "version": "0.1"},
        "metadata": {
            "id": "hydra_r3d_xband_v2",
            "created_at": "2026-08-16T00:00:00Z",
            "title": "Hydra-R3D X-band three-path six-cavity filter seed",
            "description": (
                "Construction-validated ideal-PEC air-volume model; aperture values are uncalibrated seeds and "
                "no full-wave performance claim is present."
            ),
            "version": "2.0.0",
            "intent": {
                "task_type": "custom",
                "summary": "Verify a 1-to-3, three parallel two-cavity path, 3-to-1 X-band filter geometry.",
                "audience": "engineer",
                "metrics": ["s_parameters", "modal_identity", "coupling_matrix_fit"],
            },
            "source_refs": [
                {
                    "id": "hydra_circuit",
                    "kind": "generated",
                    "label": "MetaClaw circuit-exact Hydra-6 coupling matrix",
                },
                {
                    "id": "rfabdt_architecture",
                    "kind": "vendor_library",
                    "label": "RFfabDT IR/DRC architecture concepts (MIT)",
                    "uri": "https://github.com/baichengchen/RFfabDT",
                    "license_note": "MIT; no runtime code imported",
                },
            ],
            "bindings": {
                "circuit_design_sha256": design.circuit_design_sha256,
                "geometry_sha256": design.geometry_sha256,
                "construction_validation_sha256": canonical_sha256(construction),
            },
            "execution_admission": {
                "hfss_launch_admitted": False,
                "state": "translation_only",
                "blockers": [
                    "canonical bound-input/runtime bootstrap is not implemented for Hydra-R3D",
                    "native setup, mesh, Boolean, and wave-port readback gates are incomplete",
                    "convergence and result-semantic promotion gates are incomplete",
                    "coupling and external-Q coupon calibration has not run",
                ],
            },
        },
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
        "materials": [
            {
                "id": "mat_vacuum",
                "name": "vacuum",
                "aliases": ["vacuum", "air_void"],
                "domains": {"em": {}},
                "composition": [],
                "provenance": [
                    {
                        "id": "hydra_vacuum_library_reference",
                        "kind": "generated",
                        "label": "Reviewed AEDT built-in vacuum material",
                    }
                ],
                "backend_names": {"hfss": "vacuum", "ansys_aedt": "vacuum"},
            }
        ],
        "nodes": nodes,
        "relations": relations,
        "excitations": excitations,
        "sensors": [],
        "boundaries": [
            {
                "id": "hydra_pec_walls",
                "kind": "pec",
                "target": root_id,
                "properties": {
                    "selection": "exterior_faces_except_ports",
                    "exclude_nodes": ["port_sheet_p1", "port_sheet_p2"],
                },
            }
        ],
        "studies": [
            {
                "id": "hydra_r3d_setup",
                "kind": "fem_frequency_domain",
                "target_nodes": [root_id],
                "frequency": {"value": 10.0, "unit": "GHz"},
                "sweeps": [
                    {
                        "name": "HydraSweep",
                        "type": "linear_count",
                        "sweep_type": "Discrete",
                        "start": {"value": 8.5, "unit": "GHz"},
                        "stop": {"value": 11.8, "unit": "GHz"},
                        "points": 661,
                        "save_fields": False,
                        "save_rad_fields": False,
                    }
                ],
                "mesh": {
                    "resolution": "adaptive",
                    "local_refinements": [
                        {
                            "id": "hydra_air_lambda20",
                            "target": root_id,
                            "max_length": {"value": 2.0, "unit": "mm"},
                            "maximum_elements": None,
                            "inside_selection": True,
                        }
                    ],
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
                        "aperture_mesh_mm": 0.2,
                        "weak_bore_mesh_mm": 0.15,
                        "final_sweep_type": "Discrete",
                        "final_sweep_spacing_hz": 5.0e6,
                        "current_adapter_applies_setup_policy": True,
                        "current_adapter_applies_aperture_mesh_policy": False,
                    },
                },
                "outputs": [
                    {
                        "kind": "s_parameters",
                        "target": "network_parameters",
                        "format": "touchstone",
                        "properties": {"sweep": "HydraSweep"},
                    },
                    {
                        "kind": "s_parameters",
                        "target": "S11",
                        "format": "csv",
                        "properties": {
                            "expression": "dB(S(1,1))",
                            "report_name": "Hydra_R3D_S11",
                            "setup_sweep": "HydraSweep",
                            "report_category": "modal_solution",
                            "primary_sweep": "Freq",
                        },
                    },
                    {
                        "kind": "s_parameters",
                        "target": "S21",
                        "format": "csv",
                        "properties": {
                            "expression": "dB(S(2,1))",
                            "report_name": "Hydra_R3D_S21",
                            "setup_sweep": "HydraSweep",
                            "report_category": "modal_solution",
                            "primary_sweep": "Freq",
                        },
                    },
                ],
            }
        ],
        "adapter_policy": {
            "preferred_targets": ["hfss"],
            "accuracy_mode": "engineering",
            "max_runtime_s": 14400.0,
            "max_memory_gb": 64.0,
            "require_loss_report": True,
            "allow_surrogates": False,
        },
    }


def hydra_r3d_cutaway_svg(design: HydraR3DDesign) -> str:
    """Render paired lower/upper top views from the structured air primitives."""

    width, height = 1180, 790
    margin_x = 72.0
    panel_width = width - 2.0 * margin_x
    panel_height = 250.0
    scale_x = panel_width / 127.0
    scale_y = panel_height / 67.72

    def xy(
        primitive: R3DBox | R3DCylinder,
        panel_top: float,
    ) -> tuple[float, float, float, float]:
        low, high = primitive.bounds_mm
        x = margin_x + (low[0] + 40.0) * scale_x
        y = panel_top + (33.86 - high[1]) * scale_y
        return x, y, (high[0] - low[0]) * scale_x, (high[1] - low[1]) * scale_y

    palette = {
        "rectangular_te101_cavity": "#dbeafe",
        "one_to_three_divider": "#c4b5fd",
        "three_to_one_recombiner": "#c4b5fd",
        "wr90_input_lead": "#bfdbfe",
        "wr90_output_lead": "#bfdbfe",
        "source_coupling_iris": "#fdba74",
        "load_coupling_iris": "#fdba74",
        "inter_resonator_iris": "#f59e0b",
        "weak_output_circular_bore": "#fb7185",
        "output_branch_duct": "#bae6fd",
        "lower_shared_wall_cross_coupling_window": "#e11d48",
        "interlayer_septum_cross_coupling_slot": "#0f766e",
    }
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
        '<title id="title">Hydra-R3D dimensioned three-path filter cutaway</title>',
        '<desc id="desc">Paired lower and upper layer views of a WR-90 input, one-to-three plenum, three parallel two-cavity paths, three local cross-couplings, recombiner, and output. Construction validated; full-wave not run.</desc>',
        '<rect width="1180" height="790" fill="#f8fafc"/>',
        '<text x="70" y="48" font-family="Arial,sans-serif" font-size="27" font-weight="700" fill="#0f172a">Hydra-R3D: 1-to-3 / three two-cavity paths / recombine</text>',
        '<text x="70" y="78" font-family="Arial,sans-serif" font-size="16" fill="#b45309">CONSTRUCTION-VALIDATED GEOMETRY SEED — NO FULL-WAVE PERFORMANCE CLAIM</text>',
    ]
    panels = (
        ("LOWER BODY — paths A and B", 125.0, 3.0, 13.16),
        ("UPPER BODY — path C; teal slots couple through the removable septum", 455.0, 15.16, 25.32),
    )
    for panel_label, panel_top, z0, z1 in panels:
        lines.append(
            f'<text x="{margin_x:.1f}" y="{panel_top-16:.1f}" font-family="Arial,sans-serif" font-size="17" font-weight="700" fill="#334155">{panel_label}</text>'
        )
        lines.append(
            f'<rect x="{margin_x:.1f}" y="{panel_top:.1f}" width="{panel_width:.1f}" height="{panel_height:.1f}" rx="10" fill="#e5e7eb" stroke="#475569" stroke-width="2"/>'
        )
        visible = [
            item
            for item in design.boxes
            if item.bounds_mm[1][2] > z0 - 1.0e-9 and item.bounds_mm[0][2] < z1 + 1.0e-9
        ]
        visible.sort(
            key=lambda item: (
                item.role in {
                    "lower_shared_wall_cross_coupling_window",
                    "interlayer_septum_cross_coupling_slot",
                },
                item.id,
            )
        )
        for primitive in visible:
            x, y, w, h = xy(primitive, panel_top)
            color = palette.get(primitive.role, "#fde68a")
            cross = "cross_coupling" in primitive.role
            dash = ' stroke-dasharray="7 4"' if cross else ""
            if isinstance(primitive, R3DCylinder):
                lines.append(
                    f'<ellipse cx="{x+w/2:.3f}" cy="{y+h/2:.3f}" rx="{max(w/2,2):.3f}" ry="{max(h/2,2):.3f}" fill="{color}" stroke="#334155" stroke-width="1.5"{dash}/>'
                )
            else:
                lines.append(
                    f'<rect x="{x:.3f}" y="{y:.3f}" width="{w:.3f}" height="{h:.3f}" rx="3" fill="{color}" fill-opacity="0.90" stroke="#334155" stroke-width="1.3"{dash}/>'
                )
            if primitive.role == "rectangular_te101_cavity":
                label = primitive.id.removeprefix("air_").removesuffix("_cavity").upper()
                lines.append(
                    f'<text x="{x+w/2:.3f}" y="{y+h/2+6:.3f}" text-anchor="middle" font-family="Arial,sans-serif" font-size="16" font-weight="700" fill="#1e3a8a">{label}</text>'
                )
    lines.extend(
        [
            '<text x="72" y="744" font-family="Arial,sans-serif" font-size="14" fill="#475569">Blue: six TE101 cavity seeds · orange: base-path irises · red: Ay–By wall window · teal dashed: Ay/By–Cy septum slots</text>',
            '<text x="72" y="770" font-family="Arial,sans-serif" font-size="14" fill="#475569">External envelope 127 × 67.72 × 28.32 mm · WR-90 ports · lower body + 2 mm coupling septum + upper body</text>',
            '</svg>',
        ]
    )
    return "\n".join(lines) + "\n"


def hydra_r3d_isometric_svg(design: HydraR3DDesign) -> str:
    """Render a deterministic isometric construction view without a CAD renderer."""

    design.validate_integrity()
    width, height = 1280, 760
    margin_x, margin_top, margin_bottom = 70.0, 115.0, 85.0

    def raw(point: tuple[float, float, float]) -> tuple[float, float]:
        x, y, z = point
        return (0.866025403784 * (x - y), 0.5 * (x + y) - z)

    envelope = design.physical_spec["envelope"]
    ex0, ey0, ez0 = (float(item) for item in envelope["origin_mm"])
    esx, esy, esz = (float(item) for item in envelope["size_mm"])
    ex1, ey1, ez1 = ex0 + esx, ey0 + esy, ez0 + esz
    envelope_points = [
        raw((x, y, z))
        for x in (ex0, ex1)
        for y in (ey0, ey1)
        for z in (ez0, ez1)
    ]
    min_u = min(item[0] for item in envelope_points)
    max_u = max(item[0] for item in envelope_points)
    min_v = min(item[1] for item in envelope_points)
    max_v = max(item[1] for item in envelope_points)
    scale = min(
        (width - 2.0 * margin_x) / (max_u - min_u),
        (height - margin_top - margin_bottom) / (max_v - min_v),
    )

    def project(point: tuple[float, float, float]) -> tuple[float, float]:
        u, v = raw(point)
        return (
            margin_x + (u - min_u) * scale,
            margin_top + (max_v - v) * scale,
        )

    def polygon(points: Sequence[tuple[float, float, float]]) -> str:
        return " ".join(f"{x:.2f},{y:.2f}" for x, y in (project(item) for item in points))

    def cuboid_faces(
        low: tuple[float, float, float],
        high: tuple[float, float, float],
    ) -> tuple[str, str, str]:
        x0, y0, z0 = low
        x1, y1, z1 = high
        top = polygon(((x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)))
        front = polygon(((x0, y0, z0), (x1, y0, z0), (x1, y0, z1), (x0, y0, z1)))
        side = polygon(((x1, y0, z0), (x1, y1, z0), (x1, y1, z1), (x1, y0, z1)))
        return top, front, side

    palette = {
        "rectangular_te101_cavity": ("#60a5fa", "#2563eb", "#1d4ed8"),
        "one_to_three_divider": ("#a78bfa", "#7c3aed", "#6d28d9"),
        "three_to_one_recombiner": ("#a78bfa", "#7c3aed", "#6d28d9"),
        "wr90_input_lead": ("#93c5fd", "#3b82f6", "#2563eb"),
        "wr90_output_lead": ("#93c5fd", "#3b82f6", "#2563eb"),
        "source_coupling_iris": ("#fdba74", "#f97316", "#ea580c"),
        "load_coupling_iris": ("#fdba74", "#f97316", "#ea580c"),
        "weak_output_circular_bore": ("#fb7185", "#e11d48", "#be123c"),
        "inter_resonator_iris": ("#fbbf24", "#d97706", "#b45309"),
        "output_branch_duct": ("#7dd3fc", "#0284c7", "#0369a1"),
        "lower_shared_wall_cross_coupling_window": ("#fb7185", "#e11d48", "#be123c"),
        "interlayer_septum_cross_coupling_slot": ("#2dd4bf", "#0f766e", "#115e59"),
    }
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img" aria-labelledby="title desc">',
        '<title id="title">Hydra-R3D isometric air-path construction</title>',
        '<desc id="desc">Isometric view of the one-to-three input plenum, six cavities in three paths on two layers, local cross-coupling slots, and three-to-one output plenum.</desc>',
        f'<rect width="{width}" height="{height}" fill="#f8fafc"/>',
        '<text x="70" y="45" font-family="Arial,sans-serif" font-size="28" font-weight="700" fill="#0f172a">Hydra-R3D stacked six-cavity construction</text>',
        '<text x="70" y="76" font-family="Arial,sans-serif" font-size="15" fill="#b45309">SHARP-WALL CAD SEED · 127 × 67.72 × 28.32 mm · FULL-WAVE NOT RUN</text>',
    ]

    for z0, z1, _label in (
        (0.0, 13.16, "LOWER BODY"),
        (13.16, 15.16, "2 mm SEPTUM"),
        (15.16, 28.32, "UPPER BODY"),
    ):
        top, front, side = cuboid_faces((ex0, ey0, z0), (ex1, ey1, z1))
        lines.append(f'<polygon points="{front}" fill="#94a3b8" fill-opacity="0.055" stroke="#64748b" stroke-width="1"/>')
        lines.append(f'<polygon points="{side}" fill="#64748b" fill-opacity="0.065" stroke="#64748b" stroke-width="1"/>')
        lines.append(f'<polygon points="{top}" fill="#cbd5e1" fill-opacity="0.075" stroke="#64748b" stroke-width="1.2"/>')
    lines.extend(
        [
            '<text x="1005" y="112" font-family="Arial,sans-serif" font-size="11" font-weight="700" fill="#64748b">THREE-PIECE HOUSING</text>',
            '<text x="1005" y="132" font-family="Arial,sans-serif" font-size="11" fill="#64748b">upper body 15.16–28.32 mm</text>',
            '<text x="1005" y="151" font-family="Arial,sans-serif" font-size="11" fill="#64748b">septum 13.16–15.16 mm</text>',
            '<text x="1005" y="170" font-family="Arial,sans-serif" font-size="11" fill="#64748b">lower body 0–13.16 mm</text>',
        ]
    )

    ordered = sorted(
        design.boxes,
        key=lambda item: (sum(item.center_mm), item.center_mm[2], item.id),
    )
    for primitive in ordered:
        low, high = primitive.bounds_mm
        top, front, side = cuboid_faces(low, high)
        colors = palette.get(primitive.role, ("#fde68a", "#f59e0b", "#d97706"))
        cross = "cross_coupling" in primitive.role
        dash = ' stroke-dasharray="5 3"' if cross else ""
        opacity = "0.82" if primitive.role == "rectangular_te101_cavity" else "0.64"
        lines.append(f'<polygon points="{front}" fill="{colors[1]}" fill-opacity="{opacity}" stroke="#334155" stroke-width="0.8"{dash}/>')
        lines.append(f'<polygon points="{side}" fill="{colors[2]}" fill-opacity="{opacity}" stroke="#334155" stroke-width="0.8"{dash}/>')
        lines.append(f'<polygon points="{top}" fill="{colors[0]}" fill-opacity="{opacity}" stroke="#334155" stroke-width="0.9"{dash}/>')

    mode_by_id = {
        str(item["physical_id"]): str(item["mode"])
        for item in design.physical_spec["cavities"]
    }
    for primitive in design.boxes:
        if primitive.role != "rectangular_te101_cavity":
            continue
        center = project(primitive.center_mm)
        label = mode_by_id[primitive.id]
        lines.append(
            f'<circle cx="{center[0]:.2f}" cy="{center[1]-4:.2f}" r="11" fill="#ffffff" fill-opacity="0.84" stroke="#1e3a8a" stroke-width="0.8"/>'
        )
        lines.append(
            f'<text x="{center[0]:.2f}" y="{center[1]:.2f}" text-anchor="middle" font-family="Arial,sans-serif" font-size="11" font-weight="700" fill="#0f172a">{label}</text>'
        )

    lines.extend(
        [
            '<rect x="70" y="694" width="18" height="12" fill="#60a5fa"/><text x="96" y="705" font-family="Arial,sans-serif" font-size="13" fill="#475569">six TE101 cavities</text>',
            '<rect x="270" y="694" width="18" height="12" fill="#fbbf24"/><text x="296" y="705" font-family="Arial,sans-serif" font-size="13" fill="#475569">base-path apertures</text>',
            '<rect x="500" y="694" width="18" height="12" fill="#2dd4bf"/><text x="526" y="705" font-family="Arial,sans-serif" font-size="13" fill="#475569">interlayer cross slots</text>',
            '<text x="70" y="736" font-family="Arial,sans-serif" font-size="13" fill="#64748b">Rendered from the same hash-bound primitives used by STEP and SimIR; cylinders are shown by their bounding envelope in this explanatory view.</text>',
            '</svg>',
        ]
    )
    return "\n".join(lines) + "\n"


__all__ = [
    "CONSTRUCTION_SCHEMA",
    "FABRICATION_SCHEMA",
    "GEOMETRY_SCHEMA",
    "HydraR3DDesign",
    "LAYOUT_SCHEMA",
    "OPTIMIZATION_SCHEMA",
    "R3DBox",
    "R3DCylinder",
    "R3DPort",
    "R3D_SCHEMA",
    "STAGE_SCHEMA",
    "canonical_sha256",
    "generate_hydra_r3d_design",
    "hydra_r3d_cutaway_svg",
    "hydra_r3d_fabrication_payload",
    "hydra_r3d_layout_payload",
    "hydra_r3d_isometric_svg",
    "hydra_r3d_optimization_contract",
    "hydra_r3d_simir",
    "hydra_r3d_spec",
    "hydra_r3d_stage",
    "validate_hydra_r3d_construction",
]
