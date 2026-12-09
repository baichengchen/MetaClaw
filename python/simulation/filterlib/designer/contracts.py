"""Versioned contracts shared by every Intelligent Filter Designer stage.

Every stage is a traceable transformation over these documents. Values are SI
internally (Hz, m, ohm, S/m, dB as positive magnitudes where named so). Each
document serialises to plain JSON-compatible dicts through ``to_dict`` and is
rebuilt with ``from_dict``; unknown schema identifiers are rejected.

Fidelity and capability labels are independent: an analytical response is not
a circuit response, a circuit response is not EM, and EM execution is not
convergence. No helper here upgrades one label into another.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field, fields
from typing import Any, Mapping, Sequence

REQUIREMENT_SCHEMA = "metaclaw.filter-requirement/1"
SYNTHESIS_SCHEMA = "metaclaw.filter-synthesis/1"
PHYSICAL_SCHEMA = "metaclaw.filter-physical/1"
EVALUATION_SCHEMA = "metaclaw.filter-evaluation/1"
DESIGN_RUN_SCHEMA = "metaclaw.filter-design-run/1"

FILTER_CLASSES = ("lowpass", "highpass", "bandpass", "bandstop")
PROTOTYPES = ("butterworth", "chebyshev")
TOPOLOGIES = (
    "stepped_impedance_lowpass",
    "parallel_coupled_bandpass",
    "hairpin_bandpass",
    "stub_bandstop",
)
# Ordered from cheapest/weakest to most expensive/strongest evidence. A label
# names what produced the numbers; it never implies the next label.
FIDELITIES = (
    "analytic",          # ideal lumped/prototype response
    "circuit",           # distributed microstrip network from drawn dimensions
    "reduced",           # assembled network corrected by EM substructure data
    "full_wave_harp",    # MetaHz HARP (harp_v1) full-layout solve
    "external_pngf",
    "external_openems",  # independent openEMS process (GPL, separate env)
    "external_hfss",
    "measured",
)
# Badge states shown to the user. ``em_converged`` requires a passing
# refinement study on the same revision; ``em_run`` is process completion only.
BADGES = ("synthesized", "circuit_only", "em_run", "em_converged", "externally_verified", "unsupported")
CAPABILITY_LABELS = ("ANALYTIC_SUPPORTED", "GEOMETRY_CALIBRATED", "HARP_SUPPORTED", "HARP_QUALIFIED", "EXTERNAL_VERIFIED")
EVALUATION_STATUSES = ("completed", "unqualified", "rejected", "failed", "cancelled")
JOB_STATES = ("QUEUED", "ADMITTED", "PREPARED", "RUNNING", "POSTPROCESS", "QUALIFYING",
              "COMPLETED", "REJECTED", "FAILED", "CANCELLED")
TERMINAL_JOB_STATES = ("COMPLETED", "REJECTED", "FAILED", "CANCELLED")


class ContractError(ValueError):
    """A document violates its versioned contract."""


class ModelDomainError(ContractError):
    """A valid design lies outside an evaluator model's admissible domain.

    The design is not evaluable by that model; a search may reject the
    candidate and continue, unlike a contract or evaluator failure.
    """


def _finite(name: str, value: Any, *, positive: bool = False, nonnegative: bool = False) -> float:
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ContractError(f"{name} must be a number") from exc
    if not math.isfinite(number):
        raise ContractError(f"{name} must be finite")
    if positive and number <= 0:
        raise ContractError(f"{name} must be positive")
    if nonnegative and number < 0:
        raise ContractError(f"{name} must be nonnegative")
    return number


def _optional(name: str, value: Any, **kw: bool) -> float | None:
    return None if value is None else _finite(name, value, **kw)


def _choice(name: str, value: Any, allowed: Sequence[str]) -> str:
    if value not in allowed:
        raise ContractError(f"{name} must be one of {', '.join(allowed)}; got {value!r}")
    return str(value)


def _check_schema(data: Mapping[str, Any], expected: str) -> None:
    if not isinstance(data, Mapping):
        raise ContractError("document must be a mapping")
    if data.get("schema") != expected:
        raise ContractError(f"expected schema {expected}; got {data.get('schema')!r}")


def _canonical_numbers(value: Any) -> Any:
    # Transports (YAML/JSON in the browser) may write 5800000000.0 as an
    # integer; identity must not depend on that, so every number is a float.
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return value
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, Mapping):
        return {str(k): _canonical_numbers(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_canonical_numbers(v) for v in value]
    return value


def canonical_json(value: Any) -> str:
    """Deterministic JSON text: sorted keys, no whitespace, finite floats only."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def revision_id(document: Mapping[str, Any]) -> str:
    """Content identity of a document, excluding its own ``revision`` field.

    Used to bind evaluations and exports to the exact design they describe and
    as a cache key component. It is an identity, not a verification step.
    """
    body = {k: v for k, v in document.items() if k != "revision"}
    # Integers and integer-valued floats must give the same identity.
    return hashlib.sha256(canonical_json(_canonical_numbers(body)).encode("utf-8")).hexdigest()[:24]


def _from_fields(cls, data: Mapping[str, Any]):
    names = {f.name for f in fields(cls)}
    return cls(**{k: v for k, v in data.items() if k in names})


# --------------------------------------------------------------------------
# FilterRequirementV1
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Substrate:
    """Dielectric + metal description. ``source`` names where values came from."""
    id: str
    eps_r: float
    tan_delta: float
    height_m: float
    copper_thickness_m: float = 35e-6
    conductivity_s_per_m: float = 5.8e7
    roughness_rms_m: float = 0.0
    source: str = "user"          # "library:<id>" | "user" | "default"
    dispersion_note: str = ""     # e.g. FR-4 frequency/lot variation warning

    def validate(self) -> "Substrate":
        _finite("eps_r", self.eps_r, positive=True)
        if self.eps_r < 1:
            raise ContractError("eps_r must be >= 1")
        _finite("tan_delta", self.tan_delta, nonnegative=True)
        _finite("height_m", self.height_m, positive=True)
        _finite("copper_thickness_m", self.copper_thickness_m, nonnegative=True)
        _finite("conductivity_s_per_m", self.conductivity_s_per_m, positive=True)
        _finite("roughness_rms_m", self.roughness_rms_m, nonnegative=True)
        return self


@dataclass(frozen=True)
class StopbandRequirement:
    f_low_hz: float
    f_high_hz: float
    min_attenuation_db: float


@dataclass(frozen=True)
class ManufacturingRules:
    min_trace_m: float = 1.0e-4
    min_gap_m: float = 1.0e-4
    min_via_drill_m: float = 2.0e-4
    min_annular_ring_m: float = 1.0e-4
    copper_edge_clearance_m: float = 2.5e-4


@dataclass(frozen=True)
class FilterRequirement:
    """Typed user goal. Passband edges are explicit; no stopband is invented.

    ``passband_low_hz``/``passband_high_hz`` are the equal-ripple band edges
    that define the prototype transformation: the passband for bandpass, the
    cutoff for lowpass (high) / highpass (low), and for bandstop the edges of
    the rejected band (centre sqrt(f1 f2), FBW from these edges). Point
    attenuation requirements use a StopbandRequirement with f_low == f_high.
    """
    filter_class: str
    passband_low_hz: float | None = None      # None for lowpass
    passband_high_hz: float | None = None     # None for highpass
    ripple_db: float = 0.1
    min_return_loss_db: float = 15.0
    max_insertion_loss_db: float | None = None
    stopbands: tuple[StopbandRequirement, ...] = ()
    port_z0_ohm: float = 50.0
    group_delay_variation_max_s: float | None = None
    max_area_m2: float | None = None
    max_length_m: float | None = None
    substrate: Substrate | None = None
    manufacturing: ManufacturingRules = field(default_factory=ManufacturingRules)
    prototype: str | None = None              # pinned by user, else planner chooses
    order: int | None = None                  # pinned by user, else planner chooses
    topology: str | None = None               # pinned by user, else planner chooses
    priority_weights: Mapping[str, float] = field(default_factory=dict)
    # Each record: {"field","value","reason","source":"default|assumption|user"}
    assumptions: tuple[Mapping[str, Any], ...] = ()
    # Each record: {"field","message","severity":"error|warning"}
    ambiguities: tuple[Mapping[str, Any], ...] = ()
    schema: str = REQUIREMENT_SCHEMA

    def validate(self) -> "FilterRequirement":
        _choice("filter_class", self.filter_class, FILTER_CLASSES)
        lo = _optional("passband_low_hz", self.passband_low_hz, positive=True)
        hi = _optional("passband_high_hz", self.passband_high_hz, positive=True)
        if self.filter_class == "lowpass" and hi is None:
            raise ContractError("lowpass requires passband_high_hz (cutoff edge)")
        if self.filter_class == "highpass" and lo is None:
            raise ContractError("highpass requires passband_low_hz (cutoff edge)")
        if self.filter_class in ("bandpass", "bandstop"):
            if lo is None or hi is None or hi <= lo:
                raise ContractError(f"{self.filter_class} requires passband_low_hz < passband_high_hz")
        _finite("ripple_db", self.ripple_db, positive=True)
        _finite("min_return_loss_db", self.min_return_loss_db, positive=True)
        _finite("port_z0_ohm", self.port_z0_ohm, positive=True)
        _optional("max_insertion_loss_db", self.max_insertion_loss_db, positive=True)
        _optional("max_area_m2", self.max_area_m2, positive=True)
        _optional("max_length_m", self.max_length_m, positive=True)
        for band in self.stopbands:
            a = _finite("stopband.f_low_hz", band.f_low_hz, positive=True)
            b = _finite("stopband.f_high_hz", band.f_high_hz, positive=True)
            if b < a:
                raise ContractError("stopband f_high_hz must be >= f_low_hz")
            _finite("stopband.min_attenuation_db", band.min_attenuation_db, positive=True)
        if self.prototype is not None:
            _choice("prototype", self.prototype, PROTOTYPES)
        if self.topology is not None:
            _choice("topology", self.topology, TOPOLOGIES)
        if self.order is not None and (int(self.order) != self.order or not 1 <= self.order <= 15):
            raise ContractError("order must be an integer in 1..15")
        if self.substrate is not None:
            self.substrate.validate()
        return self

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "FilterRequirement":
        _check_schema(data, REQUIREMENT_SCHEMA)
        d = dict(data)
        d["stopbands"] = tuple(_from_fields(StopbandRequirement, b) for b in d.get("stopbands", ()))
        if d.get("substrate") is not None:
            d["substrate"] = _from_fields(Substrate, d["substrate"])
        d["manufacturing"] = _from_fields(ManufacturingRules, d.get("manufacturing") or {})
        d["assumptions"] = tuple(dict(x) for x in d.get("assumptions", ()))
        d["ambiguities"] = tuple(dict(x) for x in d.get("ambiguities", ()))
        d["priority_weights"] = dict(d.get("priority_weights") or {})
        return _from_fields(cls, d).validate()


# --------------------------------------------------------------------------
# SynthesisResultV1
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class SynthesisResult:
    """Deterministic network synthesis for one prototype/order/topology."""
    filter_class: str
    prototype: str
    order: int
    ripple_db: float
    g_values: tuple[float, ...]               # g0..g(N+1)
    center_hz: float | None                   # sqrt(f1 f2) for BP/BS
    fractional_bandwidth: float | None
    cutoff_hz: float | None                   # LP/HP edge
    # Nearest-neighbour coupling k[i,i+1] and external Q; None when the
    # topology is not a coupled-resonator design.
    couplings: tuple[float, ...] | None = None
    qe_in: float | None = None
    qe_out: float | None = None
    # Topology-specific electrical design (e.g. even/odd impedances per section,
    # Zhigh/Zlow and electrical lengths, stub impedances). Units in key names.
    electrical: Mapping[str, Any] = field(default_factory=dict)
    equations: tuple[str, ...] = ()           # formulas actually used, with conventions
    assumptions: tuple[str, ...] = ()
    validity_warnings: tuple[str, ...] = ()   # e.g. FBW too large for narrowband k/Qe
    topology: str | None = None
    schema: str = SYNTHESIS_SCHEMA

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SynthesisResult":
        _check_schema(data, SYNTHESIS_SCHEMA)
        d = dict(data)
        for key in ("g_values", "equations", "assumptions", "validity_warnings"):
            d[key] = tuple(d.get(key) or ())
        if d.get("couplings") is not None:
            d["couplings"] = tuple(d["couplings"])
        d["electrical"] = dict(d.get("electrical") or {})
        return _from_fields(cls, d)


# --------------------------------------------------------------------------
# FilterPhysicalDesignV1 — canonical scene shared by every solver and export
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Polygon:
    """Closed copper polygon on the top layer, vertices in metres, CCW, no repeat."""
    id: str
    net: str                                   # "signal" for the through net; resonators get own nets
    points: tuple[tuple[float, float], ...]
    role: str = ""                             # "feed", "resonator_1", "stub_2", ...


@dataclass(frozen=True)
class Port:
    id: str                                    # "P1", "P2"
    z0_ohm: float
    reference_plane_xy_m: tuple[float, float]  # point on the plane, at the trace centreline
    normal: tuple[float, float]                # unit vector pointing INTO the device
    trace_width_m: float
    kind: str = "microstrip_edge"              # adapter decides wave vs calibrated lumped
    net: str = "signal"


@dataclass(frozen=True)
class Layer:
    id: str
    z_bottom_m: float
    z_top_m: float
    eps_r: float = 1.0
    tan_delta: float = 0.0
    kind: str = "dielectric"                   # "dielectric" | "air"


@dataclass(frozen=True)
class FilterPhysicalDesign:
    topology: str
    parameters: Mapping[str, float]            # named design knobs, SI, e.g. "w_res_m"
    parameter_bounds: Mapping[str, tuple[float, float]]
    board_outline: tuple[tuple[float, float], ...]   # finite ground/substrate outline
    stackup: tuple[Layer, ...]                 # bottom→top, ground at z=0
    conductors: tuple[Polygon, ...]
    ports: tuple[Port, ...]
    copper_thickness_m: float
    conductivity_s_per_m: float | None         # None means PEC (idealised, no conductor loss)
    substrate_id: str
    manufacturing: ManufacturingRules = field(default_factory=ManufacturingRules)
    vias: tuple[Mapping[str, Any], ...] = ()   # {"id","xy_m","drill_m","pad_m","net"}
    annotations: tuple[str, ...] = ()          # first-order length deviations etc.
    synthesis_ref: str | None = None           # revision id of the SynthesisResult used
    revision: str = ""                          # revision_id(self.to_dict()), set by finalize()
    schema: str = PHYSICAL_SCHEMA

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def finalize(self) -> "FilterPhysicalDesign":
        from dataclasses import replace
        return replace(self, revision=revision_id(self.to_dict()))

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "FilterPhysicalDesign":
        _check_schema(data, PHYSICAL_SCHEMA)
        d = dict(data)
        d["stackup"] = tuple(_from_fields(Layer, x) for x in d.get("stackup", ()))
        d["conductors"] = tuple(
            _from_fields(Polygon, {**x, "points": tuple(tuple(p) for p in x["points"])})
            for x in d.get("conductors", ()))
        d["ports"] = tuple(
            _from_fields(Port, {**x, "reference_plane_xy_m": tuple(x["reference_plane_xy_m"]),
                                "normal": tuple(x["normal"])})
            for x in d.get("ports", ()))
        d["board_outline"] = tuple(tuple(p) for p in d.get("board_outline", ()))
        d["parameters"] = dict(d.get("parameters") or {})
        d["parameter_bounds"] = {k: tuple(v) for k, v in (d.get("parameter_bounds") or {}).items()}
        d["manufacturing"] = _from_fields(ManufacturingRules, d.get("manufacturing") or {})
        d["vias"] = tuple(dict(v) for v in d.get("vias", ()))
        d["annotations"] = tuple(d.get("annotations") or ())
        design = _from_fields(cls, d)
        if design.revision and design.revision != revision_id(design.to_dict()):
            raise ContractError("physical design revision does not match its content")
        return design


# --------------------------------------------------------------------------
# EvaluationV1
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Evaluation:
    """One engine's response for one design revision.

    ``s_matrix`` holds [frequency][row][col] complex values as [re, im] pairs,
    power-normalised to ``reference_impedance_ohm``. Columns are excitations.
    """
    engine: str                                # "analytic", "circuit:filterlib", "harp_v1", ...
    engine_version: str
    fidelity: str
    design_revision: str
    status: str
    frequencies_hz: tuple[float, ...] = ()
    s_matrix: tuple[Any, ...] = ()
    reference_impedance_ohm: float = 50.0
    runtime_s: Mapping[str, float] = field(default_factory=dict)   # per phase
    memory_bytes: Mapping[str, int] = field(default_factory=dict)  # host_peak, device_peak
    convergence: Mapping[str, Any] = field(default_factory=dict)
    qualifications: tuple[str, ...] = ()       # capability labels actually earned
    badge: str = "synthesized"
    errors: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()
    reciprocity_observed: float | None = None  # max |S21-S12|, observed not imposed
    passivity_max_singular_value: float | None = None
    artifacts: Mapping[str, str] = field(default_factory=dict)
    schema: str = EVALUATION_SCHEMA

    def validate(self) -> "Evaluation":
        _choice("fidelity", self.fidelity, FIDELITIES)
        _choice("status", self.status, EVALUATION_STATUSES)
        _choice("badge", self.badge, BADGES)
        for q in self.qualifications:
            _choice("qualification", q, CAPABILITY_LABELS)
        if self.badge == "em_converged" and self.fidelity not in ("full_wave_harp", "external_pngf", "external_openems", "external_hfss"):
            raise ContractError("em_converged badge requires a full-wave fidelity")
        if self.badge == "em_converged" and "HARP_QUALIFIED" not in self.qualifications and self.fidelity == "full_wave_harp":
            raise ContractError("em_converged HARP badge requires HARP_QUALIFIED")
        return self

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Evaluation":
        _check_schema(data, EVALUATION_SCHEMA)
        d = dict(data)
        for key in ("frequencies_hz", "s_matrix", "qualifications", "errors", "warnings"):
            d[key] = tuple(d.get(key) or ())
        return _from_fields(cls, d).validate()


def pack_s_matrix(s) -> tuple:
    """Complex ndarray [F, P, P] → nested [re, im] tuples."""
    return tuple(tuple(tuple((float(z.real), float(z.imag)) for z in row) for row in m) for m in s)


def unpack_s_matrix(packed):
    """Nested [re, im] tuples → complex ndarray [F, P, P]."""
    import numpy as np
    arr = np.asarray(packed, dtype=float)
    return arr[..., 0] + 1j * arr[..., 1]


# --------------------------------------------------------------------------
# DesignRunV1
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class DesignRun:
    run_id: str
    prompt: str
    requirement: Mapping[str, Any]             # FilterRequirement.to_dict()
    candidates: tuple[Mapping[str, Any], ...] = ()     # {"topology","order","prototype","score","reasons","rejected"}
    lineage: tuple[Mapping[str, Any], ...] = ()        # {"iteration","parent","design_revision","evaluation","action"}
    optimizer: Mapping[str, Any] = field(default_factory=dict)  # {"mode":"ga|ado","seed","budget","spent"}
    best_verified_revision: str | None = None
    best_predicted_revision: str | None = None
    exports: Mapping[str, str] = field(default_factory=dict)
    schema: str = DESIGN_RUN_SCHEMA

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DesignRun":
        _check_schema(data, DESIGN_RUN_SCHEMA)
        d = dict(data)
        d["candidates"] = tuple(dict(x) for x in d.get("candidates", ()))
        d["lineage"] = tuple(dict(x) for x in d.get("lineage", ()))
        return _from_fields(cls, d)


# --------------------------------------------------------------------------
# Response metrics shared by planner, optimizer and UI (sign conventions)
# --------------------------------------------------------------------------
def db20(x) -> Any:
    import numpy as np
    return 20.0 * np.log10(np.maximum(np.abs(x), 1e-300))


def insertion_loss_db(s21) -> Any:
    """IL = -20 log10 |S21| (positive dB)."""
    return -db20(s21)


def return_loss_db(s11) -> Any:
    """RL = -20 log10 |S11| (positive dB)."""
    return -db20(s11)
