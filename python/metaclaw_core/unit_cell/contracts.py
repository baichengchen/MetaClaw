"""Versioned unit-cell request, plan, label-record and seat-ledger contracts.

Implements the schemas named in proposal sections 2.3 (S0), 2.5 (admission
ladder), 2.6 (tiers) and 6/M0 (seat ledger). Everything is a plain validated
mapping so that records serialize as YAML data without object construction.

Directive conformance: no digest is computed here. Plan approval stores the
approved plan itself and is voided when a field-by-field comparison against
the current plan finds any difference. Native records reference identities
that the canonical route already computed (run id, request and SimIR
identities) and never recompute or re-verify them.

Owner decisions 1 to 13 of the proposal are unresolved. Nothing in this module
encodes a family, band, laminate, tolerance or seat budget as approved; every
such value is a caller-supplied parameter.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any

REQUEST_SCHEMA = "metaclaw.unit-cell-request/1"
LABEL_RECORD_SCHEMA = "metaclaw.unit-cell-label-record/1"
PLAN_SCHEMA = "metaclaw.unit-cell-plan/1"
PLAN_APPROVAL_SCHEMA = "metaclaw.unit-cell-plan-approval/1"
SEAT_LEDGER_SCHEMA = "metaclaw.unit-cell-seat-ledger/1"
RULE_VERDICT_SCHEMA = "metaclaw.unit-cell-rule-verdict/1"
RELEASE_RECORD_SCHEMA = "metaclaw.unit-cell-release-record/1"

# --- Tiers (proposal section 2.6) -----------------------------------------
ACTIVE_TIERS: tuple[str, ...] = (
    "rule_verdict",
    "advisory_interpolation",
    "native_not_admitted",
    "native_admitted_label",
)
RESERVED_TIERS: tuple[str, ...] = (
    "analytic_estimate",
    "fast_periodic_estimate",
    "surrogate_prediction",
    "hfss_screen",
    "derived_by_symmetry",
    "measurement",
)
ALL_TIERS: tuple[str, ...] = ACTIVE_TIERS + RESERVED_TIERS
# Native tiers require solver identity and the canonical route's artifact
# identities; estimate tiers forbid them. ``measurement`` is reserved and is
# neither: it will need instrument identity when a measurement kind exists.
NATIVE_TIERS = frozenset({"native_not_admitted", "native_admitted_label", "hfss_screen"})
ESTIMATE_TIERS = frozenset(
    {"rule_verdict", "advisory_interpolation", "analytic_estimate", "fast_periodic_estimate",
     "surrogate_prediction", "derived_by_symmetry"}
)

# --- Admission ladder (proposal section 2.5) -------------------------------
LADDER_RUNGS: tuple[str, ...] = (
    "native_observed",                 # (a)
    "convergence_verified",            # (b)
    "floquet_interpretation_verified", # (c)
    "solver_self_consistency",         # (d)
    "physics_plausibility",            # (e)
    "mesh_sensitivity",                # (f)
    "admitted",                        # (g)
)
RUNG_LETTERS: dict[str, str] = dict(zip("abcdefg", LADDER_RUNGS))
NATIVE_OBSERVED_VARIANTS = ("touchstone_only", "full_export")

MATERIAL_PROVENANCE_CLASSES = ("declared", "datasheet", "measured")
POLARIZATION_BASES = ("floquet_native", "lattice_xy")
REFERENCE_PLANES = ("port", "scatterer_top", "ground_plane", "slab_top")
SWEEP_TYPES = ("Discrete", "Interpolating", "Fast")
RELEASE_AUTHORITIES = ("human",)

_MAX_FREQUENCY_POINTS = 4096
_MAX_PARAMETERS = 64


class ContractError(ValueError):
    """A request, record, plan or ledger entry violates its contract."""


# --- generic helpers --------------------------------------------------------

def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _number(value: Any, label: str, errors: list[str], *, low: float | None = None,
            high: float | None = None) -> float | None:
    if not _is_number(value):
        errors.append(f"{label} must be a finite number")
        return None
    number = float(value)
    if low is not None and number < low:
        errors.append(f"{label} must be at least {low:g}")
    if high is not None and number > high:
        errors.append(f"{label} must be at most {high:g}")
    return number


def _text(value: Any, label: str, errors: list[str], *, choices: Sequence[str] | None = None,
          max_length: int = 128) -> str | None:
    if not isinstance(value, str) or not value.strip() or len(value) > max_length \
            or any(ord(c) < 32 for c in value):
        errors.append(f"{label} must be 1-{max_length} printable characters")
        return None
    if choices is not None and value not in choices:
        errors.append(f"{label} must be one of {', '.join(choices)}")
        return None
    return value


def _mapping(value: Any, label: str, errors: list[str], *, required: Sequence[str] = (),
             optional: Sequence[str] = ()) -> dict[str, Any] | None:
    if not isinstance(value, Mapping):
        errors.append(f"{label} must be a mapping")
        return None
    allowed = set(required) | set(optional)
    unknown = sorted(set(value) - allowed)
    if unknown:
        errors.append(f"{label} has unknown keys: {', '.join(map(str, unknown))}")
    missing = sorted(set(required) - set(value))
    if missing:
        errors.append(f"{label} is missing: {', '.join(missing)}")
    return dict(value)


def _raise(errors: list[str], label: str) -> None:
    if errors:
        raise ContractError(f"{label}: " + "; ".join(errors))


def _sorted_copy(value: Any) -> Any:
    """Return a plain-data copy with mappings key-sorted (stable serialization)."""
    if isinstance(value, Mapping):
        return {str(key): _sorted_copy(value[key]) for key in sorted(value, key=str)}
    if isinstance(value, (list, tuple)):
        return [_sorted_copy(item) for item in value]
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:
        return value
    return value


# --- frequency grid ---------------------------------------------------------

def normalize_frequency_grid(grid: Any, errors: list[str] | None = None) -> dict[str, Any] | None:
    """Return ``{"unit": "GHz", "values_ghz": [...]}`` from explicit values or start/stop/points."""
    own = errors if errors is not None else []
    spec = _mapping(grid, "frequency_grid", own, optional=("unit", "values_ghz", "start_ghz", "stop_ghz", "points"))
    if spec is None:
        _raise(own, "frequency_grid") if errors is None else None
        return None
    unit = spec.get("unit", "GHz")
    if unit != "GHz":
        own.append("frequency_grid.unit must be GHz")
    values: list[float] = []
    if "values_ghz" in spec:
        raw = spec["values_ghz"]
        if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)) or not raw or len(raw) > _MAX_FREQUENCY_POINTS:
            own.append(f"frequency_grid.values_ghz must list 1-{_MAX_FREQUENCY_POINTS} frequencies")
        else:
            for index, item in enumerate(raw):
                number = _number(item, f"frequency_grid.values_ghz[{index}]", own, low=1e-6)
                if number is not None:
                    values.append(number)
            if values != sorted(values) or len(set(values)) != len(values):
                own.append("frequency_grid.values_ghz must be strictly increasing")
        for key in ("start_ghz", "stop_ghz", "points"):
            if key in spec:
                own.append("frequency_grid mixes explicit values with a start/stop/points range")
    else:
        start = _number(spec.get("start_ghz"), "frequency_grid.start_ghz", own, low=1e-6)
        stop = _number(spec.get("stop_ghz"), "frequency_grid.stop_ghz", own, low=1e-6)
        points = spec.get("points")
        if type(points) is not int or not 1 <= points <= _MAX_FREQUENCY_POINTS:
            own.append(f"frequency_grid.points must be an integer from 1 to {_MAX_FREQUENCY_POINTS}")
        elif start is not None and stop is not None:
            if points == 1:
                if start != stop:
                    own.append("a single-point grid needs start_ghz == stop_ghz")
                values = [start]
            elif stop <= start:
                own.append("frequency_grid.stop_ghz must exceed start_ghz")
            else:
                values = [start + (stop - start) * i / (points - 1) for i in range(points)]
    if errors is None:
        _raise(own, "frequency_grid")
    if own:
        return None
    return {"unit": "GHz", "values_ghz": values}


# --- request ----------------------------------------------------------------

_REQUEST_REQUIRED = ("schema", "geometry", "lattice", "material_stack", "frequency_grid", "incidence",
                     "polarization_basis", "reference_planes", "normalization", "sweep")
_REQUEST_OPTIONAL = ("seat_budget_seconds", "fabrication", "phase_targets", "notes", "port_policy", "adapt_policy",
                     "modes_calculator")


def validate_request(request: Any) -> dict[str, Any]:
    """Validate a typed unit-cell request; return a normalized, key-sorted copy.

    Unknown keys, non-finite or out-of-range numbers and missing fields are
    all reported together. No default family, band, laminate or tolerance is
    inserted: absent optional sections stay absent.
    """
    errors: list[str] = []
    spec = _mapping(request, "request", errors, required=_REQUEST_REQUIRED, optional=_REQUEST_OPTIONAL)
    if spec is None:
        _raise(errors, "request")
    assert spec is not None
    if spec.get("schema") != REQUEST_SCHEMA:
        errors.append(f"schema must be {REQUEST_SCHEMA}")
    out: dict[str, Any] = {"schema": REQUEST_SCHEMA}

    geometry = _mapping(spec.get("geometry"), "geometry", errors, required=("kind", "kind_version", "parameters"))
    if geometry is not None:
        _text(geometry.get("kind"), "geometry.kind", errors, max_length=64)
        version = geometry.get("kind_version")
        if type(version) is not int or version < 1:
            errors.append("geometry.kind_version must be a positive integer")
        parameters = geometry.get("parameters")
        if not isinstance(parameters, Mapping) or len(parameters) > _MAX_PARAMETERS:
            errors.append(f"geometry.parameters must be a mapping of at most {_MAX_PARAMETERS} numbers")
        else:
            for name, value in parameters.items():
                if not isinstance(name, str) or not name:
                    errors.append("geometry.parameters keys must be names")
                elif isinstance(value, str):
                    _text(value, f"geometry.parameters.{name}", errors, max_length=64)
                else:
                    _number(value, f"geometry.parameters.{name}", errors)
        out["geometry"] = geometry

    lattice = _mapping(spec.get("lattice"), "lattice", errors, required=("pitch_x_mm", "pitch_y_mm"), optional=("angle_deg",))
    if lattice is not None:
        _number(lattice.get("pitch_x_mm"), "lattice.pitch_x_mm", errors, low=1e-6, high=1e4)
        _number(lattice.get("pitch_y_mm"), "lattice.pitch_y_mm", errors, low=1e-6, high=1e4)
        angle = _number(lattice.get("angle_deg", 90.0), "lattice.angle_deg", errors, low=1.0, high=179.0)
        lattice["angle_deg"] = angle if angle is not None else lattice.get("angle_deg")
        out["lattice"] = lattice

    stack = spec.get("material_stack")
    if not isinstance(stack, Sequence) or isinstance(stack, (str, bytes)) or len(stack) > 32:
        errors.append("material_stack must be a list of at most 32 layers")
    else:
        layers = []
        for index, layer in enumerate(stack):
            item = _mapping(layer, f"material_stack[{index}]", errors,
                            required=("name", "eps_r", "loss_tangent", "thickness_mm", "provenance_class"),
                            optional=("role", "conductivity_s_per_m"))
            if item is None:
                continue
            _text(item.get("name"), f"material_stack[{index}].name", errors, max_length=64)
            _number(item.get("eps_r"), f"material_stack[{index}].eps_r", errors, low=1.0, high=1000.0)
            _number(item.get("loss_tangent"), f"material_stack[{index}].loss_tangent", errors, low=0.0, high=1.0)
            _number(item.get("thickness_mm"), f"material_stack[{index}].thickness_mm", errors, low=0.0, high=1e4)
            _text(item.get("provenance_class"), f"material_stack[{index}].provenance_class", errors,
                  choices=MATERIAL_PROVENANCE_CLASSES)
            layers.append(item)
        out["material_stack"] = layers

    grid = normalize_frequency_grid(spec.get("frequency_grid"), errors)
    if grid is not None:
        out["frequency_grid"] = grid

    incidence = spec.get("incidence")
    if not isinstance(incidence, Sequence) or isinstance(incidence, (str, bytes)) or not incidence or len(incidence) > 64:
        errors.append("incidence must list 1-64 (theta_deg, phi_deg) roster entries")
    else:
        roster = []
        for index, entry in enumerate(incidence):
            item = _mapping(entry, f"incidence[{index}]", errors, required=("theta_deg", "phi_deg"))
            if item is None:
                continue
            _number(item.get("theta_deg"), f"incidence[{index}].theta_deg", errors, low=0.0, high=89.0)
            _number(item.get("phi_deg"), f"incidence[{index}].phi_deg", errors, low=-180.0, high=360.0)
            roster.append(item)
        out["incidence"] = roster

    basis = _mapping(spec.get("polarization_basis"), "polarization_basis", errors,
                     required=("mode_order", "basis"), optional=("mode_to_axis_map",))
    if basis is not None:
        order = basis.get("mode_order")
        if not isinstance(order, Sequence) or isinstance(order, (str, bytes)) or not order \
                or any(mode not in ("TE", "TM") for mode in order) or len(set(order)) != len(order):
            errors.append("polarization_basis.mode_order must be a distinct ordering of TE and TM")
        _text(basis.get("basis"), "polarization_basis.basis", errors, choices=POLARIZATION_BASES)
        axis_map = basis.get("mode_to_axis_map")
        if axis_map is not None:
            if not isinstance(axis_map, Mapping) or set(axis_map) - {"TE", "TM"} \
                    or any(value not in ("x", "y") for value in axis_map.values()):
                errors.append("polarization_basis.mode_to_axis_map must map TE/TM to x/y")
        out["polarization_basis"] = basis

    planes = _mapping(spec.get("reference_planes"), "reference_planes", errors,
                      required=("port_offset_mm", "deembed_mm", "reference"))
    if planes is not None:
        _number(planes.get("port_offset_mm"), "reference_planes.port_offset_mm", errors, low=0.0, high=1e4)
        _number(planes.get("deembed_mm"), "reference_planes.deembed_mm", errors, low=0.0, high=1e4)
        _text(planes.get("reference"), "reference_planes.reference", errors, choices=REFERENCE_PLANES)
        out["reference_planes"] = planes

    normalization = _mapping(spec.get("normalization"), "normalization", errors,
                             required=("renormalize",), optional=("reference_impedance_ohm",))
    if normalization is not None:
        renormalize = normalization.get("renormalize")
        if not isinstance(renormalize, bool):
            errors.append("normalization.renormalize must be a boolean")
        elif renormalize:
            _number(normalization.get("reference_impedance_ohm"), "normalization.reference_impedance_ohm", errors, low=1e-3)
        elif "reference_impedance_ohm" in normalization:
            errors.append("normalization.reference_impedance_ohm requires renormalize: true")
        out["normalization"] = normalization

    sweep = _mapping(spec.get("sweep"), "sweep", errors, required=("sweep_type",), optional=("save_fields",))
    if sweep is not None:
        _text(sweep.get("sweep_type"), "sweep.sweep_type", errors, choices=SWEEP_TYPES)
        out["sweep"] = sweep

    if "seat_budget_seconds" in spec:
        _number(spec["seat_budget_seconds"], "seat_budget_seconds", errors, low=0.0)
        out["seat_budget_seconds"] = spec["seat_budget_seconds"]
    if "fabrication" in spec:
        fabrication = _mapping(spec["fabrication"], "fabrication", errors,
                               optional=("grid_mm", "min_trace_mm", "min_gap_mm", "etch_tolerance_mm", "eps_r_tolerance"))
        if fabrication is not None:
            for key, value in fabrication.items():
                _number(value, f"fabrication.{key}", errors, low=0.0)
            out["fabrication"] = fabrication
    if "phase_targets" in spec:
        targets = _mapping(spec["phase_targets"], "phase_targets", errors,
                           required=("bits", "phase_tolerance_deg", "amplitude_floor_db"),
                           optional=("te_tm_spread_deg", "reference_frequency_ghz"))
        if targets is not None:
            bits = targets.get("bits")
            if type(bits) is not int or not 1 <= bits <= 6:
                errors.append("phase_targets.bits must be an integer from 1 to 6")
            _number(targets.get("phase_tolerance_deg"), "phase_targets.phase_tolerance_deg", errors, low=0.0, high=180.0)
            _number(targets.get("amplitude_floor_db"), "phase_targets.amplitude_floor_db", errors, high=0.0)
            if "te_tm_spread_deg" in targets:
                _number(targets["te_tm_spread_deg"], "phase_targets.te_tm_spread_deg", errors, low=0.0, high=360.0)
            out["phase_targets"] = targets
    for key in ("port_policy", "adapt_policy", "modes_calculator", "notes"):
        if key in spec:
            out[key] = spec[key]
    _raise(errors, "request")
    return _sorted_copy(out)


# --- label records ----------------------------------------------------------

_RECORD_REQUIRED = ("schema", "tier", "geometry", "lattice", "material_stack", "frequency_grid", "incidence",
                    "polarization_basis", "reference_planes", "normalization", "coefficients", "support_domain",
                    "qualification")
_RECORD_OPTIONAL = ("solver", "convergence", "diagnosis", "notes", "record_id", "source_files")
_SOLVER_REQUIRED = ("engine", "version", "run_id")
_SOLVER_OPTIONAL = ("route", "source_identities", "export_variant", "host")


def _validate_coefficients(coefficients: Any, grid: Mapping[str, Any] | None, errors: list[str]) -> None:
    if not isinstance(coefficients, Sequence) or isinstance(coefficients, (str, bytes)):
        errors.append("coefficients must be a list of per-frequency term mappings")
        return
    if grid is not None and len(coefficients) != len(grid["values_ghz"]):
        errors.append("coefficients must cover exactly the declared frequency grid")
    for index, row in enumerate(coefficients):
        item = _mapping(row, f"coefficients[{index}]", errors, required=("frequency_ghz", "terms"),
                        optional=("row_tags",))
        if item is None:
            continue
        frequency = _number(item.get("frequency_ghz"), f"coefficients[{index}].frequency_ghz", errors, low=1e-6)
        if grid is not None and frequency is not None and index < len(grid["values_ghz"]) \
                and not math.isclose(frequency, grid["values_ghz"][index], rel_tol=1e-12, abs_tol=1e-12):
            errors.append(f"coefficients[{index}].frequency_ghz differs from the declared grid")
        terms = item.get("terms")
        if not isinstance(terms, Mapping) or not terms:
            errors.append(f"coefficients[{index}].terms must be a non-empty mapping of complex pairs")
            continue
        for name, pair in terms.items():
            if not (isinstance(pair, Sequence) and not isinstance(pair, (str, bytes)) and len(pair) == 2
                    and all(_is_number(part) for part in pair)):
                errors.append(f"coefficients[{index}].terms.{name} must be a [re, im] pair of finite numbers")


def validate_label_record(record: Any) -> dict[str, Any]:
    """Validate one label record and enforce tier-specific identity rules.

    Native tiers require a solver identity block (the canonical route's run
    id and the identities it already computed) and a convergence record;
    estimate tiers must not carry either. This is what makes it impossible
    for one tier to serialize as another.
    """
    errors: list[str] = []
    spec = _mapping(record, "label_record", errors, required=_RECORD_REQUIRED, optional=_RECORD_OPTIONAL)
    if spec is None:
        _raise(errors, "label_record")
    assert spec is not None
    if spec.get("schema") != LABEL_RECORD_SCHEMA:
        errors.append(f"schema must be {LABEL_RECORD_SCHEMA}")
    tier = spec.get("tier")
    if tier not in ALL_TIERS:
        errors.append(f"tier must be one of {', '.join(ALL_TIERS)}")
    elif tier in RESERVED_TIERS:
        errors.append(f"tier {tier} is reserved for a later milestone and cannot be recorded in v1")
    # Reuse the request validator for the shared descriptive fields.
    request_view = {key: spec[key] for key in ("geometry", "lattice", "material_stack", "frequency_grid", "incidence",
                                               "polarization_basis", "reference_planes", "normalization") if key in spec}
    request_view["schema"] = REQUEST_SCHEMA
    request_view["sweep"] = {"sweep_type": "Discrete"}
    grid: dict[str, Any] | None = None
    try:
        normalized = validate_request(request_view)
        grid = normalized["frequency_grid"]
    except ContractError as exc:
        errors.append(str(exc))
    _validate_coefficients(spec.get("coefficients"), grid, errors)

    domain = _mapping(spec.get("support_domain"), "support_domain", errors,
                      required=("frequency_ghz", "incidence"), optional=("parameters", "approximation"))
    if domain is not None:
        bounds = domain.get("frequency_ghz")
        if not (isinstance(bounds, Sequence) and not isinstance(bounds, (str, bytes)) and len(bounds) == 2
                and all(_is_number(b) for b in bounds) and bounds[0] <= bounds[1]):
            errors.append("support_domain.frequency_ghz must be [min, max]")

    qualification = _mapping(spec.get("qualification"), "qualification", errors, required=("rungs",),
                             optional=("display_tier", "kind_version_qualification"))
    rungs = None
    if qualification is not None:
        rungs = qualification.get("rungs")
        if not isinstance(rungs, Mapping) or set(rungs) != set(LADDER_RUNGS):
            errors.append("qualification.rungs must record every ladder rung (a) to (g)")
            rungs = None
        else:
            for name, entry in rungs.items():
                item = _mapping(entry, f"qualification.rungs.{name}", errors, required=("established", "basis"),
                                optional=("variant", "scope", "values", "threshold", "threshold_status"))
                if item is None:
                    continue
                if not isinstance(item.get("established"), bool):
                    errors.append(f"qualification.rungs.{name}.established must be a boolean")
                _text(item.get("basis"), f"qualification.rungs.{name}.basis", errors, max_length=2000)
                if name == "native_observed" and item.get("established") and item.get("variant") not in NATIVE_OBSERVED_VARIANTS:
                    errors.append("an established native_observed rung must name its variant")

    solver = spec.get("solver")
    convergence = spec.get("convergence")
    if tier in NATIVE_TIERS:
        block = _mapping(solver, "solver", errors, required=_SOLVER_REQUIRED, optional=_SOLVER_OPTIONAL)
        if block is not None:
            for key in _SOLVER_REQUIRED:
                _text(block.get(key), f"solver.{key}", errors, max_length=256)
        conv = _mapping(convergence, "convergence", errors,
                        required=("adaptive_frequencies_ghz", "passes", "criterion", "final_delta_s", "scope"),
                        optional=("delta_s_values", "status"))
        if conv is not None:
            frequencies = conv.get("adaptive_frequencies_ghz")
            if not isinstance(frequencies, Sequence) or isinstance(frequencies, (str, bytes)) or not frequencies:
                errors.append("convergence.adaptive_frequencies_ghz must list the adaptive frequencies")
            if type(conv.get("passes")) is not int or conv.get("passes") < 1:
                errors.append("convergence.passes must be a positive integer")
            _number(conv.get("criterion"), "convergence.criterion", errors, low=0.0)
            _number(conv.get("final_delta_s"), "convergence.final_delta_s", errors, low=0.0)
            _text(conv.get("scope"), "convergence.scope", errors, max_length=256)
    elif tier in ESTIMATE_TIERS:
        if solver is not None:
            errors.append(f"tier {tier} must not carry a solver identity")
        if convergence is not None:
            errors.append(f"tier {tier} must not carry a convergence record")
    if rungs is not None and tier in NATIVE_TIERS:
        try:
            derived = display_tier(rungs)
        except ContractError as exc:
            errors.append(str(exc))
        else:
            if derived != tier:
                errors.append(f"tier {tier} disagrees with the ladder-derived tier {derived}")
    if rungs is not None and tier in ESTIMATE_TIERS and rungs["native_observed"].get("established"):
        errors.append(f"tier {tier} cannot claim an established native_observed rung")
    _raise(errors, "label_record")
    return _sorted_copy(spec)


def display_tier(rungs: Mapping[str, Mapping[str, Any]]) -> str:
    """Derive the displayed native tier from the recorded rungs; never set directly."""
    if set(rungs) != set(LADDER_RUNGS):
        raise ContractError("display_tier requires every ladder rung")
    if not rungs["native_observed"].get("established"):
        raise ContractError("a record without an established native_observed rung has no native tier")
    if all(rungs[name].get("established") for name in LADDER_RUNGS):
        return "native_admitted_label"
    return "native_not_admitted"


def rung_summary(rungs: Mapping[str, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Ordered (letter, rung, established, variant) chips for reports and panels."""
    chips = []
    for letter, name in RUNG_LETTERS.items():
        entry = rungs.get(name, {})
        chips.append({"letter": letter, "rung": name, "established": bool(entry.get("established")),
                      "variant": entry.get("variant"), "basis": entry.get("basis", "")})
    return chips


# --- plans and approval (no digest) -----------------------------------------

def build_plan(entries: Sequence[Mapping[str, Any]], *, seat_budget_seconds: float | None,
               critic_policy_version: str) -> dict[str, Any]:
    """Ordered request list plus budget and critic policy version.

    Each entry carries the identities the builders already compute
    (``request_sha256`` and ``simir_sha256``) as opaque strings. They are stored,
    never recomputed and never displayed by report code.
    """
    errors: list[str] = []
    if seat_budget_seconds is not None:
        _number(seat_budget_seconds, "seat_budget_seconds", errors, low=0.0)
    _text(critic_policy_version, "critic_policy_version", errors, max_length=64)
    rows = []
    for ordinal, entry in enumerate(entries):
        item = _mapping(entry, f"entries[{ordinal}]", errors,
                        required=("kind", "kind_version", "request_sha256", "simir_sha256"),
                        optional=("label", "parameters"))
        if item is None:
            continue
        _text(item.get("kind"), f"entries[{ordinal}].kind", errors, max_length=64)
        if type(item.get("kind_version")) is not int or item["kind_version"] < 1:
            errors.append(f"entries[{ordinal}].kind_version must be a positive integer")
        for key in ("request_sha256", "simir_sha256"):
            _text(item.get(key), f"entries[{ordinal}].{key}", errors, max_length=128)
        rows.append({"ordinal": ordinal, **_sorted_copy(item)})
    _raise(errors, "plan")
    return {"schema": PLAN_SCHEMA, "entries": rows,
            "seat_budget_seconds": seat_budget_seconds,
            "seat_budget_status": "unspecified" if seat_budget_seconds is None else "declared_by_caller",
            "critic_policy_version": critic_policy_version}


def plan_differences(stored: Any, current: Any, path: str = "plan") -> list[str]:
    """Dotted paths at which two plans differ (field-by-field, no digest)."""
    if isinstance(stored, Mapping) and isinstance(current, Mapping):
        differences: list[str] = []
        for key in sorted(set(stored) | set(current), key=str):
            if key not in stored or key not in current:
                differences.append(f"{path}.{key}")
            else:
                differences.extend(plan_differences(stored[key], current[key], f"{path}.{key}"))
        return differences
    if isinstance(stored, Sequence) and isinstance(current, Sequence) and not isinstance(stored, (str, bytes)) \
            and not isinstance(current, (str, bytes)):
        if len(stored) != len(current):
            return [f"{path}.length"]
        differences = []
        for index, (left, right) in enumerate(zip(stored, current)):
            differences.extend(plan_differences(left, right, f"{path}[{index}]"))
        return differences
    if type(stored) is not type(current) or stored != current:
        return [path]
    return []


def approve_plan(plan: Mapping[str, Any], *, approver: str, approved_at: str) -> dict[str, Any]:
    """Store the approved plan verbatim beside the approver record."""
    errors: list[str] = []
    if plan.get("schema") != PLAN_SCHEMA:
        errors.append("only a plan built by build_plan can be approved")
    if plan.get("seat_budget_seconds") is None:
        errors.append("a plan without a declared seat budget cannot be approved (owner decision 5 unresolved)")
    _text(approver, "approver", errors)
    _text(approved_at, "approved_at", errors)
    _raise(errors, "plan_approval")
    return {"schema": PLAN_APPROVAL_SCHEMA, "approver": approver, "approved_at": approved_at,
            "approved_plan": _sorted_copy(plan), "authority": "human"}


def approval_status(approval: Mapping[str, Any], current_plan: Mapping[str, Any]) -> dict[str, Any]:
    """Approval is valid only while the current plan equals the stored plan field by field."""
    if approval.get("schema") != PLAN_APPROVAL_SCHEMA or approval.get("authority") != "human":
        return {"valid": False, "differences": ["approval.schema"], "reason": "not a human plan approval"}
    differences = plan_differences(_sorted_copy(approval.get("approved_plan")), _sorted_copy(current_plan))
    if differences:
        return {"valid": False, "differences": differences,
                "reason": "the plan changed after approval; approval and queued work are void"}
    return {"valid": True, "differences": [], "reason": "current plan equals the approved plan"}


# --- fabrication release rule (ported from the deleted TS evaluation agent) --

def recommendation_from_source(recommendation: Any, *, source: str) -> dict[str, Any]:
    """Only a human record may grant fabrication; any other source is demoted.

    Ported rule (fixtures/): the TypeScript evaluation agent logged "model
    output cannot authorize manufacturing" and continued instead of accepting
    an LLM ``fabricate`` recommendation. Sources other than ``human`` (llm,
    heuristic, script) receive the same treatment.
    """
    if recommendation not in ("continue", "fabricate", "abandon"):
        return {"recommendation": "continue", "source": source,
                "note": "unrecognized recommendation; continuing for explicit human review"}
    if recommendation == "fabricate" and source not in RELEASE_AUTHORITIES:
        return {"recommendation": "continue", "source": source,
                "note": f"{source} output cannot authorize fabrication; continuing for explicit human acceptance review"}
    return {"recommendation": recommendation, "source": source, "note": None}


# --- seat ledger entries (schema metaclaw.unit-cell-seat-ledger/1) ----------

_LEDGER_REQUIRED = ("schema", "run_id", "host_wall_seconds", "campaign_seconds", "managed_child_seconds",
                    "native_seconds", "native_phases", "host_phases", "license_feature_hold_seconds",
                    "unattributed_from_retained_files", "basis")
_LEDGER_OPTIONAL = ("independent_complex_terms", "admitted", "kind", "kind_version", "notes")
_NATIVE_PHASE_KEYS = ("design_validation", "initial_meshing", "adaptive_meshing", "frequency_sweep",
                      "solution_process", "construction", "other_native")


def validate_seat_ledger_entry(entry: Any) -> dict[str, Any]:
    """Validate one seat-ledger entry; seconds are separate baselines, never summed into one."""
    errors: list[str] = []
    spec = _mapping(entry, "seat_ledger_entry", errors, required=_LEDGER_REQUIRED, optional=_LEDGER_OPTIONAL)
    if spec is None:
        _raise(errors, "seat_ledger_entry")
    assert spec is not None
    if spec.get("schema") != SEAT_LEDGER_SCHEMA:
        errors.append(f"schema must be {SEAT_LEDGER_SCHEMA}")
    _text(spec.get("run_id"), "run_id", errors, max_length=256)
    for key in ("host_wall_seconds", "campaign_seconds", "managed_child_seconds", "native_seconds"):
        _number(spec.get(key), key, errors, low=0.0)
    phases = _mapping(spec.get("native_phases"), "native_phases", errors, required=_NATIVE_PHASE_KEYS,
                      optional=("adaptive_passes", "sweep_frequencies"))
    if phases is not None:
        for key in _NATIVE_PHASE_KEYS:
            _number(phases.get(key), f"native_phases.{key}", errors, low=0.0)
    host = spec.get("host_phases")
    if not isinstance(host, Mapping):
        errors.append("host_phases must be a mapping of named seconds")
    else:
        for key, value in host.items():
            _number(value, f"host_phases.{key}", errors, low=0.0)
    hold = spec.get("license_feature_hold_seconds")
    if hold != "not_retained" and not _is_number(hold):
        errors.append("license_feature_hold_seconds must be a number or the literal not_retained")
    unattributed = spec.get("unattributed_from_retained_files")
    if not isinstance(unattributed, Mapping) or not unattributed:
        errors.append("unattributed_from_retained_files must name every unattributed bucket explicitly")
    else:
        for key, value in unattributed.items():
            _number(value, f"unattributed_from_retained_files.{key}", errors)
    basis = spec.get("basis")
    if not isinstance(basis, Sequence) or isinstance(basis, (str, bytes)) or not basis:
        errors.append("basis must list the retained files each number was read from")
    _raise(errors, "seat_ledger_entry")
    return _sorted_copy(spec)


__all__ = [
    "ACTIVE_TIERS", "ALL_TIERS", "ContractError", "ESTIMATE_TIERS", "LABEL_RECORD_SCHEMA", "LADDER_RUNGS",
    "NATIVE_OBSERVED_VARIANTS", "NATIVE_TIERS", "PLAN_APPROVAL_SCHEMA", "PLAN_SCHEMA", "RELEASE_AUTHORITIES",
    "RELEASE_RECORD_SCHEMA", "REQUEST_SCHEMA", "RESERVED_TIERS", "RULE_VERDICT_SCHEMA", "RUNG_LETTERS",
    "SEAT_LEDGER_SCHEMA", "approval_status", "approve_plan", "build_plan", "display_tier",
    "normalize_frequency_grid", "plan_differences", "recommendation_from_source", "rung_summary",
    "validate_label_record", "validate_request", "validate_seat_ledger_entry",
]
