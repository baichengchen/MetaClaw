"""Designated production-export selection and execution classification.

A native run may retain auxiliary or historical copies of a production file
type. Only an explicit production role selects a terminal output: never a
basename, directory order or latest entry. Roles belong to design families, so
an antenna RF requirement cannot spread to filter, unit-cell or RFIC routes.
Every exported file still passes the caller's integrity verification; this
module decides only which verified bytes are the production result.

Nonantenna families use a closed versioned expected-output contract
(:func:`expected_output_contract`). Its family/variant, relative path,
payload kind and source binding are resolved from the frozen canonical SimIR
only, and the one contract is shared by the native designation and result
admission. Diagnostic variants have no production role. Callers without the
frozen source never designate a contract output, so historical reports stay
undesignated. Designation is identity and source binding, never physical or
scientific qualification.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
import hashlib
import math
import os
from pathlib import Path
import re

from .errors import ErrorCode, HfssApiError
from .protocol import ExecutionKind

MANIFEST_KEY = "production_exports"
DECLARATION_SCHEMA = "metaclaw.hfss.production-export/1"
SELECTION_SCHEMA = "metaclaw.hfss.production-selection/1"
CLASSIFICATION_SCHEMA = "metaclaw.hfss.execution-classification/1"
OWNERSHIP_SCHEMA = "metaclaw.hfss.execution-ownership/1"
FAMILIES = frozenset({"planar_filter", "hollow_cube_unit_cell", "antenna_scene", "rfic60", "rfic_array"})
OUTPUT_SCOPE = "run_exports_root"
_FILE_KEYS = frozenset({"path", "sha256", "size"})
_DECLARATION_KEYS = frozenset({"schema", "role", "type", "file", "binding"})
# Diagnostics that run in a retained-export copy after its Analyze-free primary
# extraction: (request key, native report record, native Analyze count field,
# declared work). Counts are read from the native record, never inferred.
AUXILIARY_DIAGNOSTICS = (
    ("trace_rank_diagnostic", "auxiliary_trace_rank", "auxiliary_analyze_calls", "fresh_auxiliary_solve"),
    ("mesh_only_diagnostic", "mesh_only_diagnostic", "analyze_calls", "native_mesh_generation"),
    ("algebraic_diagnostic", "algebraic_diagnostic", "auxiliary_analyze_calls", "fresh_auxiliary_solve"),
    # Retained-mesh adaptive continuation: one contained batch Analyze in the
    # owned copy, recorded beside the Analyze-free primary extraction.
    ("adaptive_continuation", "adaptive_continuation", "auxiliary_analyze_calls", "fresh_auxiliary_solve"),
)
# Typed diagnostic extractions publish a diagnostic record, never production output.
DIAGNOSTIC_REPORT_KEY = "diagnostic_extraction"
DIAGNOSTIC_SUBTYPES = frozenset({"retained_auxiliary_terminals", "retained_adaptive_pass_snapshot"})


@dataclass(frozen=True)
class ProductionRole:
    role: str
    export_type: str
    label: str
    payload_label: str
    families: frozenset
    basename: str
    payload_schema: str
    legacy_report_key: str | None = None


ROLES = {
    "production_complex_rf": ProductionRole(
        role="production_complex_rf", export_type="antenna_complex_rf", label="antenna RF",
        payload_label="native antenna complex RF", families=frozenset({"antenna_scene"}),
        basename="antenna-complex-rf.yaml", payload_schema="metaclaw.hfss-antenna-complex-rf/1",
        legacy_report_key="antenna_complex_rf"),
}

OUTPUT_CONTRACT_SCHEMA = "metaclaw.hfss.output-contract/1"
DESIGNATION_SCHEMA = "metaclaw.hfss.designated-output/1"
# The reused strict Touchstone reader's own file bound.
TOUCHSTONE_MAX_BYTES = 8 * 1024 * 1024
# Frozen-source variant markers, pinned by tests to their owning RFIC modules.
RFIC_MODAL_PROFILE = "analytic_modal_sheet_discrimination_v1"
RFIC_MODAL_COHERENT_PROTOCOL = "network_then_basis_and_fixed_coherent_v1"
RFIC_CURRENT_PROFILE = "floating_contact_current_v1"
RFIC_CURRENT_COMPOSITE = "composite_original_coherent_v1"
RFIC_CURRENT_RETAINED_DIAGNOSTIC = "h_curl_linearity_v1"
_FREQUENCY_UNITS = {"Hz": 1.0, "kHz": 1e3, "MHz": 1e6, "GHz": 1e9, "THz": 1e12}
# The exporter's safe_name is the identity on these canonical study/target names.
_SAFE_NAME = re.compile(r"[A-Za-z0-9](?:[A-Za-z0-9_]*[A-Za-z0-9])?\Z")
_NETWORK_ROSTERS = {"planar_filter": (["P1", "P2"], ["P1:1", "P2:1"]), "hollow_cube_unit_cell": (["P1:1", "P1:2"],)}
_NETWORK_SOURCE_KIND = {"planar_filter": "two_lumped_ports", "hollow_cube_unit_cell": "two_modes_of_one_floquet_port"}
_ARRAY_NETWORK_KEYS = ("design_binding", "port_ids", "frequency_hz", "reference_plane_ids")
_ARRAY_CONTEXT_KEYS = ("design_binding", "simir_id", "port_ids", "frequency_hz", "setup_sweep", "phase_origin_m")


@dataclass(frozen=True)
class ContractRole:
    role: str
    export_type: str
    label: str
    families: frozenset


# Source-selected roles. Never required family-wide: only the frozen source's
# own variant contract can require one of them.
CONTRACT_ROLES = {
    "production_full_network": ContractRole("production_full_network", "full_complex_network",
                                            "full complex network", frozenset({"planar_filter", "hollow_cube_unit_cell"})),
    "production_array_basis": ContractRole("production_array_basis", "array_vector_basis", "array vector basis",
                                           frozenset({"rfic_array"})),
    "production_rfic_basis": ContractRole("production_rfic_basis", "rfic_basis_record", "RFIC basis record",
                                          frozenset({"rfic60"})),
    "production_rfic_response": ContractRole("production_rfic_response", "rfic_response_record",
                                             "RFIC response record", frozenset({"rfic60"})),
}


@dataclass(frozen=True)
class OutputContract:
    """The one expected primary output of a frozen canonical source variant.

    ``role`` is None for a diagnostic variant, which can never fulfill a
    production role. ``references`` is the exports-relative directory every
    file referenced by the primary record must stay in.
    """
    family: str
    variant: str
    role: str | None
    relative_path: str | None = None
    payload_kind: str | None = None
    payload_schemas: tuple = ()
    binding: dict = field(default_factory=dict)
    references: str | None = None
    schema: str = OUTPUT_CONTRACT_SCHEMA

    def to_mapping(self):
        return {"schema": self.schema, "family": self.family, "variant": self.variant, "role": self.role,
                "relative_path": self.relative_path, "payload_kind": self.payload_kind,
                "payload_schemas": list(self.payload_schemas), "references": self.references}


def _require(ok, code, message):
    if not ok:
        raise HfssApiError(code, message)


def required_roles(family):
    return tuple(role.role for role in ROLES.values() if family in role.families)


def _role_spec(role):
    if not isinstance(role, str):
        return None
    return ROLES.get(role) or CONTRACT_ROLES.get(role)


def _plain(value):
    """The data form an emitted YAML record round-trips to (tuples become lists)."""
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _quantity_hz(value, label):
    _require(isinstance(value, dict) and set(value) == {"value", "unit"} and value["unit"] in _FREQUENCY_UNITS
             and type(value["value"]) in (int, float) and math.isfinite(value["value"]) and value["value"] > 0,
             ErrorCode.UNSUPPORTED, label + " frequency must be a finite positive explicit quantity")
    return float(value["value"]) * _FREQUENCY_UNITS[value["unit"]]


def _sweep_frequencies_hz(sweep, label):
    """The exact discrete frequency roster a frozen sweep declares."""
    _require(isinstance(sweep, dict) and sweep.get("sweep_type") == "Discrete", ErrorCode.UNSUPPORTED,
             label + " output contract requires one discrete sweep")
    if "frequencies" in sweep:
        listed = sweep["frequencies"]
        _require(isinstance(listed, list) and listed, ErrorCode.UNSUPPORTED, label + " sweep frequencies must be listed")
        values = [_quantity_hz(item, label) for item in listed]
    else:
        start, stop, points = (_quantity_hz(sweep.get("start"), label), _quantity_hz(sweep.get("stop"), label),
                               sweep.get("points"))
        _require(type(points) is int and points >= 2 and stop > start, ErrorCode.UNSUPPORTED,
                 label + " linear sweep needs at least two points over an increasing band")
        values = [start + (stop - start) * index / (points - 1) for index in range(points)]
    _require(all(a < b for a, b in zip(values, values[1:])), ErrorCode.UNSUPPORTED,
             label + " sweep frequencies must strictly increase")
    return values


def _single_study(simir, label):
    studies = simir.get("studies")
    _require(isinstance(studies, list) and len(studies) == 1 and isinstance(studies[0], dict)
             and isinstance(studies[0].get("sweeps"), list), ErrorCode.UNSUPPORTED,
             label + " output contract requires exactly one canonical study")
    return studies[0]


def _network_contract(simir, kind):
    study = _single_study(simir, kind)
    outputs = study.get("outputs") if isinstance(study.get("outputs"), list) else []
    rows = [(index, output) for index, output in enumerate(outputs)
            if isinstance(output, dict) and str(output.get("format", "")).casefold() == "touchstone"]
    _require(len(rows) == 1, ErrorCode.UNSUPPORTED, "Canonical network source must declare exactly one Touchstone output")
    index, output = rows[0]
    properties = output.get("properties") if isinstance(output.get("properties"), dict) else {}
    study_id, target, sweep_name = study.get("id"), output.get("target"), properties.get("sweep")
    _require(isinstance(study_id, str) and _SAFE_NAME.match(study_id) is not None
             and isinstance(target, str) and _SAFE_NAME.match(target) is not None and isinstance(sweep_name, str),
             ErrorCode.UNSUPPORTED, "Canonical network output names are outside the closed exporter grammar")
    sweeps = [sweep for sweep in study["sweeps"] if isinstance(sweep, dict) and sweep.get("name") == sweep_name]
    _require(len(sweeps) == 1, ErrorCode.UNSUPPORTED, "Canonical network output must name exactly one declared sweep")
    ports = 2
    # The exporter writes the unrenormalized native network with per-frequency
    # Gamma and port-impedance rows, so the reference is each native port plane.
    return OutputContract(
        family=kind, variant=kind + "_full_network", role="production_full_network",
        relative_path=f"{study_id}_{target}_{index}.s{ports}p", payload_kind="touchstone",
        binding={"port_count": ports, "port_rosters": [list(roster) for roster in _NETWORK_ROSTERS[kind]],
                 "source_kind": _NETWORK_SOURCE_KIND[kind], "reference_plane": "native_port_unrenormalized",
                 "sweep": sweep_name, "frequencies_hz": _sweep_frequencies_hz(sweeps[0], kind)})


def _array_contract(metadata):
    array = metadata.get("rfic_array")
    plan = array.get("export_plan") if isinstance(array, dict) else None
    _require(isinstance(plan, dict) and all(key in plan for key in _ARRAY_NETWORK_KEYS + _ARRAY_CONTEXT_KEYS),
             ErrorCode.UNSUPPORTED, "Array output contract requires the frozen export plan")
    return OutputContract(
        family="rfic_array", variant="rfic_array_vector_basis", role="production_array_basis",
        relative_path="array-vector-basis.yaml", payload_kind="mapping",
        payload_schemas=("metahz.rfdesign-native-array-fields/v1",),
        binding={"network": {key: _plain(plan[key]) for key in _ARRAY_NETWORK_KEYS},
                 "context": {key: _plain(plan[key]) for key in _ARRAY_CONTEXT_KEYS}})


def _rfic60_frequencies(simir):
    sweeps = _single_study(simir, "RFIC")["sweeps"]
    _require(len(sweeps) == 1 and isinstance(sweeps[0], dict) and isinstance(sweeps[0].get("frequencies"), list)
             and sweeps[0]["frequencies"]
             and all(isinstance(item, dict) and item.get("unit") == "Hz" for item in sweeps[0]["frequencies"]),
             ErrorCode.UNSUPPORTED, "RFIC output contract requires one explicit Hz frequency sweep")
    return [item["value"] for item in sweeps[0]["frequencies"]]


def _rfic60_contract(simir, metadata, request):
    # Predicates mirror hfss60_native.export_results dispatch order exactly.
    execution = request.get("execution") if isinstance(request.get("execution"), dict) else {}
    if "rfic60_conditional" in metadata:
        # The conditional pilot is outside this contract version: never designated.
        return OutputContract(family="rfic60", variant="rfic60_conditional_undesignated", role=None)
    rfic60 = metadata.get("rfic60")
    _require(isinstance(rfic60, dict), ErrorCode.UNSUPPORTED, "RFIC output contract requires frozen rfic60 metadata")
    profile = rfic60.get("physics_profile")
    if profile == RFIC_MODAL_PROFILE:
        if "retained_export" in execution:
            return OutputContract(family="rfic60", variant="rfic60_modal_retained_diagnostic", role=None)
        scene = rfic60.get("modal_calibration")
        _require(isinstance(scene, dict) and isinstance(scene.get("design"), str), ErrorCode.UNSUPPORTED,
                 "Modal calibration output contract requires its frozen fixture design")
        # The frozen field protocol alone selects the coherent version-3 record.
        coherent = execution.get("field_protocol") == RFIC_MODAL_COHERENT_PROTOCOL
        return OutputContract(
            family="rfic60", variant="rfic60_modal_calibration", role="production_rfic_basis",
            relative_path="calibration/readback.yaml", payload_kind="mapping",
            payload_schemas=("metaclaw.hfss-modal-calibration-exports/" + ("3" if coherent else "2"),),
            binding={"design": scene["design"], "numerical_profile": _plain(scene.get("numerical_profile")),
                     "coherent_source": coherent},
            references="calibration")
    if profile == RFIC_CURRENT_PROFILE:
        retained = execution.get("retained_export")
        if isinstance(retained, dict) and retained.get("diagnostic") == RFIC_CURRENT_RETAINED_DIAGNOSTIC:
            return OutputContract(family="rfic60", variant="rfic60_current_representation_diagnostic", role=None)
        # Any other retained export reopens the solution and runs the same exporter.
        frequencies = _rfic60_frequencies(simir)
        fixture = rfic60.get("current_fixture")
        _require(len(frequencies) == 1 and isinstance(fixture, dict) and isinstance(fixture.get("study_id"), str),
                 ErrorCode.UNSUPPORTED, "RFIC current output contract requires its frozen fixture and one frequency")
        binding = {"candidate_id": fixture["study_id"], "source_basis_id": rfic60.get("source_basis_id"),
                   "frequency_hz": frequencies[0]}
        _require(rfic60.get("excitation_mode", RFIC_CURRENT_COMPOSITE) == RFIC_CURRENT_COMPOSITE, ErrorCode.UNSUPPORTED,
                 "Unknown RFIC current excitation mode has no output contract")
        if rfic60.get("excitation_mode") == RFIC_CURRENT_COMPOSITE:
            return OutputContract(
                family="rfic60", variant="rfic60_current_composite", role="production_rfic_response",
                relative_path="rfic60-current-composite/exports.yaml", payload_kind="mapping",
                payload_schemas=("metaclaw.hfss-floating-current-composite-exports/1",), binding=binding,
                references="rfic60-current-composite")
        return OutputContract(
            family="rfic60", variant="rfic60_current_basis", role="production_rfic_basis",
            relative_path="rfic60-current/exports.yaml", payload_kind="mapping",
            payload_schemas=("metaclaw.hfss-floating-current-exports/1",), binding=binding, references="rfic60-current")
    _require(profile is None, ErrorCode.UNSUPPORTED, "Unknown RFIC physics profile has no output contract")
    scene = request.get("scene")
    _require(isinstance(scene, dict) and isinstance(execution.get("purpose"), str), ErrorCode.UNSUPPORTED,
             "Standard RFIC output contract requires its frozen scene and purpose")
    return OutputContract(
        family="rfic60", variant="rfic60_standard_basis", role="production_rfic_basis",
        relative_path="rfic60/exports.yaml", payload_kind="mapping",
        payload_schemas=("metaclaw.rfic60-hfss-native-exports/1",),
        binding={"candidate_id": scene.get("candidate_id"), "geometry_revision": scene.get("revision"),
                 "purpose": execution["purpose"], "source_basis_id": rfic60.get("source_basis_id"),
                 "port_manifest": _plain(rfic60.get("port_manifest")), "frequencies_hz": _rfic60_frequencies(simir)},
        references="rfic60")


def expected_output_contract(simir):
    """The closed expected primary output of one frozen canonical source, or None.

    Family and variant come only from the frozen SimIR (never a report, file
    name or roster order), mirroring the exporters' own variant predicates.
    Antenna keeps its existing role (None here). Retained diagnostics and the
    conditional pilot return a role-less contract. Unknown shapes are refused.
    """
    _require(isinstance(simir, dict), ErrorCode.INVALID_INPUT, "Output contract requires a frozen SimIR mapping")
    metadata = simir.get("metadata") if isinstance(simir.get("metadata"), dict) else {}
    design = metadata.get("canonical_design")
    _require(isinstance(design, dict) and design.get("kind") in FAMILIES and isinstance(design.get("request"), dict),
             ErrorCode.INVALID_INPUT, "Output contract requires an explicit canonical design binding")
    kind = design["kind"]
    if kind == "antenna_scene":
        numerics = design["request"].get("hfss_numerics")
        retained = numerics.get("retained_export") if isinstance(numerics, dict) else None
        if isinstance(retained, dict) and retained.get("action") == "reopen_adaptive_pass_snapshot_only":
            return OutputContract(family=kind, variant="retained_adaptive_pass_snapshot", role=None,
                                  relative_path="retained-adaptive-pass-rf.yaml", payload_kind="mapping",
                                  payload_schemas=("metaclaw.hfss-antenna-complex-rf/1",))
        return None
    if kind in _NETWORK_ROSTERS:
        return _network_contract(simir, kind)
    if kind == "rfic_array":
        return _array_contract(metadata)
    return _rfic60_contract(simir, metadata, design["request"])


def contract_declaration(contract, file_record, *, run_id):
    """Worker-side declaration of a source-selected output under this contract version."""
    _require(isinstance(contract, OutputContract) and contract.role in CONTRACT_ROLES, ErrorCode.INVALID_INPUT,
             "A diagnostic source variant declares no production output")
    spec = CONTRACT_ROLES[contract.role]
    return {"schema": DECLARATION_SCHEMA, "role": contract.role, "type": spec.export_type,
            "file": _file_record(file_record, spec.label),
            "binding": {"run_id": run_id, "family": contract.family, "output_scope": OUTPUT_SCOPE,
                        "output_contract": contract.schema, "variant": contract.variant}}


def designate(contract, exported, *, export_dir, run_id):
    """The declaration for the one exported descriptor at the contract's exact path.

    The path is derived from the frozen source contract and must match one
    exported record uniquely; the first matching basename is never chosen.
    """
    _require(isinstance(contract, OutputContract) and contract.role in CONTRACT_ROLES, ErrorCode.INVALID_INPUT,
             "A diagnostic source variant declares no production output")
    # Exported records carry resolved paths (file_record), so resolve the root too.
    wanted = Path(export_dir).resolve() / contract.relative_path
    matches = [item for item in exported if isinstance(item, dict) and _same_path(item.get("path", ""), wanted)]
    _require(len(matches) == 1, ErrorCode.NATIVE_FAILURE,
             f"Source-selected {CONTRACT_ROLES[contract.role].label} was not exported exactly once")
    return contract_declaration(contract, matches[0], run_id=run_id)


def descriptor_key(item):
    """Hashable identity of one exported file record; malformed rows have none."""
    if not isinstance(item, dict):
        return None
    try:
        return (str(item["path"]), str(item["sha256"]), int(item["size"]))
    except (KeyError, TypeError, ValueError):
        return None


def _file_record(value, label):
    _require(isinstance(value, dict) and set(value) == _FILE_KEYS
             and isinstance(value["path"], str) and os.path.isabs(value["path"])
             and isinstance(value["sha256"], str) and len(value["sha256"]) == 64
             and set(value["sha256"]) <= set("0123456789abcdef")
             and type(value["size"]) is int and value["size"] >= 0,
             ErrorCode.PROTOCOL_MISMATCH, f"Designated {label} descriptor is not an exact file record")
    return dict(value)


def _same_path(left, right):
    return os.path.normcase(os.path.abspath(str(left))) == os.path.normcase(os.path.abspath(str(right)))


def production_declaration(role, file_record, *, run_id, family, frequencies_hz=None):
    """Worker-side manifest entry naming one production output and its binding."""
    spec = ROLES[role]
    _require(family in spec.families, ErrorCode.OWNERSHIP_MISMATCH,
             f"{spec.label} production output is not owned by design family {family}")
    binding = {"run_id": run_id, "family": family, "output_scope": OUTPUT_SCOPE}
    if frequencies_hz is not None:
        binding["frequencies_hz"] = list(frequencies_hz)
    return {"schema": DECLARATION_SCHEMA, "role": role, "type": spec.export_type,
            "file": _file_record(file_record, spec.label), "binding": binding}


def _declarations(report):
    declared = {}
    entries = report.get(MANIFEST_KEY)
    if entries is not None:
        _require(isinstance(entries, list), ErrorCode.PROTOCOL_MISMATCH, "Production export manifest must be a list")
        for entry in entries:
            _require(isinstance(entry, dict) and set(entry) == _DECLARATION_KEYS
                     and entry.get("schema") == DECLARATION_SCHEMA and _role_spec(entry.get("role")) is not None
                     and isinstance(entry.get("binding"), dict)
                     and all(isinstance(entry["binding"].get(key), str) for key in ("run_id", "family", "output_scope")),
                     ErrorCode.PROTOCOL_MISMATCH, "Malformed or unknown production export declaration")
            spec = _role_spec(entry["role"])
            _require(entry["type"] == spec.export_type, ErrorCode.PROTOCOL_MISMATCH,
                     "Production export type differs from its declared role")
            _require(entry["role"] not in declared, ErrorCode.OWNERSHIP_MISMATCH,
                     f"Native report contains duplicate designated {spec.label} descriptors")
            declared[entry["role"]] = {"file": _file_record(entry["file"], spec.label), "binding": entry["binding"],
                                       "source": "production_manifest"}
    for spec in ROLES.values():
        legacy = report.get(spec.legacy_report_key) if spec.legacy_report_key else None
        if legacy is None:
            continue
        record = _file_record(legacy, spec.label)
        if spec.role in declared:
            _require(declared[spec.role]["file"] == record, ErrorCode.OWNERSHIP_MISMATCH,
                     f"Explicit and compatibility {spec.label} production descriptors conflict")
        else:
            declared[spec.role] = {"file": record, "binding": None, "source": "compatibility_report_key"}
    return declared


def _reported_family(report):
    for path in (("plan", "scope", "source_scope", "design_kind"),
                 ("resource_contract", "canonical_design_binding", "source_scope", "design_kind")):
        value = report
        for key in path:
            value = value.get(key) if isinstance(value, dict) else None
        if value is not None:
            _require(isinstance(value, str), ErrorCode.PROTOCOL_MISMATCH, "Native report design family must be text")
            return value
    return None


@dataclass
class ProductionPlan:
    family: str | None
    run_id: str
    required: tuple
    designated: dict
    status: dict = field(default_factory=dict)
    contract: OutputContract | None = None
    exports_root: str | None = None
    exported_paths: frozenset = frozenset()
    observed: dict = field(default_factory=dict)

    def wanted_keys(self):
        return {descriptor_key(record) for record in self.designated.values()}

    def receipt(self, selected=None):
        selected = selected or {}
        value = {"schema": SELECTION_SCHEMA, "family": self.family, "run_id": self.run_id,
                 "required_roles": list(self.required), "status": dict(self.status),
                 "selected": {role: dict(record) for role, record in self.designated.items() if role in selected}}
        if self.contract is not None:
            value["output_contract"] = self.contract.to_mapping()
            value["designations"] = {role: selected[role] for role in self.designated
                                     if role in CONTRACT_ROLES and role in selected}
        return value


def _path_key(path):
    # Producers record unresolved paths; exported descriptors are resolved.
    return os.path.normcase(os.path.realpath(str(path)))


def plan_production_exports(report, *, family, run_id, run_root, manifest=None, contract=None):
    """Select exactly one designated descriptor per role from a sealed report.

    The descriptor must be exported exactly once, live at this run's production
    output scope, belong to this run, and (when the sealed output manifest lists
    exports) be bound there too. Auxiliary copies never satisfy a role.
    ``contract`` is :func:`expected_output_contract` of the run's frozen source:
    it alone selects and requires a source-variant role. Without it a contract
    declaration is recorded but never selected.
    """
    _require(isinstance(report, dict), ErrorCode.PROTOCOL_MISMATCH, "Native report must be a mapping")
    _require(contract is None or isinstance(contract, OutputContract), ErrorCode.INVALID_INPUT,
             "Output contract must come from expected_output_contract")
    declared = _declarations(report)
    diagnostic = report.get(DIAGNOSTIC_REPORT_KEY)
    if diagnostic is not None:
        _require(isinstance(diagnostic, dict) and diagnostic.get("subtype") in DIAGNOSTIC_SUBTYPES,
                 ErrorCode.PROTOCOL_MISMATCH, "Unknown typed diagnostic extraction report")
        _require(not declared, ErrorCode.OWNERSHIP_MISMATCH, "A diagnostic extraction cannot carry a production output")
    # The bound source, the report's own scope and each explicit declaration
    # must name one family; any disagreement is a foreign-owner signal.
    statements = {value for value in [family, _reported_family(report), None if contract is None else contract.family]
                  + [entry["binding"].get("family") for entry in declared.values() if entry["binding"] is not None]
                  if value is not None}
    _require(len(statements) <= 1, ErrorCode.OWNERSHIP_MISMATCH, "Native report belongs to another design family")
    family = next(iter(statements), None)
    _require(family is None or family in FAMILIES, ErrorCode.PROTOCOL_MISMATCH, "Unknown canonical design family")
    success = report.get("success") is True
    required = []
    for spec in ROLES.values():
        if family is not None and family not in spec.families:
            _require(spec.role not in declared, ErrorCode.OWNERSHIP_MISMATCH,
                     f"{spec.label} production output is not owned by design family {family}")
        elif success and diagnostic is None and (family is not None or spec.role in declared):
            # An unknown family (historical report) is held to what it declares.
            required.append(spec.role)
    for role in declared:
        if role not in CONTRACT_ROLES:
            continue
        spec = CONTRACT_ROLES[role]
        _require(family is None or family in spec.families, ErrorCode.OWNERSHIP_MISMATCH,
                 f"{spec.label} production output is not owned by design family {family}")
        if contract is not None:
            _require(contract.role is not None, ErrorCode.OWNERSHIP_MISMATCH,
                     "A diagnostic source variant cannot carry a production output")
            _require(role == contract.role, ErrorCode.OWNERSHIP_MISMATCH,
                     f"{spec.label} is not the output of source variant {contract.variant}")
    if contract is not None and contract.role is not None and success and diagnostic is None:
        required.append(contract.role)
    for role in required:
        _require(role in declared, ErrorCode.NATIVE_FAILURE,
                 f"Native report is missing its designated {_role_spec(role).label} descriptor")
    exported = report.get("exported_files", [])
    _require(isinstance(exported, list), ErrorCode.PROTOCOL_MISMATCH, "Native exported file roster must be a list")
    manifest_exports = None
    if manifest is not None:
        _require(isinstance(manifest, dict), ErrorCode.PROTOCOL_MISMATCH, "Sealed output manifest must be a mapping")
        _require(manifest.get("run_id", run_id) == run_id, ErrorCode.OWNERSHIP_MISMATCH,
                 "Sealed output manifest belongs to another native run")
        manifest_exports = manifest.get("exports")
        _require(manifest_exports is None or isinstance(manifest_exports, list), ErrorCode.PROTOCOL_MISMATCH,
                 "Sealed output manifest exports must be a list")
    source_order = report.get("s11_source_binding", {}).get("native_source_order") if isinstance(
        report.get("s11_source_binding"), dict) else None
    # Only a source contract binds referenced files, so only it needs the roster.
    exported_paths = frozenset() if contract is None else frozenset(
        _path_key(item["path"]) for item in exported if isinstance(item, dict) and isinstance(item.get("path"), str))
    plan = ProductionPlan(family=family, run_id=run_id, required=tuple(required), designated={}, contract=contract,
                          exports_root=str(Path(run_root) / "exports"), exported_paths=exported_paths,
                          observed={"native_source_order": deepcopy(source_order)})
    for role, declaration in declared.items():
        spec, record = _role_spec(role), declaration["file"]
        if role in CONTRACT_ROLES and contract is None:
            # Without the run's frozen source contract nothing is selected.
            plan.status[role] = "source_contract_unavailable"
            continue
        matches = sum(1 for item in exported if item == record)
        if matches == 0:
            _require(role not in required, ErrorCode.NATIVE_FAILURE,
                     f"Native report did not export its designated {spec.label} payload")
            plan.status[role] = "declared_not_exported"
            continue
        _require(matches == 1, ErrorCode.OWNERSHIP_MISMATCH,
                 f"Native report contains duplicate designated {spec.label} descriptors")
        relative = contract.relative_path if role in CONTRACT_ROLES else spec.basename
        _require(_same_path(record["path"], Path(run_root) / "exports" / relative), ErrorCode.OWNERSHIP_MISMATCH,
                 f"Designated {spec.label} is outside this run's production output scope")
        _require(report.get("run_id") == run_id, ErrorCode.OWNERSHIP_MISMATCH,
                 f"Designated {spec.label} belongs to another native run")
        binding = declaration["binding"]
        _require(binding is None or (binding.get("run_id") == run_id and binding.get("family") == family
                                     and binding.get("output_scope") == OUTPUT_SCOPE),
                 ErrorCode.OWNERSHIP_MISMATCH, f"Designated {spec.label} binding names another run, family or scope")
        if role in CONTRACT_ROLES:
            _require(binding.get("output_contract") == contract.schema and binding.get("variant") == contract.variant,
                     ErrorCode.OWNERSHIP_MISMATCH,
                     f"Designated {spec.label} was declared under another output contract or source variant")
        if manifest_exports is None:
            _require(role not in required, ErrorCode.NATIVE_FAILURE,
                     f"Sealed output manifest does not bind the designated {spec.label}")
        else:
            _require(sum(1 for item in manifest_exports if item == record) == 1, ErrorCode.OWNERSHIP_MISMATCH,
                     f"Sealed output manifest does not uniquely bind the designated {spec.label}")
        plan.designated[role] = record
        plan.status[role] = "designated"
    return plan


def _referenced_files(paths, contract, plan):
    """Exports-relative names of the files a primary record references.

    Each must be a file this run exported (so the caller already verified its
    bytes) inside the variant's own directory.
    """
    _require(isinstance(paths, list) and paths and all(isinstance(path, str) and path for path in paths),
             ErrorCode.PROTOCOL_MISMATCH, "Designated record must reference its retained files")
    root = os.path.realpath(str(plan.exports_root))
    base = _path_key(Path(root) / contract.references) + os.sep
    names = set()
    for path in paths:
        key = _path_key(path)
        _require(key in plan.exported_paths, ErrorCode.OWNERSHIP_MISMATCH,
                 "Designated record references a file this run did not export")
        _require(key.startswith(base), ErrorCode.OWNERSHIP_MISMATCH,
                 "Designated record references a file outside its source variant directory")
        names.add(os.path.relpath(os.path.realpath(path), root).replace(os.sep, "/"))
    return sorted(names)


def _equal_fields(value, expected, label):
    for key, wanted in expected.items():
        _require(key in value and value[key] == wanted, ErrorCode.OWNERSHIP_MISMATCH,
                 f"{label} differs from its frozen source: {key}")


def _bind_array(contract, value, plan):
    _require(value.get("scientific_qualified") is False, ErrorCode.PROTOCOL_MISMATCH,
             "Array vector basis must remain explicitly unqualified")
    network = value.get("network")
    _require(isinstance(network, dict) and network.get("run_id") == plan.run_id, ErrorCode.OWNERSHIP_MISMATCH,
             "Array network belongs to another native run")
    _equal_fields(network, contract.binding["network"], "Array network")
    context = network.get("native_context")
    _require(isinstance(context, dict) and context.get("run_id") == plan.run_id, ErrorCode.OWNERSHIP_MISMATCH,
             "Array native context belongs to another native run")
    _equal_fields(context, contract.binding["context"], "Array native context")
    ports = contract.binding["network"]["port_ids"]
    _require(isinstance(value.get("columns"), list) and len(value["columns"]) == len(ports)
             and isinstance(value.get("field_bundle"), dict), ErrorCode.PROTOCOL_MISMATCH,
             "Array vector basis lacks one column per frozen port")
    return {"run_id": plan.run_id, "column_count": len(ports),
            **{key: deepcopy(network[key]) for key in ("port_ids", "frequency_hz", "reference_plane_ids")}}


def _bind_rfic_standard(contract, value, plan):
    _equal_fields(value, contract.binding, "RFIC basis record")
    _require(value.get("scientific_validation_verified") is False, ErrorCode.PROTOCOL_MISMATCH,
             "RFIC basis record must remain scientifically unvalidated")
    return {**{key: deepcopy(value[key]) for key in ("candidate_id", "geometry_revision", "purpose",
                                                    "source_basis_id", "frequencies_hz")},
            "referenced_files": _referenced_files(value.get("files"), contract, plan)}


def _bind_rfic_modal(contract, value, plan):
    expected = contract.binding
    _require(value.get("design") == expected["design"], ErrorCode.OWNERSHIP_MISMATCH,
             "Modal calibration record names another frozen design")
    _require(("numerical_profile" in value) == (expected["numerical_profile"] is not None)
             and value.get("numerical_profile") == expected["numerical_profile"], ErrorCode.OWNERSHIP_MISMATCH,
             "Modal calibration numerical profile differs from its frozen source")
    coherent = expected["coherent_source"]
    _require(("coherent_source" in value) == coherent
             and (value.get("actual_simultaneous_source_exported") is True) == coherent, ErrorCode.OWNERSHIP_MISMATCH,
             "Modal calibration coherent source differs from its frozen field protocol")
    _require(value.get("scientific_validation_verified") is False and value.get("independent_calibration_verified") is False,
             ErrorCode.PROTOCOL_MISMATCH, "Modal calibration record must remain unqualified")
    return {"design": value["design"], "numerical_profile": deepcopy(value.get("numerical_profile")),
            "coherent_source": coherent,
            "referenced_files": _referenced_files([value.get("npz"), value.get("touchstone")], contract, plan)}


def _bind_rfic_current(contract, value, plan):
    _equal_fields(value, contract.binding, "RFIC current record")
    _require(value.get("scientific_validation_verified") is False and value.get("current_normalization_qualified") is False,
             ErrorCode.PROTOCOL_MISMATCH, "RFIC current record must remain unqualified")
    return {**{key: deepcopy(value[key]) for key in ("candidate_id", "source_basis_id", "frequency_hz")},
            "referenced_files": _referenced_files(value.get("files"), contract, plan)}


_MAPPING_BINDERS = {"rfic_array_vector_basis": _bind_array, "rfic60_standard_basis": _bind_rfic_standard,
                    "rfic60_modal_calibration": _bind_rfic_modal, "rfic60_current_basis": _bind_rfic_current,
                    "rfic60_current_composite": _bind_rfic_current}


def _bind_touchstone(contract, network, plan):
    """Full complex network: exact matrix/mode count, source roster and frequencies."""
    expected = contract.binding
    _require(isinstance(network, dict), ErrorCode.PROTOCOL_MISMATCH, "Touchstone reader returned no network")
    count, names, rows = network.get("port_count"), list(network.get("port_names") or []), network.get("s")
    frequencies = [float(value) * 1e9 for value in network.get("frequencies_ghz") or []]
    _require(count == expected["port_count"] and isinstance(rows, list) and len(rows) == len(frequencies)
             and all(isinstance(matrix, list) and len(matrix) == count
                     and all(isinstance(row, list) and len(row) == count
                             and all(isinstance(term, complex) and math.isfinite(term.real) and math.isfinite(term.imag)
                                     for term in row) for row in matrix) for matrix in rows),
             ErrorCode.PROTOCOL_MISMATCH, "Full network matrix or mode count differs from its frozen source")
    rosters = expected["port_rosters"]
    _require(names in rosters, ErrorCode.OWNERSHIP_MISMATCH, "Full network port/mode roster differs from its frozen source")
    # The registry may omit the single-mode suffix the Touchstone roster writes
    # (P1 versus P1:1); both are closed family rosters naming the same ports.
    observed = plan.observed.get("native_source_order")
    _require(observed in rosters and [name.split(":")[0] for name in observed] == [name.split(":")[0] for name in names],
             ErrorCode.OWNERSHIP_MISMATCH, "Full network roster differs from the run's native source order")
    wanted = expected["frequencies_hz"]
    _require(len(frequencies) == len(wanted) and all(abs(a - b) <= 1e-9 * b for a, b in zip(frequencies, wanted)),
             ErrorCode.OWNERSHIP_MISMATCH, "Full network frequency roster differs from its frozen source")
    _require(len(network.get("port_impedance_ohm") or []) == len(wanted) and len(network.get("gamma_per_m") or []) == len(wanted),
             ErrorCode.PROTOCOL_MISMATCH, "Full network lacks its per-frequency port impedance and propagation rows")
    return {"source_kind": expected["source_kind"], "reference_plane": expected["reference_plane"], "port_count": count,
            "port_names": names, "native_source_order": list(observed), "frequencies_hz": list(wanted),
            "reference_impedance_ohm": network.get("reference_impedance_ohm"), "format": network.get("format")}


def _bind_contract_payload(plan, role, record, raw, *, parse, parsers):
    contract, spec = plan.contract, CONTRACT_ROLES[role]
    _require(contract is not None and contract.role == role, ErrorCode.PROTOCOL_MISMATCH,
             f"Designated {spec.label} has no frozen source contract")
    try:
        if contract.payload_kind == "touchstone":
            reader = (parsers or {}).get("touchstone")
            _require(callable(reader), ErrorCode.UNSUPPORTED, "No reviewed Touchstone reader was supplied")
            _require(len(raw) <= TOUCHSTONE_MAX_BYTES, ErrorCode.PROTOCOL_MISMATCH,
                     "Designated full network exceeds the Touchstone reader bound")
            binding = _bind_touchstone(contract, reader(raw, spec.label), plan)
        else:
            value = parse(raw, spec.label)
            _require(isinstance(value, dict) and value.get("schema") in contract.payload_schemas,
                     ErrorCode.PROTOCOL_MISMATCH, f"Designated {spec.label} payload schema differs")
            binding = _MAPPING_BINDERS[contract.variant](contract, value, plan)
    except HfssApiError:
        raise
    except (ValueError, TypeError, KeyError, AttributeError, UnicodeError) as exc:
        raise HfssApiError(ErrorCode.PROTOCOL_MISMATCH, f"Designated {spec.label} payload is malformed: {exc}") from exc
    return {"schema": DESIGNATION_SCHEMA, "role": role, "variant": contract.variant, "output_contract": contract.schema,
            "payload_kind": contract.payload_kind, "path": record["path"], "sha256": record["sha256"],
            "size": record["size"], "binding": binding, "scientific_qualified": False}


def bind_production_payloads(plan, payloads, *, parse, source_request=None, parsers=None):
    """Parse the verified designated bytes and bind them to the native source.

    ``payloads`` maps :func:`descriptor_key` to bytes the caller verified;
    ``source_request`` is the canonical request whose scene, candidate and
    frequency roster the antenna RF must reproduce exactly. ``parsers`` holds
    the caller's reviewed readers by payload kind (``"touchstone"``); a
    request never supplies one. A contract role yields a compact designation
    record; its bulk numerical data stays in the designated files.
    """
    selected = {}
    for role, record in plan.designated.items():
        spec = _role_spec(role)
        raw = payloads.get(descriptor_key(record))
        _require(raw is not None, ErrorCode.NATIVE_FAILURE,
                 f"Native report did not export its designated {spec.label} payload")
        _require(len(raw) == record["size"] and hashlib.sha256(raw).hexdigest() == record["sha256"],
                 ErrorCode.OWNERSHIP_MISMATCH, f"Designated {spec.label} bytes differ from the sealed descriptor")
        if role in CONTRACT_ROLES:
            selected[role] = _bind_contract_payload(plan, role, record, raw, parse=parse, parsers=parsers)
            continue
        value = parse(raw, spec.payload_label)
        _require(isinstance(value, dict) and value.get("schema") == spec.payload_schema, ErrorCode.PROTOCOL_MISMATCH,
                 f"Designated {spec.label} payload schema differs")
        if source_request is not None and role == "production_complex_rf":
            scene = source_request.get("scene") if isinstance(source_request, dict) else None
            _require(isinstance(scene, dict) and value.get("scene") == scene
                     and value.get("candidate") == source_request.get("candidate"), ErrorCode.OWNERSHIP_MISMATCH,
                     "Designated antenna RF is bound to another source scene or candidate")
            _require(value.get("frequencies_hz") == scene.get("frequencies_hz"), ErrorCode.OWNERSHIP_MISMATCH,
                     "Designated antenna RF frequency roster differs from its bound source")
        selected[role] = value
    return selected


def declared_auxiliary_work(numerics):
    """Auxiliary native work a retained-export request declares before launch."""
    numerics = numerics if isinstance(numerics, dict) else {}
    return [{"diagnostic": key, "declared_work": work}
            for key, _, _, work in AUXILIARY_DIAGNOSTICS if numerics.get(key) is not None]


def auxiliary_native_work(report):
    """Observed auxiliary native work in one native report.

    Each row is a separately owned diagnostic in this run, never production
    output or timing; ``analyze_calls`` comes from the native record itself.
    """
    _require(isinstance(report, dict), ErrorCode.PROTOCOL_MISMATCH, "Native report must be a mapping")
    rows = []
    for request_key, record_key, count_key, work in AUXILIARY_DIAGNOSTICS:
        record = report.get(record_key)
        if record is None:
            continue
        calls = record.get(count_key) if isinstance(record, dict) else None
        _require(type(calls) is int and calls >= 0, ErrorCode.PROTOCOL_MISMATCH,
                 f"Native {record_key} record lacks its Analyze count")
        cases = record.get("cases") if work == "native_mesh_generation" else None
        meshes = sum(1 for row in cases if isinstance(row, dict) and "generate_mesh" in row) if isinstance(cases, list) else 0
        rows.append({"diagnostic": request_key, "native_record": record_key, "declared_work": work,
                     "status": record.get("status"), "analyze_calls": calls,
                     "fresh_auxiliary_solve_performed": calls > 0, "native_mesh_generations": meshes,
                     "production_output": False, "timing_eligible": False})
    return rows


def primary_analyze_observed(report):
    """True when any primary setup row records a native Analyze."""
    setups = report.get("setups") if isinstance(report.get("setups"), list) else []
    return any(isinstance(row, dict) and (row.get("analyze_setup_returned_true") is True or (
        isinstance(row.get("resource_solve"), dict) and row["resource_solve"].get("native_analyze_completed") is True))
        for row in setups)


def classify_execution(report, *, host_accepted):
    """Original solve versus extraction-only recovery; never promote a replay.

    Native flags are retained verbatim in the report. A report that both
    declares retained-solution export and claims ``solver_execution_verified``
    is classified as extraction-only and the contradiction is recorded.
    Auxiliary Analyze calls in an extraction run are reported separately and
    never fold into, or out of, the extraction-only primary classification.
    """
    _require(isinstance(report, dict), ErrorCode.PROTOCOL_MISMATCH, "Native report must be a mapping")
    extraction = (report.get("retained_solution_export_only") is True
                  or report.get("antenna_retained_solution_export_only") is True)
    claimed_solve = report.get("solver_execution_verified") is True
    accepted = host_accepted is True
    auxiliary = auxiliary_native_work(report)
    auxiliary_calls = sum(row["analyze_calls"] for row in auxiliary)
    result = {"schema": CLASSIFICATION_SCHEMA,
              "execution_kind": (ExecutionKind.EXTRACTION_ONLY if extraction else ExecutionKind.FRESH_SOLVE).value,
              "fresh_solve_performed": bool(accepted and claimed_solve and not extraction),
              "solver_execution_verified": bool(accepted and claimed_solve and not extraction),
              "retained_solution_export_verified": bool(
                  accepted and extraction and report.get("success") is True
                  and (report.get("retained_solution_export_verified") is True or claimed_solve)),
              "original_solve_id": None, "native_flag_contradiction": None,
              "auxiliary_native_work": auxiliary, "auxiliary_fresh_analyze_calls": auxiliary_calls,
              "primary_analyze_observed": primary_analyze_observed(report),
              "execution_ownership": ("fresh_solve" if not extraction else
                                      "extraction_with_auxiliary_fresh_solve" if auxiliary_calls else "extraction_only")}
    if extraction:
        construction = report.get("construction") if isinstance(report.get("construction"), dict) else {}
        original = construction.get("original_native_run_id")
        result["original_solve_id"] = original if isinstance(original, str) and original else None
        if claimed_solve:
            result["native_flag_contradiction"] = (
                "Native report claims solver_execution_verified for a retained-solution export; "
                "it is classified extraction-only and not promoted to a fresh solve")
    return result
