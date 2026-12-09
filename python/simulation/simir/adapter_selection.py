from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import re
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence

if __package__ == "simir":  # Retained flat runtime import surface.
    from adapters import AdapterAssessment, SimulationAdapter
    from adapters.comsol_adapter import ComsolAdapter
    from adapters.hfss_adapter import HfssPyaedtAdapter
    from adapters.sionna_adapter import SionnaRtAdapter
    from materials import MaterialLibraryStore
else:
    from ..adapters import AdapterAssessment, SimulationAdapter
    from ..adapters.comsol_adapter import ComsolAdapter
    from ..adapters.hfss_adapter import HfssPyaedtAdapter
    from ..adapters.sionna_adapter import SionnaRtAdapter
    from ..materials import MaterialLibraryStore

from .converters import ConversionResult, geometry_ir_to_simir, scene_ir_to_simir
from .material_grounding import load_material_grounding_context, material_frequency_repair_payload
from .validate import validate_simir


# Planned target identifiers are intentionally broader than the production
# adapter registry returned by available_simir_adapters(). A mapping here makes
# a target addressable in SimIR; it does not claim artifact lowering or solver
# execution support.
PLANNED_TARGET_TO_ADAPTER_ID = {
    "hfss": "hfss_pyaedt",
    "ansys_aedt": "hfss_pyaedt",
    "sionna_rt": "sionna_rt",
    "remcom_wireless_insite": "remcom_wireless_insite",
    "remcom_xfdtd": "remcom_xfdtd",
    "comsol": "comsol",
    "feko": "feko",
    "cst": "cst",
    "nuhertz_filtersolutions": "nuhertz_filtersolutions",
    "openems": "openems",
    "meep": "meep",
    "ansys_lumerical_fdtd": "ansys_lumerical_fdtd",
    "tmm": "tmm",
    "witwin": "witwin",
    "openusd": "openusd",
}
# Backward-compatible public name used by existing callers.
TARGET_TO_ADAPTER_ID = PLANNED_TARGET_TO_ADAPTER_ID
MATERIAL_FREQUENCY_ERROR_RE = re.compile(
    r"^studies\[(?P<study_index>\d+)\] frequency request (?P<request_label>.+?) "
    r"\((?P<start_hz>[0-9.eE+-]+)-(?P<stop_hz>[0-9.eE+-]+) Hz\) exceeds material "
    r"'(?P<material_id>[^']+)' EM property '(?P<property_name>[^']+)' valid frequency range on "
    r"node '(?P<node_id>[^']+)' material_slots\[(?P<slot_index>\d+)\]$"
)


@dataclass(frozen=True)
class AdapterSelection:
    adapter_id: str
    preferred: bool
    reason: str


def available_simir_adapters() -> List[SimulationAdapter]:
    """Return locally implemented SimIR adapters.

    This registry exposes real translators only. Backends that are planned but
    not implemented are reported as missing preferred targets instead of being
    represented by placeholder adapters.
    """

    return [HfssPyaedtAdapter(), SionnaRtAdapter(), ComsolAdapter()]


def geometry_ir_compatibility_payload(
    ops: Sequence[Mapping[str, Any]],
    *,
    document_id: str = "api_geometry_compatibility",
    adapters: Optional[Sequence[SimulationAdapter]] = None,
    material_store: Optional[MaterialLibraryStore] = None,
) -> Dict[str, Any]:
    conversion = geometry_ir_to_simir(list(ops), document_id=document_id, material_store=material_store)
    return _conversion_payload(conversion, adapters=adapters, material_store=material_store)


def scene_ir_compatibility_payload(
    ops: Sequence[Mapping[str, Any]],
    *,
    document_id: str = "api_scene_compatibility",
    adapters: Optional[Sequence[SimulationAdapter]] = None,
    material_store: Optional[MaterialLibraryStore] = None,
) -> Dict[str, Any]:
    conversion = scene_ir_to_simir(list(ops), document_id=document_id, material_store=material_store)
    return _conversion_payload(conversion, adapters=adapters, material_store=material_store)


def build_adapter_compatibility_report(
    simir: Mapping[str, Any],
    *,
    adapters: Optional[Sequence[SimulationAdapter]] = None,
    material_store: Optional[MaterialLibraryStore] = None,
) -> Dict[str, Any]:
    adapter_list = list(adapters) if adapters is not None else available_simir_adapters()
    registered_adapter_ids = {adapter.capability.adapter_id for adapter in adapter_list}
    schema_errors = validate_simir(simir)
    schema_diagnostics = schema_error_diagnostics(schema_errors, simir=simir, material_store=material_store)
    preferred_targets = _preferred_targets(simir)
    preferred_adapter_ids = _preferred_adapter_ids(preferred_targets)
    allow_surrogates = _allow_surrogates(simir)

    assessments = [_adapter_assessment_payload(adapter.assess(simir), adapter) for adapter in adapter_list]
    selection = _select_adapter(
        assessments,
        preferred_adapter_ids,
        allow_fallback=not preferred_targets or allow_surrogates,
    )
    unresolved_targets = _unresolved_preferred_targets(preferred_targets, registered_adapter_ids)
    capability_gaps = _capability_gaps(assessments, unresolved_targets)
    repair_candidates = _solver_repair_candidates(capability_gaps)

    selected_adapter_id = selection.adapter_id if selection else None
    return {
        "success": not schema_errors and selected_adapter_id is not None,
        "checked_at": datetime.now().isoformat(timespec="seconds"),
        "schema_valid": not schema_errors,
        "schema_errors": schema_errors,
        "schema_diagnostics": schema_diagnostics,
        "preferred_targets": preferred_targets,
        "preferred_adapter_ids": preferred_adapter_ids,
        "registered_adapter_ids": sorted(registered_adapter_ids),
        "selected_adapter_id": selected_adapter_id,
        "selected_preferred": bool(selection.preferred) if selection else False,
        "selection_reason": (
            selection.reason
            if selection
            else _no_selection_reason(
                schema_errors,
                capability_gaps,
                preferred_targets=preferred_targets,
                allow_surrogates=allow_surrogates,
            )
        ),
        "adapters": assessments,
        "unresolved_preferred_targets": unresolved_targets,
        "capability_gaps": capability_gaps,
        "repair_candidates": repair_candidates,
        "execution_policy": {
            "mode": "capability_assessment_only",
            "solver_execution": False,
            "artifact_translation": False,
            "allow_surrogates": allow_surrogates,
            "note": "No HFSS, Sionna, or other solver process is launched by this compatibility report.",
        },
    }


def _conversion_payload(
    conversion: ConversionResult,
    *,
    adapters: Optional[Sequence[SimulationAdapter]],
    material_store: Optional[MaterialLibraryStore],
) -> Dict[str, Any]:
    payload: Dict[str, Any] = {
        "simir": conversion.simir or None,
        "simir_conversion": {
            "success": conversion.success,
            "warnings": list(conversion.warnings),
            "errors": list(conversion.errors),
        },
    }
    if conversion.success:
        payload["simir_compatibility"] = build_adapter_compatibility_report(
            conversion.simir,
            adapters=adapters,
            material_store=material_store,
        )
    else:
        diagnostics = schema_error_diagnostics(
            conversion.errors,
            simir=conversion.simir,
            material_store=material_store,
        )
        payload["simir_compatibility"] = {
            "success": False,
            "schema_valid": False,
            "schema_errors": list(conversion.errors),
            "schema_diagnostics": diagnostics,
            "selected_adapter_id": None,
            "selection_reason": "simir_conversion_failed",
            "adapters": [],
            "unresolved_preferred_targets": [],
            "capability_gaps": [
                {
                    "kind": "conversion_error",
                    "severity": "error",
                    "message": error,
                }
                for error in conversion.errors
            ],
            "execution_policy": {
                "mode": "capability_assessment_only",
                "solver_execution": False,
                "artifact_translation": False,
            },
        }
    return payload


def schema_error_diagnostics(
    schema_errors: Sequence[str],
    *,
    simir: Optional[Mapping[str, Any]] = None,
    material_store: Optional[MaterialLibraryStore] = None,
) -> List[Dict[str, Any]]:
    diagnostics: List[Dict[str, Any]] = []
    grounding_context = None
    for error in schema_errors:
        if not isinstance(error, str):
            continue
        material_frequency = _material_frequency_diagnostic(error)
        if material_frequency is not None:
            if grounding_context is None:
                grounding_context = load_material_grounding_context(store=material_store)
            material_frequency["repair"] = material_frequency_repair_payload(
                material_id=str(material_frequency["material_id"]),
                property_name=str(material_frequency["property_name"]),
                start_hz=float(material_frequency["requested_start_hz"]),
                stop_hz=float(material_frequency["requested_stop_hz"]),
                simir=simir,
                context=grounding_context,
            )
            diagnostics.append(material_frequency)
        else:
            diagnostics.append(
                {
                    "kind": "schema_error",
                    "severity": "error",
                    "code": "schema_validation",
                    "message": error,
                    "recommended_action": "Fix the SimIR document before selecting or launching a solver.",
                }
            )
    return diagnostics


def _material_frequency_diagnostic(error: str) -> Optional[Dict[str, Any]]:
    match = MATERIAL_FREQUENCY_ERROR_RE.match(error)
    if not match:
        return None
    groups = match.groupdict()
    start_hz = float(groups["start_hz"])
    stop_hz = float(groups["stop_hz"])
    material_id = groups["material_id"]
    property_name = groups["property_name"]
    node_id = groups["node_id"]
    request_label = groups["request_label"]
    return {
        "kind": "schema_error",
        "severity": "error",
        "code": "material_frequency_range",
        "message": (
            f"Material {material_id!r} EM property {property_name!r} on node {node_id!r} "
            f"does not cover study frequency request {request_label!r}."
        ),
        "simir_path": f"studies[{int(groups['study_index'])}]",
        "study_index": int(groups["study_index"]),
        "request_label": request_label,
        "requested_start_hz": start_hz,
        "requested_stop_hz": stop_hz,
        "material_id": material_id,
        "property_name": property_name,
        "node_id": node_id,
        "slot_index": int(groups["slot_index"]),
        "recommended_action": (
            "Choose a material record whose EM data is valid over the requested frequency range, "
            "or change the study frequency/sweep to stay within the material's declared valid range."
        ),
        "raw_error": error,
    }


def _adapter_assessment_payload(assessment: AdapterAssessment, adapter: SimulationAdapter) -> Dict[str, Any]:
    return {
        **assessment.to_dict(),
        "status": "compatible" if assessment.compatible else "incompatible",
        "capability": adapter.capability.to_dict(),
    }


def _preferred_targets(simir: Mapping[str, Any]) -> List[str]:
    policy = simir.get("adapter_policy") if isinstance(simir, Mapping) else {}
    targets = policy.get("preferred_targets", []) if isinstance(policy, Mapping) else []
    return _unique_strings(targets)


def _preferred_adapter_ids(preferred_targets: Sequence[str]) -> List[str]:
    adapter_ids = []
    for target in preferred_targets:
        adapter_id = TARGET_TO_ADAPTER_ID.get(target)
        if adapter_id and adapter_id not in adapter_ids:
            adapter_ids.append(adapter_id)
    return adapter_ids


def _allow_surrogates(simir: Mapping[str, Any]) -> bool:
    policy = simir.get("adapter_policy") if isinstance(simir, Mapping) else {}
    value = policy.get("allow_surrogates", True) if isinstance(policy, Mapping) else True
    return value if isinstance(value, bool) else True


def _select_adapter(
    assessments: Sequence[Mapping[str, Any]],
    preferred_adapter_ids: Sequence[str],
    *,
    allow_fallback: bool = True,
) -> Optional[AdapterSelection]:
    by_id = {str(item.get("adapter_id")): item for item in assessments}
    for adapter_id in preferred_adapter_ids:
        item = by_id.get(adapter_id)
        if item and item.get("compatible"):
            return AdapterSelection(adapter_id=adapter_id, preferred=True, reason="preferred_adapter_compatible")
    if not allow_fallback:
        return None
    for item in assessments:
        if item.get("compatible"):
            return AdapterSelection(
                adapter_id=str(item.get("adapter_id")),
                preferred=False,
                reason="fallback_adapter_compatible",
            )
    return None


def _unresolved_preferred_targets(
    preferred_targets: Sequence[str],
    registered_adapter_ids: Iterable[str],
) -> List[Dict[str, Any]]:
    registered = set(registered_adapter_ids)
    unresolved = []
    for target in preferred_targets:
        adapter_id = TARGET_TO_ADAPTER_ID.get(target)
        if adapter_id is None:
            unresolved.append(
                {
                    "target": target,
                    "adapter_id": None,
                    "severity": "warning",
                    "message": f"Preferred target {target!r} is not mapped to a MetaClaw adapter.",
                    "recommended_action": "Add a target-to-adapter mapping when the backend is implemented.",
                }
            )
        elif adapter_id not in registered:
            unresolved.append(
                {
                    "target": target,
                    "adapter_id": adapter_id,
                    "severity": "warning",
                    "message": f"Preferred target {target!r} has no registered production adapter.",
                    "recommended_action": "Implement and register the adapter before offering artifact translation or execution.",
                }
            )
    return unresolved


def _capability_gaps(
    assessments: Sequence[Mapping[str, Any]],
    unresolved_targets: Sequence[Mapping[str, Any]],
) -> List[Dict[str, Any]]:
    gaps: List[Dict[str, Any]] = []
    for item in assessments:
        for loss in item.get("losses", []):
            if isinstance(loss, Mapping) and loss.get("severity") in {"error", "warning"}:
                gaps.append(
                    {
                        "kind": "adapter_loss",
                        "adapter_id": item.get("adapter_id"),
                        **dict(loss),
                    }
                )
    for item in unresolved_targets:
        gaps.append({"kind": "unregistered_preferred_target", **dict(item)})
    return gaps


def _solver_repair_candidates(capability_gaps: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    candidates: List[Dict[str, Any]] = []
    for gap in capability_gaps:
        if not isinstance(gap, Mapping):
            continue
        unsupported_value = gap.get("unsupported_value") if isinstance(gap.get("unsupported_value"), Mapping) else {}
        repair = unsupported_value.get("repair") if isinstance(unsupported_value.get("repair"), Mapping) else {}
        if not repair:
            continue
        execution_policy = repair.get("execution_policy") if isinstance(repair.get("execution_policy"), Mapping) else {}
        blocked_conductors = [
            dict(item) for item in repair.get("blocked_conductors", []) if isinstance(item, Mapping)
        ]
        operations = [dict(item) for item in repair.get("operations", []) if isinstance(item, Mapping)]
        candidates.append(
            {
                "kind": repair.get("kind") or "solver_repair",
                "status": repair.get("status") or "unknown",
                "validation_status": repair.get("validation_status") or "",
                "adapter_id": gap.get("adapter_id") or gap.get("adapter") or "",
                "code": gap.get("code") or gap.get("kind") or "capability_gap",
                "severity": gap.get("severity") or "warning",
                "simir_path": gap.get("simir_path") or gap.get("path") or "",
                "message": gap.get("message") or "",
                "recommended_action": gap.get("recommended_action") or "",
                "supported_fixture": repair.get("supported_fixture") or "",
                "execution_policy": dict(execution_policy),
                "blocked_conductors": blocked_conductors,
                "operations": operations,
                "repair": dict(repair),
            }
        )
    return candidates


def _no_selection_reason(
    schema_errors: Sequence[str],
    capability_gaps: Sequence[Mapping[str, Any]],
    *,
    preferred_targets: Sequence[str] = (),
    allow_surrogates: bool = True,
) -> str:
    if schema_errors:
        return "invalid_simir"
    if preferred_targets and not allow_surrogates:
        return "preferred_adapter_unavailable_surrogates_disabled"
    if capability_gaps:
        return "no_compatible_registered_adapter"
    return "no_registered_adapters"


def _unique_strings(values: Iterable[Any]) -> List[str]:
    result = []
    for value in values:
        item = str(value)
        if item and item not in result:
            result.append(item)
    return result
