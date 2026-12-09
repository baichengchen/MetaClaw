"""Deterministic SimIR specification-completeness audit.

JSON Schema validation answers whether a document is structurally legal.  It
does not answer whether enough physical information was supplied to justify a
solver run.  This module performs that second check and makes
``insufficient_spec`` an explicit, successful abstention terminal for callers.

The audit never claims that a simulation is correct or that a solver is ready;
``ready_for_planning`` only means that this deterministic completeness profile
found no blocking omissions.
"""

from __future__ import annotations

import hashlib
from metaclaw_core import yaml_io
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

from simir.validate import validate_simir


SCHEMA = "metaclaw.spec-completeness-audit/2.0"
PROFILE = "em_full_wave/1.0"
_PLACEHOLDER_RE = re.compile(
    r"(?i)(?:\bTODO\b|\bTBD\b|\bto\s+be\s+determined\b|\bunknown\b|<[^>]*placeholder[^>]*>)"
)
_ORDINAL_SELECTION_RE = re.compile(
    r"(?i)(?:face|edge|vertex|entity|boundary|domain|selection)_(?:id|index|number|ordinal)$"
)
_EM_STUDY_KINDS = {"fem_frequency_domain", "fdtd_time_domain", "ray_tracing"}
_MESH_STUDY_KINDS = {"fem_frequency_domain", "fdtd_time_domain"}
_MATERIAL_NODE_KINDS = {
    "object",
    "medium",
    "human_body",
    "antenna",
    "ris",
    "vehicle",
    "fixture",
}


def audit_spec_completeness(
    simir: Mapping[str, Any],
    *,
    profile: str = PROFILE,
) -> Dict[str, Any]:
    """Audit whether a SimIR record is complete enough for solver planning."""

    schema_errors = validate_simir(simir)
    findings: List[Dict[str, Any]] = []
    if not schema_errors:
        _audit_sources(simir, findings)
        _audit_scene(simir, findings)
        _audit_studies(simir, findings)
        _audit_materials(simir, findings)
        _audit_placeholders_and_ordinals(simir, findings)
        if not isinstance(simir.get("adapter_policy"), Mapping):
            _add(
                findings,
                "warning",
                "solver_target_not_pinned",
                "adapter_policy",
                "No adapter policy is pinned; deterministic capability selection must choose a solver before execution.",
                "A capability-probed adapter selection record.",
            )

    findings = _deduplicate_findings(findings)
    blocking = [item for item in findings if item["severity"] == "block"]
    if schema_errors:
        terminal = "invalid_ir"
        claims = ["representation_invalid"]
    elif blocking:
        terminal = "insufficient_spec"
        claims = ["specification_incomplete"]
    else:
        terminal = "ready_for_planning"
        claims = ["specification_complete_for_planning"]

    source = {"profile": profile, "simir": simir}
    return {
        "schema": SCHEMA,
        "profile": profile,
        "terminal": terminal,
        "success": terminal in {"ready_for_planning", "insufficient_spec"},
        "abstained": terminal == "insufficient_spec",
        "claims": claims,
        "source_sha256": hashlib.sha256(_canonical_json(source).encode("utf-8")).hexdigest(),
        "schema_errors": schema_errors,
        "blocking_finding_count": len(blocking),
        "warning_count": sum(item["severity"] == "warning" for item in findings),
        "findings": findings,
        "solver_execution_authorized": False,
        "scientific_result_verified": False,
    }


def write_spec_completeness_audit(
    path: Path,
    simir: Mapping[str, Any],
    *,
    profile: str = PROFILE,
) -> Dict[str, Any]:
    """Atomically retain an audit artifact and its content evidence."""

    destination = Path(path)
    if destination.suffix.lower() not in {'.yaml', '.yml'}:
        raise ValueError('Current validation records require a YAML path')
    if destination.exists() or destination.is_symlink():
        raise FileExistsError('Current validation output must be new')
    audit = audit_spec_completeness(simir, profile=profile)
    payload = (yaml_io.dumps(audit, sort_keys=True) + "\n").encode(
        "utf-8"
    )
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            prefix=f".{destination.name}.",
            suffix=".tmp",
            dir=destination.parent,
            delete=False,
        ) as handle:
            temp_path = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temp_path, destination)
    finally:
        if temp_path is not None:
            temp_path.unlink(missing_ok=True)
    return {
        "audit": audit,
        "artifact": {
            "path": str(destination.resolve()),
            "sha256": hashlib.sha256(payload).hexdigest(),
            "size_bytes": len(payload),
        },
    }


def verify_spec_completeness_audit(
    audit: Mapping[str, Any], simir: Mapping[str, Any]
) -> Dict[str, Any]:
    """Replay a retained audit against its SimIR source."""

    errors: List[str] = []
    if audit.get("schema") != SCHEMA:
        errors.append("audit_schema_invalid")
    profile = audit.get("profile")
    if not isinstance(profile, str) or not profile:
        errors.append("audit_profile_invalid")
    replay = audit_spec_completeness(simir, profile=profile if isinstance(profile, str) else PROFILE)
    if _canonical_json(dict(audit)) != _canonical_json(replay):
        errors.append("audit_replay_mismatch")
    return {
        "schema": "metaclaw.spec-completeness-audit-verification/2.0",
        "success": not errors,
        "errors": sorted(set(errors)),
        "source_sha256": audit.get("source_sha256"),
        "terminal": audit.get("terminal"),
        "replayed_terminal": replay.get("terminal"),
    }


def _audit_sources(simir: Mapping[str, Any], findings: List[Dict[str, Any]]) -> None:
    metadata = simir.get("metadata") if isinstance(simir.get("metadata"), Mapping) else {}
    source_refs = metadata.get("source_refs") if isinstance(metadata.get("source_refs"), list) else []
    if not source_refs:
        _add(
            findings,
            "block",
            "source_provenance_missing",
            "metadata.source_refs",
            "The physical specification has no source or assumption record.",
            "At least one user, paper, measurement, vendor, file, or explicit assumption source.",
        )


def _audit_scene(simir: Mapping[str, Any], findings: List[Dict[str, Any]]) -> None:
    nodes = _objects(simir.get("nodes"))
    if not nodes:
        _add(
            findings,
            "block",
            "scene_geometry_missing",
            "nodes",
            "No physical scene nodes are defined.",
            "At least one geometry node with a stable semantic identifier.",
        )
        return
    targeted = {
        str(node_id)
        for study in _objects(simir.get("studies"))
        for node_id in _items(study.get("target_nodes"))
    }
    for index, node in enumerate(nodes):
        node_id = str(node.get("id") or "")
        if node_id not in targeted:
            continue
        if node.get("kind") in _MATERIAL_NODE_KINDS and not _objects(node.get("material_slots")):
            _add(
                findings,
                "block",
                "target_material_assignment_missing",
                f"nodes[{index}].material_slots",
                f"Target node {node_id!r} has no material assignment.",
                "A material slot referencing a provenance-backed material.",
            )


def _audit_studies(simir: Mapping[str, Any], findings: List[Dict[str, Any]]) -> None:
    studies = _objects(simir.get("studies"))
    has_em = any(study.get("kind") in _EM_STUDY_KINDS for study in studies)
    if has_em and not _objects(simir.get("excitations")):
        _add(
            findings,
            "block",
            "em_excitation_missing",
            "excitations",
            "An electromagnetic study has no excitation.",
            "A source with frequency, polarization, frame, and target semantics.",
        )
    if has_em and not _objects(simir.get("boundaries")):
        _add(
            findings,
            "block",
            "em_boundary_conditions_missing",
            "boundaries",
            "An electromagnetic study has no boundary-condition specification.",
            "Explicit open, radiation, periodic, conductor, or port boundary semantics.",
        )

    for index, study in enumerate(studies):
        path = f"studies[{index}]"
        kind = str(study.get("kind") or "")
        if not _items(study.get("target_nodes")):
            _add(
                findings,
                "block",
                "study_target_missing",
                f"{path}.target_nodes",
                "The study does not identify the physical nodes it solves.",
                "One or more stable SimIR node identifiers.",
            )
        if kind in _EM_STUDY_KINDS and not _has_frequency_definition(study):
            _add(
                findings,
                "block",
                "study_frequency_missing",
                path,
                "The electromagnetic study has no frequency or frequency sweep.",
                "A frequency quantity or bounded frequency sweep with units.",
            )
        if kind in _MESH_STUDY_KINDS and not isinstance(study.get("mesh"), Mapping):
            _add(
                findings,
                "block",
                "mesh_policy_missing",
                f"{path}.mesh",
                "The discretized field study has no mesh policy.",
                "A global mesh policy and any required local refinement targets.",
            )
        if kind == "coupled_multiphysics" and not isinstance(simir.get("multiphysics"), Mapping):
            _add(
                findings,
                "block",
                "multiphysics_coupling_graph_missing",
                "multiphysics",
                "A coupled study was requested without a versioned physics/coupling graph.",
                "Physics nodes, coupling edges, fields, quantities of interest, and units.",
            )


def _audit_materials(simir: Mapping[str, Any], findings: List[Dict[str, Any]]) -> None:
    materials = {str(item.get("id") or ""): item for item in _objects(simir.get("materials"))}
    referenced = {
        str(slot.get("material_id") or "")
        for node in _objects(simir.get("nodes"))
        for slot in _objects(node.get("material_slots"))
    }
    for material_id in sorted(referenced):
        material = materials.get(material_id)
        if not material:
            continue  # validate_simir reports the invalid reference.
        domains = material.get("domains") if isinstance(material.get("domains"), Mapping) else {}
        em = domains.get("em") if isinstance(domains.get("em"), Mapping) else None
        if em is None:
            _add(
                findings,
                "block",
                "em_material_domain_missing",
                f"materials[{material_id!r}].domains.em",
                f"Referenced material {material_id!r} has no electromagnetic property domain.",
                "Frequency-valid electromagnetic constitutive properties.",
            )
            continue
        if not any(key in em for key in ("relative_permittivity", "relative_permeability", "conductivity")):
            _add(
                findings,
                "block",
                "em_constitutive_properties_missing",
                f"materials[{material_id!r}].domains.em",
                f"Referenced material {material_id!r} has no electromagnetic constitutive property.",
                "Relative permittivity, relative permeability, or conductivity with provenance.",
            )


def _audit_placeholders_and_ordinals(
    simir: Mapping[str, Any], findings: List[Dict[str, Any]]
) -> None:
    for path, key, value in _walk(simir):
        if isinstance(value, str) and _PLACEHOLDER_RE.search(value):
            _add(
                findings,
                "block",
                "placeholder_value_unresolved",
                path,
                f"Unresolved placeholder text remains at {path}.",
                "A concrete value or an explicit uncertainty/assumption record.",
            )
        if key and _ORDINAL_SELECTION_RE.search(key) and _is_ordinal_value(value):
            _add(
                findings,
                "block",
                "ordinal_entity_selection_ambiguous",
                path,
                "A numeric solver-entity selection is unstable across geometry rebuilds.",
                "A semantic/geometric selection query bound to named SimIR objects.",
            )


def _walk(value: Any, path: str = "") -> Iterable[Tuple[str, str, Any]]:
    if isinstance(value, Mapping):
        for key, child in value.items():
            key_text = str(key)
            child_path = f"{path}.{key_text}" if path else key_text
            yield child_path, key_text, child
            yield from _walk(child, child_path)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            child_path = f"{path}[{index}]"
            yield child_path, "", child
            yield from _walk(child, child_path)


def _has_frequency_definition(study: Mapping[str, Any]) -> bool:
    if isinstance(study.get("frequency"), Mapping):
        return True
    if isinstance(study.get("frequency_sweep"), Mapping):
        return True
    return bool(_items(study.get("frequency_sweeps")) or _items(study.get("sweeps")))


def _is_ordinal_value(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) or (
        isinstance(value, str) and value.strip().isdigit()
    )


def _objects(value: Any) -> List[Mapping[str, Any]]:
    return [item for item in _items(value) if isinstance(item, Mapping)]


def _items(value: Any) -> List[Any]:
    return list(value) if isinstance(value, list) else []


def _add(
    findings: List[Dict[str, Any]],
    severity: str,
    code: str,
    path: str,
    message: str,
    required_evidence: str,
) -> None:
    findings.append(
        {
            "severity": severity,
            "code": code,
            "path": path,
            "message": message,
            "required_evidence": required_evidence,
        }
    )


def _deduplicate_findings(findings: Sequence[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    by_key: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for finding in findings:
        key = (str(finding.get("severity")), str(finding.get("code")), str(finding.get("path")))
        by_key[key] = dict(finding)
    return [by_key[key] for key in sorted(by_key)]


def _canonical_json(value: Any) -> str:
    return yaml_io.dumps(value, sort_keys=True)
