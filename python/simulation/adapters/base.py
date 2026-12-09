from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence


class AdapterError(RuntimeError):
    """Raised when a solver adapter cannot translate or validate a request."""


class AdapterLossSeverity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


@dataclass(frozen=True)
class AdapterLoss:
    severity: AdapterLossSeverity
    code: str
    message: str
    simir_path: str = ""
    unsupported_value: Any = None
    recommended_action: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "severity": self.severity.value,
            "code": self.code,
            "message": self.message,
            "simir_path": self.simir_path,
            "unsupported_value": self.unsupported_value,
            "recommended_action": self.recommended_action,
        }


@dataclass(frozen=True)
class AdapterArtifact:
    kind: str
    path: str
    description: str = ""
    media_type: str = "application/octet-stream"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "kind": self.kind,
            "path": self.path,
            "description": self.description,
            "media_type": self.media_type,
        }


@dataclass(frozen=True)
class AdapterCapability:
    adapter_id: str
    display_name: str
    solver_family: str
    physics_domains: Sequence[str]
    geometry_kinds: Sequence[str]
    material_domains: Sequence[str]
    study_types: Sequence[str]
    output_formats: Sequence[str]
    execution_modes: Sequence[str] = field(default_factory=lambda: ("translate_only",))
    version: str = "0.1"
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "adapter_id": self.adapter_id,
            "display_name": self.display_name,
            "solver_family": self.solver_family,
            "physics_domains": list(self.physics_domains),
            "geometry_kinds": list(self.geometry_kinds),
            "material_domains": list(self.material_domains),
            "study_types": list(self.study_types),
            "output_formats": list(self.output_formats),
            "execution_modes": list(self.execution_modes),
            "version": self.version,
            "notes": self.notes,
        }


@dataclass(frozen=True)
class AdapterAssessment:
    adapter_id: str
    compatible: bool
    losses: List[AdapterLoss]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "adapter_id": self.adapter_id,
            "compatible": self.compatible,
            "losses": [loss.to_dict() for loss in self.losses],
        }


@dataclass(frozen=True)
class AdapterTranslationResult:
    adapter_id: str
    success: bool
    artifacts: List[AdapterArtifact] = field(default_factory=list)
    losses: List[AdapterLoss] = field(default_factory=list)
    backend_payload: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "adapter_id": self.adapter_id,
            "success": self.success,
            "artifacts": [artifact.to_dict() for artifact in self.artifacts],
            "losses": [loss.to_dict() for loss in self.losses],
            "backend_payload": dict(self.backend_payload),
        }


class SimulationAdapter(ABC):
    """Abstract contract for real solver translators.

    Implementations may translate only, submit a local solver job, or submit to a
    managed service, but they must report unsupported SimIR features explicitly.
    The base class intentionally provides no fake execution fallback.
    """

    capability: AdapterCapability

    def assess(self, simir: Mapping[str, Any]) -> AdapterAssessment:
        return assess_simir_against_capability(simir, self.capability)

    @abstractmethod
    def translate(self, simir: Mapping[str, Any], output_dir: Path) -> AdapterTranslationResult:
        """Translate a SimIR document into backend-native artifacts."""


def assess_simir_against_capability(simir: Mapping[str, Any], capability: AdapterCapability) -> AdapterAssessment:
    losses: List[AdapterLoss] = []
    _require_schema_valid(simir, losses)
    _check_nodes(simir, capability, losses)
    _check_node_motion(simir, capability, losses)
    _check_materials(simir, capability, losses)
    _check_studies(simir, capability, losses)
    compatible = not any(loss.severity == AdapterLossSeverity.ERROR for loss in losses)
    return AdapterAssessment(adapter_id=capability.adapter_id, compatible=compatible, losses=losses)


def _require_schema_valid(simir: Mapping[str, Any], losses: List[AdapterLoss]) -> None:
    try:
        if __package__ == "adapters":  # Retained flat runtime import surface.
            from simir.validate import validate_simir
        else:
            from ..simir.validate import validate_simir
    except Exception as exc:
        losses.append(
            AdapterLoss(
                AdapterLossSeverity.ERROR,
                "simir_validator_unavailable",
                f"Could not import SimIR validator: {exc}",
                recommended_action="Install MetaClaw SimIR validation dependencies before adapter translation.",
            )
        )
        return

    errors = validate_simir(simir)
    for error in errors:
        losses.append(
            AdapterLoss(
                AdapterLossSeverity.ERROR,
                "invalid_simir",
                str(error),
                recommended_action="Fix the SimIR document before backend translation.",
            )
        )


def _check_nodes(simir: Mapping[str, Any], capability: AdapterCapability, losses: List[AdapterLoss]) -> None:
    supported = set(capability.geometry_kinds)
    for index, node in enumerate(_items(simir, "nodes")):
        geometry = node.get("geometry") if isinstance(node, Mapping) else {}
        kind = geometry.get("kind") if isinstance(geometry, Mapping) else None
        if kind and kind not in supported:
            losses.append(
                AdapterLoss(
                    AdapterLossSeverity.ERROR,
                    "unsupported_geometry",
                    f"Adapter {capability.adapter_id} does not support geometry kind {kind!r}.",
                    simir_path=f"nodes[{index}].geometry.kind",
                    unsupported_value=kind,
                    recommended_action="Approximate the object with supported primitives or choose another adapter.",
                )
            )


def _check_node_motion(simir: Mapping[str, Any], capability: AdapterCapability, losses: List[AdapterLoss]) -> None:
    for index, node in enumerate(_items(simir, "nodes")):
        motion = node.get("motion") if isinstance(node, Mapping) else None
        if not isinstance(motion, Mapping) or not motion:
            continue
        node_id = node.get("id", index)
        losses.append(
            AdapterLoss(
                AdapterLossSeverity.WARNING,
                "unsupported_node_motion",
                (
                    f"Adapter {capability.adapter_id} does not declare time-varying node-motion support; "
                    f"node {node_id!r} will be translated at its current static frame while motion metadata is preserved."
                ),
                simir_path=f"nodes[{index}].motion",
                unsupported_value=_motion_summary(motion),
                recommended_action=(
                    "Route this SimIR to a motion-aware/time-domain workflow or expand the adapter before treating outputs "
                    "as a dynamic-scene solve."
                ),
            )
        )


def _motion_summary(motion: Mapping[str, Any]) -> Dict[str, Any]:
    samples = motion.get("samples")
    return {
        "kind": motion.get("kind"),
        "sample_count": len(samples) if isinstance(samples, list) else 0,
        "keys": sorted(str(key) for key in motion.keys()),
    }


def _check_materials(simir: Mapping[str, Any], capability: AdapterCapability, losses: List[AdapterLoss]) -> None:
    supported = set(capability.material_domains)
    for index, material in enumerate(_items(simir, "materials")):
        domains = material.get("domains") if isinstance(material, Mapping) else {}
        if not isinstance(domains, Mapping):
            continue
        for domain in domains:
            if domain not in supported:
                losses.append(
                    AdapterLoss(
                        AdapterLossSeverity.WARNING,
                        "unsupported_material_domain",
                        f"Adapter {capability.adapter_id} cannot consume material domain {domain!r}; it will be omitted.",
                        simir_path=f"materials[{index}].domains.{domain}",
                        unsupported_value=domain,
                        recommended_action="Keep the domain for another solver, or map it to a supported backend property.",
                    )
                )


def _check_studies(simir: Mapping[str, Any], capability: AdapterCapability, losses: List[AdapterLoss]) -> None:
    supported_studies = set(capability.study_types)
    supported_outputs = set(capability.output_formats)
    for study_index, study in enumerate(_items(simir, "studies")):
        study_type = (study.get("kind") or study.get("type")) if isinstance(study, Mapping) else None
        if study_type and study_type not in supported_studies:
            losses.append(
                AdapterLoss(
                    AdapterLossSeverity.ERROR,
                    "unsupported_study_type",
                    f"Adapter {capability.adapter_id} does not support study type {study_type!r}.",
                    simir_path=f"studies[{study_index}].kind",
                    unsupported_value=study_type,
                    recommended_action="Choose a backend that supports this study or change the requested solver objective.",
                )
            )
        outputs = study.get("outputs") if isinstance(study, Mapping) else []
        if isinstance(outputs, list):
            for output_index, output in enumerate(outputs):
                output_format = output.get("format") if isinstance(output, Mapping) else None
                if output_format and output_format not in supported_outputs:
                    losses.append(
                        AdapterLoss(
                            AdapterLossSeverity.WARNING,
                            "unsupported_output_format",
                            f"Adapter {capability.adapter_id} may not emit output format {output_format!r}.",
                            simir_path=f"studies[{study_index}].outputs[{output_index}].format",
                            unsupported_value=output_format,
                            recommended_action="Request a supported output format or add a post-processing converter.",
                        )
                    )


def _items(payload: Mapping[str, Any], key: str) -> Iterable[Mapping[str, Any]]:
    value = payload.get(key)
    if not isinstance(value, list):
        return []
    return [item for item in value if isinstance(item, Mapping)]
