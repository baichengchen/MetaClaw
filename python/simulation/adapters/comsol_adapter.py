"""Production SimIR-to-COMSOL execution-plan adapter.

The adapter translates only when SimIR carries a valid multiphysics problem and
an existing reviewed MPH template.  It does not emit placeholder Java code and
does not claim that translation is a solver execution.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Dict, List, Mapping
from metaclaw_core.yaml_io import write_yaml

from .base import (
    AdapterAssessment,
    AdapterArtifact,
    AdapterCapability,
    AdapterLoss,
    AdapterLossSeverity,
    AdapterTranslationResult,
    SimulationAdapter,
)

try:
    from ..multiphysics_ir import (
        migrate_multiphysics_problem,
        validate_multiphysics_problem,
    )
except ImportError:  # Imported with python/simulation on sys.path.
    from multiphysics_ir import migrate_multiphysics_problem, validate_multiphysics_problem  # type: ignore


COMSOL_CAPABILITY = AdapterCapability(
    adapter_id="comsol",
    display_name="COMSOL Multiphysics Batch",
    solver_family="comsol_multiphysics",
    physics_domains=["em", "thermal", "mechanical"],
    geometry_kinds=[
        "box",
        "sphere",
        "cylinder",
        "plane",
        "mesh",
        "cad",
        "asset_ref",
        "imported_asset",
    ],
    material_domains=["em", "thermal", "mechanical"],
    study_types=[
        "fem_frequency_domain",
        "thermal",
        "mechanical",
        "coupled_multiphysics",
        "optimization",
    ],
    output_formats=["yaml", "csv", "image", "volume", "native"],
    execution_modes=["translate_only", "local_batch"],
    version="0.1",
    notes=(
        "Strict adapter for versioned multiphysics IR and reviewed COMSOL MPH templates. "
        "Execution is delegated to run_comsol_problem, which requires real local solver evidence."
    ),
)


class ComsolAdapter(SimulationAdapter):
    capability = COMSOL_CAPABILITY

    def assess(self, simir: Mapping[str, Any]) -> AdapterAssessment:
        base = super().assess(simir)
        losses = list(base.losses)
        multiphysics = simir.get("multiphysics")
        preferred_targets = _preferred_targets(simir)
        coupled_requested = any(
            isinstance(study, Mapping) and study.get("kind") == "coupled_multiphysics"
            for study in simir.get("studies", [])
        )
        if not isinstance(multiphysics, Mapping):
            severity = (
                AdapterLossSeverity.ERROR
                if coupled_requested or "comsol" in preferred_targets
                else AdapterLossSeverity.ERROR
            )
            losses.append(
                AdapterLoss(
                    severity,
                    "multiphysics_problem_missing",
                    "COMSOL translation requires a versioned SimIR multiphysics problem block.",
                    simir_path="multiphysics",
                    recommended_action=(
                        "Build the problem with multiphysics_ir.build_multiphysics_problem and attach it to SimIR."
                    ),
                )
            )
        else:
            try:
                problem = migrate_multiphysics_problem(multiphysics)
                for error in validate_multiphysics_problem(problem):
                    losses.append(
                        AdapterLoss(
                            AdapterLossSeverity.ERROR,
                            "invalid_multiphysics_problem",
                            error,
                            simir_path="multiphysics",
                            recommended_action="Migrate and validate the multiphysics problem before translation.",
                        )
                    )
                template_path = _template_path(problem)
                if template_path is None:
                    losses.append(
                        AdapterLoss(
                            AdapterLossSeverity.ERROR,
                            "comsol_template_missing",
                            "COMSOL translation requires multiphysics.execution.template_path.",
                            simir_path="multiphysics.execution.template_path",
                            recommended_action="Select a reviewed, version-controlled MPH model template.",
                        )
                    )
                elif template_path.suffix.lower() != ".mph" or not template_path.is_file():
                    losses.append(
                        AdapterLoss(
                            AdapterLossSeverity.ERROR,
                            "comsol_template_unavailable",
                            f"COMSOL MPH template is unavailable: {template_path}",
                            simir_path="multiphysics.execution.template_path",
                            unsupported_value=str(template_path),
                            recommended_action="Provide an existing non-empty .mph template path.",
                        )
                    )
                elif template_path.stat().st_size == 0:
                    losses.append(
                        AdapterLoss(
                            AdapterLossSeverity.ERROR,
                            "comsol_template_empty",
                            f"COMSOL MPH template is empty: {template_path}",
                            simir_path="multiphysics.execution.template_path",
                            recommended_action="Replace the template with a valid COMSOL model.",
                        )
                    )
            except Exception as exc:
                losses.append(
                    AdapterLoss(
                        AdapterLossSeverity.ERROR,
                        "invalid_multiphysics_problem",
                        str(exc),
                        simir_path="multiphysics",
                        recommended_action="Migrate and validate the multiphysics problem before translation.",
                    )
                )
        compatible = not any(loss.severity == AdapterLossSeverity.ERROR for loss in losses)
        return AdapterAssessment(
            adapter_id=self.capability.adapter_id,
            compatible=compatible,
            losses=losses,
        )

    def translate(self, simir: Mapping[str, Any], output_dir: Path) -> AdapterTranslationResult:
        assessment = self.assess(simir)
        losses = list(assessment.losses)
        if not assessment.compatible:
            return AdapterTranslationResult(
                adapter_id=self.capability.adapter_id,
                success=False,
                losses=losses,
            )

        problem = migrate_multiphysics_problem(simir["multiphysics"])
        template_path = _template_path(problem)
        assert template_path is not None  # Proven by assess().
        output_dir = Path(output_dir).expanduser().resolve(strict=False)
        output_dir.mkdir(parents=True, exist_ok=True)
        simir_path = output_dir / "simir_input.yaml"
        problem_path = output_dir / "multiphysics_problem.yaml"
        manifest_path = output_dir / "comsol_execution_manifest.yaml"
        write_yaml(simir_path, dict(simir), sort_keys=True)
        write_yaml(problem_path, problem, sort_keys=True)

        artifacts = [
            AdapterArtifact(
                "simir_input",
                str(simir_path),
                "Schema-valid SimIR input for COMSOL translation.",
                "application/yaml",
            ),
            AdapterArtifact(
                "multiphysics_problem",
                str(problem_path),
                "Versioned multiphysics problem consumed by the strict COMSOL backend.",
                "application/yaml",
            ),
        ]
        execution = problem.get("execution", {})
        resource_assignment = {
            "template_path": str(template_path),
            "study": execution.get("study"),
            "compute_mode": execution.get("compute_mode", "cpu"),
            "cores": execution.get("cores"),
            "timeout_seconds": execution.get("timeout_seconds"),
            # Preserve the typed value.  The execution boundary rejects values
            # such as the string "false" instead of silently enabling export.
            "export_fields": execution.get("export_fields", True),
            "expected_outputs": execution.get("expected_outputs", []),
        }
        resource_assignment = {
            key: value for key, value in resource_assignment.items() if value is not None
        }
        manifest: Dict[str, Any] = {
            "storage_schema": "metaclaw.comsol.execution-plan/2",
            "encoding": "metaclaw.comsol-owned-yaml/2",
            "adapter": self.capability.to_dict(),
            "simir_id": _simir_id(simir),
            "problem_id": problem["problem_id"],
            "problem_sha256": _sha256(problem_path),
            "template": {
                "path": str(template_path),
                "sha256": _sha256(template_path),
                "coupling": problem["template"],
            },
            "backend": {
                "callable": "simulation.modules.comsol_integration:run_comsol_problem",
                "resource_assignment": resource_assignment,
                "success_requires_solver_execution_verified": True,
                "generic_model_completion_contract": "evidence_only",
                "scientific_success_supported": False,
            },
            "translation_only": True,
            "solver_execution": False,
            "losses": [loss.to_dict() for loss in losses],
            "artifacts": [artifact.to_dict() for artifact in artifacts],
        }
        write_yaml(manifest_path, manifest, sort_keys=True)
        artifacts.append(
            AdapterArtifact(
                "manifest",
                str(manifest_path),
                "COMSOL batch execution contract and local SHA-256 template provenance.",
                "application/yaml",
            )
        )
        return AdapterTranslationResult(
            adapter_id=self.capability.adapter_id,
            success=True,
            artifacts=artifacts,
            losses=losses,
            backend_payload={
                "manifest": manifest,
                "problem": problem,
                "resource_assignment": resource_assignment,
                "solver_execution": False,
            },
        )


def _template_path(problem: Mapping[str, Any]) -> Path | None:
    execution = problem.get("execution")
    if not isinstance(execution, Mapping):
        return None
    value = execution.get("template_path")
    if not value:
        return None
    return Path(str(value)).expanduser().resolve(strict=False)


def _preferred_targets(simir: Mapping[str, Any]) -> List[str]:
    policy = simir.get("adapter_policy")
    values = policy.get("preferred_targets", []) if isinstance(policy, Mapping) else []
    return [str(value) for value in values]


def _simir_id(simir: Mapping[str, Any]) -> str:
    metadata = simir.get("metadata")
    return str(metadata.get("id") or "simir") if isinstance(metadata, Mapping) else "simir"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


__all__ = ["COMSOL_CAPABILITY", "ComsolAdapter"]
