#!/usr/bin/env python3
"""Verify the source-bound definition of MetaClaw's five research kernels."""

from __future__ import annotations

import argparse
import ast
import hashlib
try:
    from scripts import yaml_data as yaml_io
except ImportError:
    import yaml_data as yaml_io
from pathlib import Path
import tempfile
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
TRACKED_DEFINITION = ROOT / "research" / "metaclaw_five_research_kernels_definition.yaml"
SCHEMA = "metaclaw.five-research-kernels-definition/2.0"

KERNELS = (
    {
        "kernel_id": "semantic_differential_compiler",
        "direction": 1,
        "module": "python/simulation/scientific_compiler/semantic_differential.py",
        "test": "python/simulation/test_semantic_differential.py",
        "dependencies": (
            "python/metaclaw_core/canonical_yaml.py",
            "python/metaclaw_core/yaml_io.py",
            "python/simulation/scientific_compiler/__init__.py",
        ),
        "problem": "detect QoI-invalidating semantic loss during solver lowering",
        "primary_metric": "dangerous_false_equivalence_rate",
        "optimal_design": "minimum_cost_witness_cover",
        "required_symbols": (
            "build_reference_commitment",
            "compile_semantic_differential",
            "select_witness_set",
            "order_active_witnesses",
            "verify_semantic_differential_report",
        ),
    },
    {
        "kernel_id": "physics_role_selector_synthesis",
        "direction": 2,
        "module": "python/simulation/scientific_compiler/physics_role_binding.py",
        "test": "python/simulation/test_physics_role_binding.py",
        "dependencies": ("python/simulation/scientific_compiler/__init__.py",),
        "problem": "rebind physical roles across topology-changing geometry edits",
        "primary_metric": "unsafe_binding_rate",
        "optimal_design": "minimum_stable_unique_selector",
        "required_symbols": (
            "synthesize_physics_role_binding",
            "apply_physics_role_selector",
            "replay_physics_role_binding",
        ),
    },
    {
        "kernel_id": "physics_oracle_cegis_validator_synthesis",
        "direction": 3,
        "module": "python/simulation/scientific_compiler/validator_synthesis.py",
        "test": "python/simulation/test_validator_synthesis.py",
        "dependencies": ("python/simulation/scientific_compiler/__init__.py",),
        "problem": "synthesize minimal deterministic screens for scientific setup defects",
        "primary_metric": "critical_defect_escape_rate",
        "optimal_design": "minimum_validity_preserving_hitting_set",
        "required_symbols": (
            "CounterexampleOracleBinding",
            "synthesize_validator",
            "evaluate_synthesized_validator",
            "verify_synthesis_artifact",
        ),
    },
    {
        "kernel_id": "representation_aware_certified_correction",
        "direction": 4,
        "module": "python/simulation/maxwell_certification/representation_aware.py",
        "test": "python/simulation/test_representation_aware_maxwell.py",
        "dependencies": (
            "python/simulation/maxwell_certification/core.py",
            "python/simulation/maxwell_certification/__init__.py",
        ),
        "problem": "reuse arbitrary approximate fields while controlling target QoI error",
        "primary_metric": "false_acceptance_rate_and_native_solve_avoidance",
        "optimal_design": "minimum_cost_selective_dispatcher_under_zero_false_acceptance",
        "required_symbols": (
            "CompatibleTransfer",
            "TransferBoundEvidence",
            "DualEvidence",
            "run_representation_aware_correction",
            "replay_representation_aware_report",
        ),
    },
    {
        "kernel_id": "scientific_counterexample_compiler",
        "direction": 5,
        "module": "python/simulation/scientific_compiler/counterexample_compiler.py",
        "test": "python/simulation/test_counterexample_compiler.py",
        "dependencies": ("python/simulation/scientific_compiler/__init__.py",),
        "problem": "find minimal physics-valid cases that expose unsupported scientific claims",
        "primary_metric": "valid_minimal_counterexamples_per_oracle_cost",
        "optimal_design": "minimum_cost_one_minimal_failure_and_nonredundant_suite",
        "required_symbols": (
            "compile_counterexamples",
            "replay_counterexample_report",
            "select_counterexample_suite",
            "write_counterexample_release",
        ),
    },
)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_json(value: Any) -> str:
    return _sha256_bytes(
        yaml_io.dumps(value, sort_keys=True).encode("utf-8")
    )


def _source_symbols(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    return {
        node.name
        for node in tree.body
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
    }


def _schema_constants(path: Path) -> dict[str, str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    schemas: dict[str, str] = {}
    for node in tree.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if (
            isinstance(target, ast.Name)
            and (target.id.endswith("SCHEMA") or target.id.endswith("SCHEMA_VERSION"))
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            schemas[target.id] = node.value.value
    return dict(sorted(schemas.items()))


def build_definition() -> dict[str, Any]:
    records = []
    for raw in KERNELS:
        module = ROOT / raw["module"]
        test = ROOT / raw["test"]
        if not module.is_file() or not test.is_file():
            raise SystemExit(f"missing research-kernel file: {module if not module.is_file() else test}")
        symbols = _source_symbols(module)
        missing = sorted(set(raw["required_symbols"]) - symbols)
        if missing:
            raise SystemExit(f"{raw['kernel_id']} is missing required symbols: {missing}")
        dependency_records = []
        for relative in raw["dependencies"]:
            dependency = ROOT / relative
            if not dependency.is_file():
                raise SystemExit(
                    f"{raw['kernel_id']} is missing dependency: {relative}"
                )
            dependency_records.append(
                {
                    "relative_path": relative,
                    "sha256": _sha256_bytes(dependency.read_bytes()),
                }
            )
        record = {
            key: value
            for key, value in raw.items()
            if key not in {"required_symbols", "dependencies"}
        }
        record.update(
            {
                "module_sha256": _sha256_bytes(module.read_bytes()),
                "test_sha256": _sha256_bytes(test.read_bytes()),
                "required_symbols": list(raw["required_symbols"]),
                "schema_constants": _schema_constants(module),
                "transitive_dependencies": dependency_records,
                "transitive_dependencies_sha256": _sha256_json(
                    dependency_records
                ),
                "synthetic_protocol_calibration_only": True,
            }
        )
        records.append(record)
    body = {
        "schema": SCHEMA,
        "kernel_count": len(records),
        "kernels": records,
        "acceptance_contract": {
            "all_focused_tests_must_pass": True,
            "semantic_replay_required": True,
            "fail_closed_terminals_required": True,
            "native_or_external_performance_claim_authorized": False,
            "external_governance_required_for_public_benchmark_claim": True,
        },
    }
    return {**body, "definition_sha256": _sha256_json(body)}


def _atomic_write(path: Path, value: dict[str, Any]) -> None:
    if path.suffix.lower() not in {'.yaml', '.yml'}:
        raise ValueError('Current definition requires YAML')
    yaml_io.write_yaml(path, value, sort_keys=True)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh-tracked-definition", action="store_true")
    args = parser.parse_args()
    current = build_definition()
    if args.refresh_tracked_definition:
        _atomic_write(TRACKED_DEFINITION, current)
    elif not TRACKED_DEFINITION.is_file():
        raise SystemExit(
            "tracked research-kernel definition is missing; run with "
            "--refresh-tracked-definition after review"
        )
    else:
        tracked = yaml_io.loads(TRACKED_DEFINITION.read_text(encoding="utf-8"))
        if tracked != current:
            raise SystemExit(
                "research-kernel source/definition drift detected; review changes and "
                "refresh explicitly"
            )
    print(
        yaml_io.dumps({
                "verified": True,
                "kernel_count": current["kernel_count"],
                "definition_sha256": current["definition_sha256"],
            }, sort_keys=True)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
