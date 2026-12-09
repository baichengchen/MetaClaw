"""Proof-carrying approximation experiments for discrete Maxwell systems.

This package is intentionally separate from ``capability_benchmark``.  The
existing L0--L6 release is source-hash frozen; the research prototype here can
evolve without silently changing that release's validator identity.
"""

from .core import (
    CandidateField,
    CertificationPolicy,
    MaxwellLinearProblem,
    MethodOutcome,
    apply_method,
    certify_candidate,
    project_constraints,
    solve_reference,
)
from .fixtures import build_fixture_campaign
from .representation_aware import (
    CompatibleTransfer,
    DualEvidence,
    RACCPolicy,
    TransferBoundEvidence,
    replay_representation_aware_report,
    run_representation_aware_correction,
)
from .publication_manifest import (
    build_publication_manifest,
    verify_publication_manifest,
    write_publication_manifest,
)

__all__ = [
    "CandidateField",
    "CertificationPolicy",
    "CompatibleTransfer",
    "DualEvidence",
    "MaxwellLinearProblem",
    "MethodOutcome",
    "RACCPolicy",
    "TransferBoundEvidence",
    "apply_method",
    "build_fixture_campaign",
    "build_publication_manifest",
    "certify_candidate",
    "project_constraints",
    "replay_representation_aware_report",
    "run_representation_aware_correction",
    "solve_reference",
    "verify_publication_manifest",
    "write_publication_manifest",
    "run_experiment_campaign",
    "verify_experiment_report",
]


def __getattr__(name: str):
    if name in {"run_experiment_campaign", "verify_experiment_report"}:
        from . import pipeline

        return getattr(pipeline, name)
    raise AttributeError(name)
