"""Solver adapter contracts for MetaClaw simulation backends."""

from .base import (
    AdapterArtifact,
    AdapterAssessment,
    AdapterCapability,
    AdapterError,
    AdapterLoss,
    AdapterLossSeverity,
    AdapterTranslationResult,
    SimulationAdapter,
    assess_simir_against_capability,
)
from .sionna_adapter import SIONNA_CAPABILITY, SionnaRtAdapter

__all__ = [
    "AdapterArtifact",
    "AdapterAssessment",
    "AdapterCapability",
    "AdapterError",
    "AdapterLoss",
    "AdapterLossSeverity",
    "AdapterTranslationResult",
    "SimulationAdapter",
    "assess_simir_against_capability",
    "SIONNA_CAPABILITY",
    "SionnaRtAdapter",
]

# Convenience access to the canonical HFSS package ``metaclaw_hfss`` (Phase 1,
# structural evidence only). The names resolve on first use, so importing this
# package costs nothing extra and still works where ``metaclaw_hfss`` is not on
# the import path; they are deliberately left out of ``__all__``. ``HfssAdapter``
# is the ``metaclaw_hfss`` facade, not ``hfss_adapter_v2.HfssPyaedtAdapter``.
_METACLAW_HFSS_EXPORTS = (
    "AedtDocument",
    "HfssAdapter",
    "apply_text_repairs",
    "diagnose_project",
    "plan_repairs",
)


def __getattr__(name):
    if name in _METACLAW_HFSS_EXPORTS:
        import importlib

        try:
            module = importlib.import_module("metaclaw_hfss")
        except ImportError as exc:
            raise AttributeError(
                f"{__name__}.{name} needs the metaclaw_hfss package on the import path ({exc})"
            ) from exc
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
