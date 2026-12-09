"""Stable, side-effect-free API for deterministic TMM candidate evaluation.

This module deliberately exposes *evaluation*, not full-wave validation.  It
loads the existing reviewed configuration model, validates an explicit design
vector, and returns immutable one-dimensional transfer-matrix traces without
creating run directories or invoking the optimizer.
"""

from __future__ import annotations

from dataclasses import dataclass
from metaclaw_core.yaml_io import dumps, read_yaml, YamlError
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

try:  # Package import.
    from .config import OptimizationConfig
    from .scope import SUPPORTED_COMPLEX_TRACES
    from .tmm_engine import TMMOptimizer
except ImportError:  # Direct-script compatibility for historical callers.
    from config import OptimizationConfig
    from scope import SUPPORTED_COMPLEX_TRACES
    from tmm_engine import TMMOptimizer


EVALUATION_SCHEMA = "metaclaw.tmm-evaluation/1.0"
MAX_CONFIG_BYTES = 4 * 1024 * 1024
SCIENTIFIC_SCOPE = (
    "One-dimensional stratified, linear, homogeneous effective-medium "
    "transfer-matrix evaluation; not finite-pattern or 3-D full-wave validation."
)
TRACE_NAMES = SUPPORTED_COMPLEX_TRACES


@dataclass(frozen=True)
class TMMEvaluation:
    """Immutable TMM frequency sweep returned by :func:`evaluate_candidate`."""

    config_name: str
    candidate: tuple[float, ...]
    frequencies_hz: tuple[float, ...]
    s11: tuple[complex, ...]
    s21: tuple[complex, ...]
    s12: tuple[complex, ...]
    s22: tuple[complex, ...]

    @property
    def sample_count(self) -> int:
        return len(self.frequencies_hz)

    def trace(self, name: str) -> tuple[complex, ...]:
        """Return one trace by its conventional, case-insensitive name."""

        normalized = str(name).upper()
        if normalized not in TRACE_NAMES:
            raise KeyError(f"Unknown TMM trace {name!r}; expected one of {', '.join(TRACE_NAMES)}")
        return getattr(self, normalized.lower())

    def to_dict(self) -> dict[str, Any]:
        """Return a finite, versioned data representation of the evaluation."""

        traces: dict[str, dict[str, list[float]]] = {}
        for name in TRACE_NAMES:
            values = np.asarray(self.trace(name), dtype=complex)
            traces[name] = {
                "real": values.real.tolist(),
                "imag": values.imag.tolist(),
                "magnitude_db": (20.0 * np.log10(np.abs(values) + 1e-30)).tolist(),
                "phase_deg": np.degrees(np.angle(values)).tolist(),
            }
        return {
            "schema": EVALUATION_SCHEMA,
            "engine": "tmm",
            "execution_mode": "reduced_order_transfer_matrix",
            "scientific_scope": SCIENTIFIC_SCOPE,
            "config_name": self.config_name,
            "candidate": list(self.candidate),
            "sample_count": self.sample_count,
            "frequencies_hz": list(self.frequencies_hz),
            "traces": traces,
        }

    def to_json_dict(self) -> dict[str, Any]:
        """Compatibility name: returns plain data, never encoded JSON."""
        return self.to_dict()


ConfigSource = OptimizationConfig | Mapping[str, Any] | str | Path


def load_config(source: ConfigSource, *, max_bytes: int = MAX_CONFIG_BYTES) -> OptimizationConfig:
    """Load and defensively copy a validated TMM configuration.

    File inputs are bounded and must contain bounded UTF-8 YAML (legacy JSON flow is accepted).  Object inputs are
    round-tripped through the canonical schema so later caller mutation cannot
    alter the evaluation underway.
    """

    if isinstance(source, OptimizationConfig):
        return OptimizationConfig.from_dict(source.to_dict())
    if isinstance(source, Mapping):
        return OptimizationConfig.from_dict(dict(source))

    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 1:
        raise ValueError("max_bytes must be a positive integer")
    path = Path(source).expanduser().resolve()
    if not path.is_file():
        raise ValueError(f"TMM configuration is not a file: {path}")
    size = path.stat().st_size
    if size > max_bytes:
        raise ValueError(f"TMM configuration exceeds the {max_bytes}-byte limit: {path}")
    try:
        payload = read_yaml(path, max_bytes=max_bytes)
    except UnicodeDecodeError as exc:
        raise ValueError(f"TMM configuration must be UTF-8: {path}") from exc
    except YamlError as exc:
        raise ValueError(f"Invalid TMM configuration YAML at {path}: {exc}") from exc
    return OptimizationConfig.from_dict(payload)


def candidate_vector_size(config: ConfigSource) -> int:
    """Return the exact vector length required for a configured candidate."""

    loaded = load_config(config)
    optimized_layers = sum(not layer.is_fixed for layer in loaded.layers.layers)
    return 0 if optimized_layers == 0 else 2 * optimized_layers - 1


def _candidate_array(config: OptimizationConfig, candidate: Sequence[float] | None) -> np.ndarray:
    optimized_layers = sum(not layer.is_fixed for layer in config.layers.layers)
    expected = 0 if optimized_layers == 0 else 2 * optimized_layers - 1
    if candidate is None:
        if expected:
            raise ValueError(
                f"candidate is required for {optimized_layers} optimized layer(s); "
                f"expected {expected} finite value(s)"
            )
        values = np.array([], dtype=float)
    else:
        if isinstance(candidate, (str, bytes)):
            raise ValueError("candidate must be a sequence of finite numbers")
        try:
            values = np.asarray(tuple(candidate), dtype=float)
        except (TypeError, ValueError) as exc:
            raise ValueError("candidate must be a sequence of finite numbers") from exc
    if values.ndim != 1 or values.size != expected:
        raise ValueError(f"candidate must contain exactly {expected} value(s)")
    if not np.all(np.isfinite(values)):
        raise ValueError("candidate values must be finite")
    return values


def evaluate_candidate(
    config: ConfigSource,
    candidate: Sequence[float] | None = None,
) -> TMMEvaluation:
    """Evaluate one explicit candidate without optimizing or writing artifacts."""

    loaded = load_config(config)
    values = _candidate_array(loaded, candidate)
    optimizer = TMMOptimizer(loaded, output_folder="")
    if not optimizer._candidate_is_feasible(values):
        raise ValueError("candidate violates configured infill or thickness bounds")
    raw = optimizer.compute_s_parameters(values)

    frequencies = np.asarray(raw["frequencies"], dtype=float)
    if frequencies.ndim != 1 or frequencies.size == 0 or not np.all(np.isfinite(frequencies)):
        raise FloatingPointError("TMM evaluation returned an invalid frequency trace")
    converted: dict[str, tuple[complex, ...]] = {}
    for name in TRACE_NAMES:
        trace = np.asarray(raw[name], dtype=complex)
        if trace.shape != frequencies.shape or not np.all(np.isfinite(trace)):
            raise FloatingPointError(f"TMM evaluation returned an invalid {name} trace")
        converted[name] = tuple(complex(value) for value in trace)

    evaluation = TMMEvaluation(
        config_name=loaded.name,
        candidate=tuple(float(value) for value in values),
        frequencies_hz=tuple(float(value) for value in frequencies),
        s11=converted["S11"],
        s21=converted["S21"],
        s12=converted["S12"],
        s22=converted["S22"],
    )
    # Fail closed before handing finite data to owned callers.
    dumps(evaluation.to_dict())
    return evaluation
