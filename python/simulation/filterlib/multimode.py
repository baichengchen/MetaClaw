"""Dual-mode square-loop filters with fail-closed calibration evidence.

This module deliberately separates three fidelity levels:

``circuit_exact``
    S-parameters are evaluated directly from the explicit six-node coupling
    matrix (source, four modes, load).  They are exact for that circuit model.
``deterministic_fixture_only``
    Three split-frequency pairs exercise the calibration mathematics without
    claiming that a field solver ran.
``hash_bound_hfss_touchstone_unattested``
    Split peaks are re-extracted from hash-bound Touchstone files, but their
    solver provenance remains unattested.  The current public live routes are
    blocked until the canonical HFSS production evidence contract is added.

The initial square-loop layout is an EM-ready geometry proposal, not proof
that the circuit response has been realized.  Full-wave calibration and
validation remain mandatory before making geometry-level performance claims.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from hashlib import sha256
import importlib.metadata
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
from typing import Any, Callable, Iterable, Iterator, Mapping, Optional, Sequence

import numpy as np

from filterlib import realization, response, synthesis
from filterlib.artifact_io import ENCODING, artifact_identity, write_artifact
from filterlib.multimode_legacy import original_identity, validate_original


CALIBRATION_SCHEMA = "metaclaw.multimode-calibration/2.0"
NETWORK_SCHEMA = "metaclaw.multimode-network/2.0"
GEOMETRY_SCHEMA = "metaclaw.filter-geometry/1.0"
PINNED_PYAEDT_VERSION = "1.0.1"
PINNED_AEDT_VERSION = "2024.2"
PINNED_AEDT_EXE = Path(r"C:\Program Files\AnsysEM\v242\Win64\ansysedt.exe")
# No current calibration schema embeds/verifies the canonical external HFSS
# campaign evidence chain.  A caller-recomputed data self-hash is not an
# attestation, so production HFSS evidence admission is intentionally empty.
PRODUCTION_HFSS_EVIDENCE_SCOPES: frozenset[str] = frozenset()

MODE_LABELS = (
    "source",
    "loop_a_mode_x",
    "loop_a_mode_y",
    "loop_b_mode_x",
    "loop_b_mode_y",
    "load",
)


class MultimodeError(RuntimeError):
    """Base error for fail-closed multimode operations."""


class CalibrationError(MultimodeError):
    """Raised when calibration evidence or its fit is invalid."""


class LiveCalibrationRefused(MultimodeError):
    """Raised before AEDT launch when a live-calibration gate is not met."""


@dataclass(frozen=True)
class SplitPeakProbe:
    """One calibration point.

    ``source`` is either ``"deterministic_fixture"`` or ``"hfss"``.  HFSS
    records must name a real Touchstone artifact and its SHA-256 digest; their
    supplied peak frequencies are checked against peaks re-extracted from that
    artifact.
    """

    perturbation_mm: float
    f_low_hz: float
    f_high_hz: float
    source: str = "deterministic_fixture"
    touchstone_path: Optional[str] = None
    touchstone_sha256: Optional[str] = None
    solver_succeeded: bool = False


def _finite_positive(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite positive number")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite positive number") from exc
    if not math.isfinite(number) or number <= 0.0:
        raise ValueError(f"{name} must be a finite positive number")
    return number


def _finite_nonnegative(value: Any, name: str) -> float:
    if isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be a finite non-negative number")
    try:
        number = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} must be a finite non-negative number") from exc
    if not math.isfinite(number) or number < 0.0:
        raise ValueError(f"{name} must be a finite non-negative number")
    return number


def _file_sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def coupling_from_split_peaks(f_low_hz: float, f_high_hz: float) -> float:
    """Return modal coupling from two split resonances.

    The convention is ``k=(f_high**2-f_low**2)/(f_high**2+f_low**2)``.
    Frequencies must be supplied in ascending order so accidental peak swaps
    cannot silently pass.
    """

    f_low = _finite_positive(f_low_hz, "f_low_hz")
    f_high = _finite_positive(f_high_hz, "f_high_hz")
    if f_high <= f_low:
        raise ValueError("split peaks require f_high_hz > f_low_hz")
    return (f_high * f_high - f_low * f_low) / (
        f_high * f_high + f_low * f_low
    )


def split_peaks_for_coupling(f_center_hz: float, coupling: float) -> tuple[float, float]:
    """Inverse of :func:`coupling_from_split_peaks` for circuit fixtures.

    ``f_center_hz`` is the geometric mean of the returned frequencies.  This
    helper performs algebra only and must not be presented as solver evidence.
    """

    f_center = _finite_positive(f_center_hz, "f_center_hz")
    k = float(coupling)
    if not math.isfinite(k) or not (0.0 < k < 1.0):
        raise ValueError("coupling must be finite and in (0, 1)")
    ratio = math.sqrt((1.0 + k) / (1.0 - k))
    return f_center / math.sqrt(ratio), f_center * math.sqrt(ratio)


def find_split_peaks(
    f_hz: Sequence[float],
    s21_db: Sequence[float],
    *,
    prominence_db: float = 0.2,
) -> dict[str, Any]:
    """Deterministically locate two prominent |S21| split peaks.

    The two most prominent peaks are selected and then refined by a three-point
    parabola.  Failure to resolve exactly usable peaks raises instead of
    inventing a split.
    """

    from scipy.signal import find_peaks

    f = np.asarray(f_hz, dtype=float)
    s = np.asarray(s21_db, dtype=float)
    if f.ndim != 1 or s.ndim != 1 or f.size != s.size or f.size < 9:
        raise CalibrationError("split-peak extraction needs equal 1-D arrays with >= 9 points")
    if not np.all(np.isfinite(f)) or not np.all(np.isfinite(s)):
        raise CalibrationError("split-peak arrays must contain only finite values")
    if np.any(f <= 0.0) or np.any(np.diff(f) <= 0.0):
        raise CalibrationError("split-peak frequencies must be positive and strictly increasing")
    prominence = _finite_positive(prominence_db, "prominence_db")
    peaks, properties = find_peaks(s, prominence=prominence)
    if peaks.size < 2:
        raise CalibrationError(
            f"could not resolve two peaks at prominence >= {prominence:g} dB"
        )
    order = np.argsort(properties["prominences"])[::-1][:2]
    selected = np.sort(peaks[order])

    def refine(index: int) -> float:
        if index <= 0 or index >= f.size - 1:
            return float(f[index])
        y0, y1, y2 = (float(s[index - 1]), float(s[index]), float(s[index + 1]))
        denominator = y0 - 2.0 * y1 + y2
        if abs(denominator) < 1e-15:
            return float(f[index])
        delta = max(-0.5, min(0.5, 0.5 * (y0 - y2) / denominator))
        return float(f[index] + delta * (f[index + 1] - f[index]))

    f1, f2 = refine(int(selected[0])), refine(int(selected[1]))
    if f2 <= f1:
        raise CalibrationError("refined split peaks are not strictly ordered")
    return {
        "f_low_hz": f1,
        "f_high_hz": f2,
        "coupling": coupling_from_split_peaks(f1, f2),
        "prominence_db": [
            float(properties["prominences"][order[0]]),
            float(properties["prominences"][order[1]]),
        ],
        "candidate_peak_count": int(peaks.size),
        "algorithm": "two-most-prominent-with-three-point-parabolic-refinement",
    }


def _parse_touchstone_split(path: Path) -> dict[str, Any]:
    """Parse and re-extract a split from a 2-port Touchstone artifact."""

    # Imported lazily so ordinary circuit/geometry use has no parser side
    # effects and remains usable from the base Anaconda environment.
    from touchstone_utils import parse_touchstone

    try:
        artifact_bytes = path.read_bytes()
        artifact_text = artifact_bytes.decode("utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise CalibrationError(f"could not read Touchstone evidence as text: {path}") from exc
    # Parse the exact immutable byte snapshot that is hashed below; this avoids
    # a hash-then-reopen race against a changing path.
    parsed = parse_touchstone(artifact_text, is_content=True)
    if (
        parsed.get("n_ports") != 2
        or not parsed.get("parse_complete")
        or int(parsed.get("n_points", 0)) < 9
        or "S21_mag_db" not in parsed
    ):
        raise CalibrationError(f"Touchstone evidence is not a complete 2-port sweep: {path}")
    peak = find_split_peaks(parsed["freq_hz"], parsed["S21_mag_db"])
    peak["n_points"] = int(parsed["n_points"])
    peak["frequency_step_hz"] = float(
        np.median(np.diff(np.asarray(parsed["freq_hz"], dtype=float)))
    )
    peak["touchstone_sha256"] = sha256(artifact_bytes).hexdigest()
    return peak


def _coerce_probe(value: SplitPeakProbe | Mapping[str, Any]) -> SplitPeakProbe:
    if isinstance(value, SplitPeakProbe):
        return value
    if not isinstance(value, Mapping):
        raise CalibrationError("each calibration probe must be a mapping or SplitPeakProbe")
    raw_solver_succeeded = value.get("solver_succeeded", False)
    if not isinstance(raw_solver_succeeded, bool):
        raise CalibrationError("solver_succeeded must be a JSON boolean")
    try:
        return SplitPeakProbe(
            perturbation_mm=value["perturbation_mm"],
            f_low_hz=value["f_low_hz"],
            f_high_hz=value["f_high_hz"],
            source=value.get("source", "deterministic_fixture"),
            touchstone_path=value.get("touchstone_path"),
            touchstone_sha256=value.get("touchstone_sha256"),
            solver_succeeded=raw_solver_succeeded,
        )
    except KeyError as exc:
        raise CalibrationError(f"calibration probe is missing {exc.args[0]!r}") from exc


def _normalize_probe(value: SplitPeakProbe | Mapping[str, Any]) -> dict[str, Any]:
    probe = _coerce_probe(value)
    if not isinstance(probe.solver_succeeded, bool):
        raise CalibrationError("solver_succeeded must be a JSON boolean")
    perturbation = _finite_positive(probe.perturbation_mm, "perturbation_mm")
    source = str(probe.source)
    if source not in {"deterministic_fixture", "hfss"}:
        raise CalibrationError(
            "probe source must be 'deterministic_fixture' or 'hfss'"
        )

    f_low = _finite_positive(probe.f_low_hz, "f_low_hz")
    f_high = _finite_positive(probe.f_high_hz, "f_high_hz")
    if source == "deterministic_fixture":
        if probe.solver_succeeded:
            raise CalibrationError(
                "deterministic fixtures cannot claim solver_succeeded=true"
            )
        if probe.touchstone_path is not None or probe.touchstone_sha256 is not None:
            raise CalibrationError(
                "deterministic fixtures cannot carry fields that imply solver artifacts"
            )
        coupling = coupling_from_split_peaks(f_low, f_high)
        evidence = {
            "source": source,
            "solver_succeeded": False,
            "scientific_evidence": False,
            "limitation": "algebraic fixture; no field solver was run",
        }
    else:
        if not probe.solver_succeeded:
            raise CalibrationError("HFSS evidence requires solver_succeeded=true")
        if not probe.touchstone_path or not probe.touchstone_sha256:
            raise CalibrationError(
                "HFSS evidence requires touchstone_path and touchstone_sha256"
            )
        artifact = Path(probe.touchstone_path).expanduser().resolve()
        if not artifact.is_file() or artifact.suffix.lower() != ".s2p":
            raise CalibrationError(f"HFSS Touchstone artifact is missing: {artifact}")
        extracted = _parse_touchstone_split(artifact)
        actual_hash = extracted["touchstone_sha256"]
        if actual_hash.lower() != str(probe.touchstone_sha256).lower():
            raise CalibrationError(f"HFSS Touchstone hash mismatch: {artifact}")
        tolerance = max(1.0, 0.55 * extracted["frequency_step_hz"])
        if (
            abs(f_low - extracted["f_low_hz"]) > tolerance
            or abs(f_high - extracted["f_high_hz"]) > tolerance
        ):
            raise CalibrationError(
                "supplied HFSS split peaks do not match the hash-bound Touchstone sweep"
            )
        f_low = float(extracted["f_low_hz"])
        f_high = float(extracted["f_high_hz"])
        coupling = float(extracted["coupling"])
        evidence = {
            "source": source,
            "solver_succeeded": True,
            "solver_claimed": True,
            "scientific_evidence": False,
            "attestation": "hash-bound Touchstone content only; production provenance unavailable",
            "touchstone_path": str(artifact),
            "touchstone_sha256": actual_hash,
            "touchstone_points": int(extracted["n_points"]),
            "peak_algorithm": extracted["algorithm"],
        }
    return {
        "perturbation_mm": perturbation,
        "f_low_hz": f_low,
        "f_high_hz": f_high,
        "coupling": coupling,
        "evidence": evidence,
    }


def fit_corner_perturbation_calibration(
    probes: Sequence[SplitPeakProbe | Mapping[str, Any]],
    loop_side_mm: float,
    *,
    min_r2: float = 0.98,
    max_relative_error: float = 0.08,
    strict: bool = True,
) -> dict[str, Any]:
    """Fit ``k = normalized_slope * perturbation / loop_side`` to 3 probes.

    A through-origin fit encodes the degeneracy of an unperturbed symmetric
    square loop.  The three probe couplings must themselves be strictly
    increasing.  The returned validation block remains available when
    ``strict=False``; prediction APIs still refuse an invalid fit by default.
    """

    if len(probes) != 3:
        raise CalibrationError(f"corner calibration requires exactly 3 probes, got {len(probes)}")
    side = _finite_positive(loop_side_mm, "loop_side_mm")
    min_r2 = float(min_r2)
    max_relative_error = float(max_relative_error)
    if not (0.0 <= min_r2 <= 1.0):
        raise ValueError("min_r2 must be in [0, 1]")
    if not (0.0 <= max_relative_error < 1.0):
        raise ValueError("max_relative_error must be in [0, 1)")

    points = sorted((_normalize_probe(p) for p in probes), key=lambda p: p["perturbation_mm"])
    sources = {p["evidence"]["source"] for p in points}
    if len(sources) != 1:
        raise CalibrationError("fixture and HFSS probe evidence cannot be mixed in one fit")
    perturbations = np.asarray([p["perturbation_mm"] for p in points], dtype=float)
    couplings = np.asarray([p["coupling"] for p in points], dtype=float)
    if np.any(np.diff(perturbations) <= 0.0):
        raise CalibrationError("probe perturbation sizes must be distinct")
    if np.any(np.diff(couplings) <= 0.0):
        raise CalibrationError("measured coupling must increase with perturbation size")
    x = perturbations / side
    denominator = float(x @ x)
    if denominator <= 0.0:
        raise CalibrationError("calibration probes do not span a usable perturbation range")
    normalized_slope = float((x @ couplings) / denominator)
    fitted = normalized_slope * x
    residual = couplings - fitted
    ss_res = float(residual @ residual)
    ss_tot = float(np.sum((couplings - np.mean(couplings)) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0.0 else float("-inf")
    relative = np.abs(residual) / couplings
    max_rel = float(np.max(relative))
    monotonic_fit = bool(normalized_slope > 0.0 and np.all(np.diff(fitted) > 0.0))
    passed = bool(
        math.isfinite(normalized_slope)
        and monotonic_fit
        and r2 >= min_r2
        and max_rel <= max_relative_error
    )
    source = next(iter(sources))
    # A caller-provided Touchstone file can be content/hash verified, but this
    # pure fit function cannot attest how it was produced.  The currently
    # blocked compatibility code below does not promote it either.
    evidence_scope = (
        "hash_bound_hfss_touchstone_unattested"
        if source == "hfss"
        else "deterministic_fixture_only"
    )
    result: dict[str, Any] = {
        "schema": CALIBRATION_SCHEMA,
        "encoding": ENCODING,
        "model": "k = normalized_slope * perturbation_mm / loop_side_mm",
        "loop_side_mm": side,
        "normalized_slope": normalized_slope,
        "slope_per_mm": normalized_slope / side,
        "valid_range_mm": [float(perturbations[0]), float(perturbations[-1])],
        "points": [
            {
                **point,
                "k_fit": float(fit),
                "residual": float(err),
                "relative_error": float(rel),
            }
            for point, fit, err, rel in zip(points, fitted, residual, relative)
        ],
        "validation": {
            "passed": passed,
            "r2": float(r2),
            "min_r2": min_r2,
            "max_relative_error": max_rel,
            "max_relative_error_limit": max_relative_error,
            "strictly_increasing_measurements": True,
            "monotonic_fit": monotonic_fit,
        },
        "evidence": {
            "scope": evidence_scope,
            "scientific_evidence": False,
            "solver_claimed": source == "hfss",
            "probe_count": 3,
            "all_artifacts_hash_verified": source == "hfss",
        },
        "fidelity": {
            "fit": "three-point empirical linear-through-origin map",
            "interpolation": "valid only inside valid_range_mm",
            "extrapolation": "disabled by default",
            "geometry_performance": "requires independent full-wave validation",
        },
    }
    result["calibration_sha256"] = artifact_identity(result)
    if strict and not passed:
        raise CalibrationError(
            f"corner calibration failed validation (r2={r2:.6g}, max_relative_error={max_rel:.6g})"
        )
    return result


def _validate_calibration_object(calibration: Mapping[str, Any]) -> None:
    if calibration.get("schema") == "metaclaw.multimode-calibration/1.0":
        try:
            validate_original(calibration, "calibration_sha256")
        except ValueError as exc:
            raise CalibrationError(str(exc)) from exc
        if not calibration.get("validation", {}).get("passed"):
            raise CalibrationError("calibration has not passed validation")
        return
    if calibration.get("schema") != CALIBRATION_SCHEMA or calibration.get("encoding") != ENCODING:
        raise CalibrationError("unsupported multimode calibration schema")
    if not calibration.get("validation", {}).get("passed"):
        raise CalibrationError("calibration has not passed validation")
    expected = calibration.get("calibration_sha256")
    if not isinstance(expected, str):
        raise CalibrationError("calibration is missing calibration_sha256")
    unhashed = dict(calibration)
    unhashed.pop("calibration_sha256", None)
    if artifact_identity(unhashed) != expected:
        raise CalibrationError("calibration content does not match calibration_sha256")


def predict_modal_coupling(
    calibration: Mapping[str, Any],
    perturbation_mm: float,
    *,
    allow_extrapolation: bool = False,
    require_hfss_evidence: bool = False,
) -> float:
    """Evaluate a validated calibration, refusing extrapolation by default."""

    _validate_calibration_object(calibration)
    perturbation = _finite_positive(perturbation_mm, "perturbation_mm")
    low, high = (float(v) for v in calibration["valid_range_mm"])
    if not allow_extrapolation and not (low <= perturbation <= high):
        raise CalibrationError(
            f"perturbation {perturbation:g} mm is outside calibrated range [{low:g}, {high:g}] mm"
        )
    if require_hfss_evidence:
        scope = calibration["evidence"].get("scope")
        if scope not in PRODUCTION_HFSS_EVIDENCE_SCOPES:
            raise CalibrationError(
                "production HFSS calibration evidence is unavailable in this revision; "
                "self-declared scopes and self-hashes are not attestations"
            )
    return float(calibration["slope_per_mm"]) * perturbation


def perturbation_for_modal_coupling(
    calibration: Mapping[str, Any],
    coupling: float,
    *,
    allow_extrapolation: bool = False,
    require_hfss_evidence: bool = False,
) -> float:
    """Invert a validated calibration, refusing extrapolation by default."""

    _validate_calibration_object(calibration)
    k = float(coupling)
    if not math.isfinite(k) or not (0.0 < k < 1.0):
        raise ValueError("coupling must be finite and in (0, 1)")
    perturbation = k / float(calibration["slope_per_mm"])
    # Reuse the range and evidence gates, while avoiding any ambiguity from a
    # second numerical inversion.
    predict_modal_coupling(
        calibration,
        perturbation,
        allow_extrapolation=allow_extrapolation,
        require_hfss_evidence=require_hfss_evidence,
    )
    return perturbation


def _validate_four_pole_spec(spec: Any) -> None:
    if int(getattr(spec, "order", -1)) != 4:
        raise ValueError("dual-mode square-loop model requires spec.order == 4")
    if list(getattr(spec, "tx_zeros", [])):
        raise ValueError(
            "this two-loop four-mode chain supports the all-pole prototype only; "
            "finite transmission-zero topology has not been physically mapped"
        )
    if str(getattr(spec, "topology", "")) != "folded":
        raise ValueError("dual-mode square-loop model requires spec.topology == 'folded'")
    if str(getattr(spec, "technology", "")) != "microstrip_dual_mode_square_loop":
        raise ValueError(
            "dual-mode square-loop model requires "
            "spec.technology == 'microstrip_dual_mode_square_loop'"
        )
    _finite_positive(getattr(spec, "f0_hz", None), "spec.f0_hz")
    _finite_positive(getattr(spec, "bw_hz", None), "spec.bw_hz")
    _finite_positive(getattr(spec, "return_loss_db", None), "spec.return_loss_db")
    _finite_positive(getattr(spec, "z0", None), "spec.z0")
    if float(spec.bw_hz) >= float(spec.f0_hz):
        raise ValueError("spec.bw_hz must be less than spec.f0_hz")


def dual_mode_coupling_matrix(
    spec: Any,
    *,
    loop_modal_couplings: Optional[Sequence[float]] = None,
) -> np.ndarray:
    """Return the explicit 6x6 source/four-mode/load coupling matrix.

    The four resonator nodes are grouped as two physical dual-mode loops:
    ``(1,2)`` and ``(3,4)``.  When physical modal couplings are supplied they
    replace prototype ``M12`` and ``M34`` through ``M=k/FBW``; every other
    coupling remains the synthesized 4-pole all-pole value.
    """

    _validate_four_pole_spec(spec)
    _, matrix = synthesis.coupling_matrix(spec)
    matrix = np.asarray(matrix, dtype=float).copy()
    if matrix.shape != (6, 6) or not np.allclose(matrix, matrix.T, atol=1e-12):
        raise MultimodeError("synthesized four-pole matrix is not a real symmetric 6x6 matrix")
    # The synthesis rotations can leave opposite entries different by a few
    # ulps.  Store one explicitly symmetric circuit matrix so serialization,
    # hashing, and mode-edge auditing have an unambiguous value.
    matrix = 0.5 * (matrix + matrix.T)
    matrix[np.abs(matrix) < 1e-12] = 0.0
    allowed = np.zeros((6, 6), dtype=bool)
    np.fill_diagonal(allowed, True)
    for i in range(5):
        allowed[i, i + 1] = allowed[i + 1, i] = True
    if np.max(np.abs(matrix[~allowed]), initial=0.0) > 1e-8:
        raise MultimodeError(
            "synthesized prototype is not the explicit four-mode chain required by this model"
        )
    if loop_modal_couplings is not None:
        if len(loop_modal_couplings) != 2:
            raise ValueError("loop_modal_couplings must contain [k_loop_a, k_loop_b]")
        fbw = float(spec.bw_hz) / float(spec.f0_hz)
        values = []
        for index, value in enumerate(loop_modal_couplings):
            k = float(value)
            if not math.isfinite(k) or not (0.0 < k < 1.0):
                raise ValueError(f"loop_modal_couplings[{index}] must be in (0, 1)")
            values.append(k / fbw)
        matrix[1, 2] = matrix[2, 1] = values[0]
        matrix[3, 4] = matrix[4, 3] = values[1]
    return matrix


def four_mode_network(
    spec: Any,
    *,
    calibration: Optional[Mapping[str, Any]] = None,
    perturbations_mm: Optional[Sequence[float]] = None,
    require_hfss_calibration: bool = False,
) -> dict[str, Any]:
    """Build the named four-mode network and its honest fidelity metadata."""

    _validate_four_pole_spec(spec)
    if (calibration is None) != (perturbations_mm is None):
        raise ValueError("calibration and perturbations_mm must be supplied together")
    loop_k: Optional[list[float]] = None
    calibration_ref: Optional[dict[str, Any]] = None
    if calibration is not None:
        if len(perturbations_mm or ()) != 2:
            raise ValueError("perturbations_mm must contain one value per physical loop")
        expected_loop_side = _square_loop_dimensions(spec)["outer_side_mm"]
        calibrated_loop_side = float(calibration.get("loop_side_mm", float("nan")))
        if not math.isclose(
            calibrated_loop_side,
            expected_loop_side,
            rel_tol=1e-9,
            abs_tol=1e-9,
        ):
            raise CalibrationError(
                "calibration loop_side_mm does not match this specification's square-loop size"
            )
        loop_k = [
            predict_modal_coupling(
                calibration,
                value,
                require_hfss_evidence=require_hfss_calibration,
            )
            for value in (perturbations_mm or ())
        ]
        calibration_ref = {
            "calibration_sha256": calibration["calibration_sha256"],
            "schema": calibration["schema"],
            "encoding": calibration.get("encoding", "legacy-json-v1"),
            "evidence_scope": calibration["evidence"]["scope"],
            "perturbations_mm": [float(v) for v in perturbations_mm or ()],
        }
    matrix = dual_mode_coupling_matrix(spec, loop_modal_couplings=loop_k)
    fbw = float(spec.bw_hz) / float(spec.f0_hz)
    physical = {
        "loop_a_modal_k": float(fbw * matrix[1, 2]),
        "inter_loop_k": float(fbw * matrix[2, 3]),
        "loop_b_modal_k": float(fbw * matrix[3, 4]),
    }
    network = {
        "schema": NETWORK_SCHEMA,
        "encoding": ENCODING,
        "spec_binding_sha256": artifact_identity(_spec_binding(spec)),
        "matrix_convention": "source, four resonant modes, load; normalized low-pass couplings",
        "mode_labels": list(MODE_LABELS),
        "physical_resonators": {
            "loop_a": ["loop_a_mode_x", "loop_a_mode_y"],
            "loop_b": ["loop_b_mode_x", "loop_b_mode_y"],
        },
        "coupling_matrix": matrix.tolist(),
        "physical_couplings": physical,
        "calibration": calibration_ref,
        "fidelity": {
            "circuit_response": "exact for the explicit coupling matrix",
            "physical_mapping": (
                "three-point corner calibration applied"
                if calibration is not None
                else "prototype targets only; corner size not calibrated"
            ),
            "full_wave_validation": False,
            "geometry_performance_claim": False,
        },
    }
    network["network_sha256"] = artifact_identity(network)
    return network


def _validate_network_object(network: Mapping[str, Any]) -> None:
    if network.get("schema") == "metaclaw.multimode-network/1.0":
        validate_original(network, "network_sha256")
        return
    if network.get("schema") != NETWORK_SCHEMA or network.get("encoding") != ENCODING:
        raise ValueError("network must use the multimode network schema")
    expected = network.get("network_sha256")
    if not isinstance(expected, str):
        raise ValueError("network is missing network_sha256")
    unhashed = dict(network)
    unhashed.pop("network_sha256", None)
    if artifact_identity(unhashed) != expected:
        raise ValueError("network content does not match network_sha256")


def _spec_binding(spec: Any) -> dict[str, Any]:
    """Canonical subset that binds a network/geometry to its design inputs."""

    return {
        "f0_hz": float(spec.f0_hz),
        "bw_hz": float(spec.bw_hz),
        "order": int(spec.order),
        "return_loss_db": float(spec.return_loss_db),
        "tx_zeros": [float(value) for value in spec.tx_zeros],
        "topology": str(spec.topology),
        "technology": str(spec.technology),
        "z0": float(spec.z0),
        "substrate": _substrate_for_spec(spec),
    }


def multimode_sparameters(
    coupling_matrix: Sequence[Sequence[float]],
    f_hz: Sequence[float],
    f0_hz: float,
    bw_hz: float,
    *,
    qu: Optional[float] = None,
) -> dict[str, np.ndarray]:
    """Circuit-exact S-parameters for an explicit four-mode matrix."""

    matrix = np.asarray(coupling_matrix, dtype=float)
    if matrix.shape != (6, 6):
        raise ValueError("four-mode coupling_matrix must have shape (6, 6)")
    if not np.all(np.isfinite(matrix)) or not np.allclose(matrix, matrix.T, atol=1e-12):
        raise ValueError("four-mode coupling_matrix must be finite and symmetric")
    frequencies = np.asarray(f_hz, dtype=float)
    f0 = _finite_positive(f0_hz, "f0_hz")
    bandwidth = _finite_positive(bw_hz, "bw_hz")
    if bandwidth >= f0:
        raise ValueError("bw_hz must be less than f0_hz")
    if qu is not None:
        _finite_positive(qu, "qu")
    result = response.cm_sparams_bandpass(
        matrix,
        frequencies,
        f0,
        bandwidth,
        qu=qu,
    )
    result["evidence_scope"] = "circuit_exact"
    result["full_wave_validated"] = False
    return result


def _rect(shape_id: str, x0: float, y0: float, x1: float, y1: float) -> dict[str, Any]:
    if not (x1 > x0 and y1 > y0):
        raise ValueError(f"rectangle {shape_id!r} has non-positive dimensions")
    # Bottom-left -> bottom-right -> top-right -> top-left is CCW.
    return {
        "id": shape_id,
        "type": "polygon",
        "layer": "top",
        "points_mm": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
    }


def _square_loop_shapes(
    prefix: str,
    x0: float,
    y0: float,
    outer_side: float,
    trace_width: float,
    perturbation_mm: float,
    corner: str,
) -> list[dict[str, Any]]:
    x1, y1 = x0 + outer_side, y0 + outer_side
    w = trace_width
    shapes = [
        _rect(f"{prefix}_bottom", x0, y0, x1, y0 + w),
        _rect(f"{prefix}_right", x1 - w, y0 + w, x1, y1 - w),
        _rect(f"{prefix}_top", x0, y1 - w, x1, y1),
        _rect(f"{prefix}_left", x0, y0 + w, x0 + w, y1 - w),
    ]
    p = _finite_nonnegative(perturbation_mm, "perturbation_mm")
    inner_side = outer_side - 2.0 * w
    if inner_side <= 0.0:
        raise ValueError("trace width leaves no square-loop interior")
    if p > 0.45 * inner_side:
        raise ValueError("corner perturbation is too large for the square-loop interior")
    if p > 0.0:
        inner_left, inner_bottom = x0 + w, y0 + w
        inner_right, inner_top = x1 - w, y1 - w
        if corner == "ne":
            bounds = (inner_right - p, inner_top - p, inner_right, inner_top)
        elif corner == "sw":
            bounds = (inner_left, inner_bottom, inner_left + p, inner_bottom + p)
        else:
            raise ValueError("corner must be 'ne' or 'sw'")
        shapes.append(_rect(f"{prefix}_corner_perturbation", *bounds))
    return shapes


def _substrate_for_spec(spec: Any) -> dict[str, Any]:
    substrate = dict(getattr(spec, "substrate", None) or realization.DEFAULT_SUBSTRATE)
    required = ("er", "h_mm", "tand", "metal_thickness_um")
    for key in required:
        if key not in substrate:
            raise ValueError(f"substrate is missing {key!r}")
    substrate.setdefault("name", "custom_dielectric")
    er = _finite_positive(substrate["er"], "substrate.er")
    if er <= 1.0:
        raise ValueError("substrate.er must be greater than 1")
    substrate["er"] = er
    substrate["h_mm"] = _finite_positive(substrate["h_mm"], "substrate.h_mm")
    substrate["tand"] = _finite_nonnegative(substrate["tand"], "substrate.tand")
    substrate["metal_thickness_um"] = _finite_positive(
        substrate["metal_thickness_um"], "substrate.metal_thickness_um"
    )
    substrate["name"] = str(substrate["name"])
    return substrate


def _square_loop_dimensions(spec: Any) -> dict[str, float]:
    substrate = _substrate_for_spec(spec)
    er = _finite_positive(substrate["er"], "substrate.er")
    h = _finite_positive(substrate["h_mm"], "substrate.h_mm")
    z0 = _finite_positive(getattr(spec, "z0", 50.0), "spec.z0")
    width = float(realization.microstrip_synth_width(z0, er, h))
    wavelength = float(realization.guided_wavelength_mm(spec.f0_hz, width, er, h))
    # The initial dual-mode ring estimate uses one guided wavelength around
    # the mean perimeter.  It is intentionally identified as a first-pass
    # estimate because bends, corner loading, and coupling detune it.
    mean_side = wavelength / 4.0
    outer_side = mean_side + width
    return {
        "trace_width_mm": width,
        "guided_wavelength_mm": wavelength,
        "mean_side_mm": mean_side,
        "outer_side_mm": outer_side,
    }


def dual_mode_square_loop_geometry(
    spec: Any,
    network: Mapping[str, Any],
    perturbations_mm: Sequence[float],
    *,
    inter_loop_gap_mm: Optional[float] = None,
) -> dict[str, Any]:
    """Create two physical square loops representing the four circuit modes."""

    _validate_four_pole_spec(spec)
    _validate_network_object(network)
    identity = original_identity if network.get("schema") == "metaclaw.multimode-network/1.0" else artifact_identity
    if network.get("spec_binding_sha256") != identity(_spec_binding(spec)):
        raise ValueError("network was built from a different filter specification")
    if len(perturbations_mm) != 2:
        raise ValueError("perturbations_mm must contain one value per physical loop")
    perturbations = [
        _finite_nonnegative(value, f"perturbations_mm[{index}]")
        for index, value in enumerate(perturbations_mm)
    ]
    calibration_ref = network.get("calibration")
    if calibration_ref is not None:
        bound_perturbations = calibration_ref.get("perturbations_mm")
        if (
            not isinstance(bound_perturbations, list)
            or len(bound_perturbations) != 2
            or not np.allclose(
                np.asarray(perturbations, dtype=float),
                np.asarray(bound_perturbations, dtype=float),
                rtol=0.0,
                atol=1e-12,
            )
        ):
            raise CalibrationError(
                "geometry perturbations do not match the calibration-bound network"
            )
    dimensions = _square_loop_dimensions(spec)
    outer = dimensions["outer_side_mm"]
    trace = dimensions["trace_width_mm"]
    substrate = _substrate_for_spec(spec)
    if inter_loop_gap_mm is None:
        k_inter = float(network["physical_couplings"]["inter_loop_k"])
        try:
            inter_loop_gap_mm = float(
                realization.gap_for_coupling(k_inter, "magnetic", substrate)
            )
            gap_basis = "filterlib empirical magnetic-coupling inverse"
        except Exception as exc:
            raise MultimodeError(
                "could not map the inter-loop coupling to a finite geometry gap"
            ) from exc
    else:
        gap_basis = "caller supplied"
    gap = _finite_positive(inter_loop_gap_mm, "inter_loop_gap_mm")
    margin = max(4.0, 4.0 * float(substrate["h_mm"]), 2.0 * trace)
    board_w = 2.0 * margin + 2.0 * outer + gap
    board_l = 2.0 * margin + outer
    y0 = margin
    x_a = margin
    x_b = margin + outer + gap
    feed_y = y0 + outer / 2.0
    shapes: list[dict[str, Any]] = []
    shapes.extend(
        _square_loop_shapes("loop_a", x_a, y0, outer, trace, perturbations[0], "ne")
    )
    shapes.extend(
        _square_loop_shapes("loop_b", x_b, y0, outer, trace, perturbations[1], "sw")
    )
    half_feed = trace / 2.0
    shapes.append(_rect("feed_in", 0.0, feed_y - half_feed, x_a, feed_y + half_feed))
    shapes.append(
        _rect("feed_out", x_b + outer, feed_y - half_feed, board_w, feed_y + half_feed)
    )
    return {
        "schema": GEOMETRY_SCHEMA,
        "units": "mm",
        "substrate": substrate,
        "board": {"w_mm": board_w, "l_mm": board_l},
        "shapes": shapes,
        "ports": [
            {"id": "P1", "edge": "west", "x_mm": 0.0, "y_mm": feed_y, "width_mm": trace},
            {"id": "P2", "edge": "east", "x_mm": board_w, "y_mm": feed_y, "width_mm": trace},
        ],
        "meta": {
            "f0_hz": float(spec.f0_hz),
            "bw_hz": float(spec.bw_hz),
            "technology": "microstrip_dual_mode_square_loop",
            "physical_resonator_count": 2,
            "resonant_mode_count": 4,
            "mode_map": network["physical_resonators"],
            "spec_binding_sha256": network["spec_binding_sha256"],
            "network_sha256": network["network_sha256"],
            "calibration_sha256": (
                calibration_ref.get("calibration_sha256")
                if calibration_ref is not None
                else None
            ),
            "perturbations_mm": perturbations,
            "inter_loop_gap_mm": gap,
            "inter_loop_gap_basis": gap_basis,
            "dimensions": dimensions,
            "notes": "Initial two-loop dual-mode geometry; corner tabs break modal degeneracy.",
            "fidelity": {
                "geometry_level": "first-pass analytical sizing",
                "corner_coupling": (
                    network.get("calibration", {}).get("evidence_scope")
                    if network.get("calibration")
                    else "uncalibrated"
                ),
                "feed_external_q": "not calibrated",
                "bend_and_open_environment_detuning": "not corrected",
                "hfss_validated": False,
                "performance_claim": False,
            },
        },
    }


def single_loop_calibration_probe_geometry(
    spec: Any,
    perturbation_mm: float,
) -> dict[str, Any]:
    """Create the isolated two-port square-loop probe used for split extraction."""

    _validate_four_pole_spec(spec)
    dimensions = _square_loop_dimensions(spec)
    outer = dimensions["outer_side_mm"]
    trace = dimensions["trace_width_mm"]
    substrate = _substrate_for_spec(spec)
    perturbation = _finite_positive(perturbation_mm, "perturbation_mm")
    margin = max(5.0, 5.0 * float(substrate["h_mm"]), 2.5 * trace)
    board_w = 2.0 * margin + outer
    board_l = 2.0 * margin + outer
    x0 = y0 = margin
    feed_y = y0 + outer / 2.0
    shapes = _square_loop_shapes("probe_loop", x0, y0, outer, trace, perturbation, "ne")
    shapes.extend(
        [
            _rect("probe_feed_in", 0.0, feed_y - trace / 2.0, x0, feed_y + trace / 2.0),
            _rect(
                "probe_feed_out",
                x0 + outer,
                feed_y - trace / 2.0,
                board_w,
                feed_y + trace / 2.0,
            ),
        ]
    )
    return {
        "schema": GEOMETRY_SCHEMA,
        "units": "mm",
        "substrate": substrate,
        "board": {"w_mm": board_w, "l_mm": board_l},
        "shapes": shapes,
        "ports": [
            {"id": "P1", "edge": "west", "x_mm": 0.0, "y_mm": feed_y, "width_mm": trace},
            {"id": "P2", "edge": "east", "x_mm": board_w, "y_mm": feed_y, "width_mm": trace},
        ],
        "meta": {
            "f0_hz": float(spec.f0_hz),
            "bw_hz": float(spec.bw_hz),
            "technology": "microstrip_dual_mode_square_loop_probe",
            "calibration_probe": True,
            "perturbation_mm": perturbation,
            "dimensions": dimensions,
            "notes": "Isolated split-mode probe; not the two-resonator filter layout.",
            "fidelity": {
                "solver_status": "not_run",
                "performance_claim": False,
            },
        },
    }


def _aedt_process_inventory() -> tuple[list[int], Optional[str]]:
    if os.name != "nt":
        return [], None
    try:
        completed = subprocess.run(
            ["tasklist", "/FI", "IMAGENAME eq ansysedt.exe", "/FO", "CSV", "/NH"],
            check=False,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError) as exc:
        return [], f"could not inventory ansysedt processes: {exc}"
    if completed.returncode != 0:
        return [], (
            "tasklist process inventory failed with exit code "
            f"{completed.returncode}: {completed.stderr.strip()}"
        )
    pids: list[int] = []
    for line in completed.stdout.splitlines():
        if "ansysedt.exe" not in line.lower():
            continue
        fields = [field.strip().strip('"') for field in line.split(",")]
        if len(fields) >= 2:
            try:
                pids.append(int(fields[1]))
            except ValueError:
                continue
    return sorted(set(pids)), None


def preflight_live_hfss_calibration(
    probe_sizes_mm: Sequence[float],
    *,
    allow_launch: bool = False,
    coordination_confirmed: bool = False,
    require_idle_desktop: bool = True,
) -> dict[str, Any]:
    """Read-only live-route preflight; it never imports or launches PyAEDT."""

    sizes: list[float] = []
    input_errors: list[str] = []
    try:
        sizes = [_finite_positive(value, "probe size") for value in probe_sizes_mm]
        if len(sizes) != 3:
            input_errors.append(f"exactly 3 probe sizes are required, got {len(sizes)}")
        if len(set(sizes)) != len(sizes):
            input_errors.append("probe sizes must be distinct")
    except ValueError as exc:
        input_errors.append(str(exc))
    try:
        pyaedt_version = importlib.metadata.version("pyaedt")
    except importlib.metadata.PackageNotFoundError:
        pyaedt_version = None
    active_pids, process_inventory_error = _aedt_process_inventory()
    checks = {
        "windows": platform.system() == "Windows",
        "pyaedt_version_exact": pyaedt_version == PINNED_PYAEDT_VERSION,
        "aedt_2024r2_executable_exists": PINNED_AEDT_EXE.is_file(),
        "three_distinct_probe_sizes": not input_errors,
        "process_inventory_complete": process_inventory_error is None,
        "desktop_idle": not active_pids if require_idle_desktop else True,
        "launch_authorized": bool(allow_launch),
        "coordination_confirmed": bool(coordination_confirmed),
        # The direct filter-geometry helper has no canonical SimIR/bound-runner
        # execution path and cannot yet satisfy the HFSS skill's license,
        # checkpoint, convergence, readback, and lifecycle evidence contract.
        # Static PyAEDT API compatibility is not launch authorization.
        "production_evidence_contract_ready": False,
    }
    runtime_ready = all(
        checks[key]
        for key in (
            "windows",
            "pyaedt_version_exact",
            "aedt_2024r2_executable_exists",
            "three_distinct_probe_sizes",
            "process_inventory_complete",
            "desktop_idle",
        )
    )
    can_launch = (
        runtime_ready
        and checks["launch_authorized"]
        and checks["coordination_confirmed"]
        and checks["production_evidence_contract_ready"]
    )
    blockers = list(input_errors)
    if not checks["windows"]:
        blockers.append("live HFSS calibration requires Windows")
    if not checks["pyaedt_version_exact"]:
        blockers.append(
            f"requires pyaedt=={PINNED_PYAEDT_VERSION}; current={pyaedt_version!r}"
        )
    if not checks["aedt_2024r2_executable_exists"]:
        blockers.append(f"AEDT executable is missing: {PINNED_AEDT_EXE}")
    if require_idle_desktop and active_pids:
        blockers.append(f"existing ansysedt processes detected: {active_pids}")
    if process_inventory_error:
        blockers.append(process_inventory_error)
    if not checks["launch_authorized"]:
        blockers.append("allow_launch is false")
    if not checks["coordination_confirmed"]:
        blockers.append("coordination_confirmed is false")
    if not checks["production_evidence_contract_ready"]:
        blockers.append(
            "live route is not admitted: the existing direct geometry lowerer lacks the "
            "bound-input, fresh v242 dual-license, result-path, pre-solve checkpoint, "
            "semantic readback, convergence/message, and owned-release evidence gates"
        )
    return {
        "route": "pyaedt-single-owned-desktop-three-probe-campaign",
        "pyaedt_version": pyaedt_version,
        "aedt_version": PINNED_AEDT_VERSION,
        "probe_sizes_mm": sorted(sizes),
        "active_aedt_process_ids": active_pids,
        "process_inventory_error": process_inventory_error,
        "require_idle_desktop": bool(require_idle_desktop),
        "checks": checks,
        "runtime_ready": runtime_ready,
        "can_launch": can_launch,
        "blockers": blockers,
        "session_reuse": {
            "static_api_compatible": pyaedt_version == PINNED_PYAEDT_VERSION,
            "mechanism": "one Desktop(new_desktop=True), three Hfss apps bound to its gRPC port/process",
            "inspected_hfss_constructor_arguments": ["port", "aedt_process_id"],
            "verified_live_in_this_artifact": False,
            "production_admitted": False,
            "basis": "PyAEDT 1.0.1 signatures were inspected without launching AEDT",
        },
        "compatibility_fallback": {
            "mode": "sequential per-launch",
            "automatic": False,
            "requires_explicit_opt_in": True,
            "limitation": "does not reuse one AEDT session and is not equivalent evidence",
        },
    }


def run_three_probe_campaign(
    probe_sizes_mm: Sequence[float],
    *,
    session_factory: Callable[[], Any],
    probe_solver: Callable[[Any, float, int], Mapping[str, Any]],
    loop_side_mm: float,
    min_r2: float = 0.98,
    max_relative_error: float = 0.08,
) -> dict[str, Any]:
    """Run exactly three probes through one injected session context.

    This orchestration seam makes session-reuse behavior testable without
    launching AEDT.  Its output is intentionally *unattested*: hash-bound
    Touchstone files alone do not prove that HFSS produced them.  No current
    runner promotes this output; a future canonical bound runner must establish
    the complete production evidence contract first.
    """

    sizes = sorted(_finite_positive(v, "probe size") for v in probe_sizes_mm)
    if len(sizes) != 3 or len(set(sizes)) != 3:
        raise CalibrationError("campaign requires exactly three distinct probe sizes")
    records: list[SplitPeakProbe] = []
    probe_artifacts: list[dict[str, Any]] = []
    session_identity: Optional[int] = None
    with session_factory() as session:
        session_identity = id(session)
        try:
            owned_process_id = int(session.aedt_process_id)
        except (AttributeError, TypeError, ValueError):
            owned_process_id = None
        for index, size in enumerate(sizes):
            solved = probe_solver(session, size, index)
            if (
                not isinstance(solved, Mapping)
                or solved.get("solver_succeeded") is not True
            ):
                raise CalibrationError(f"probe {index} did not return solver_succeeded=true")
            if id(session) != session_identity:
                raise CalibrationError("probe solver replaced the owned campaign session")
            artifact = Path(str(solved.get("touchstone_path", ""))).expanduser().resolve()
            if not artifact.is_file():
                raise CalibrationError(f"probe {index} Touchstone artifact is missing")
            extracted = _parse_touchstone_split(artifact)
            artifact_hash = extracted["touchstone_sha256"]
            artifact_record: dict[str, Any] = {
                "perturbation_mm": size,
                "touchstone_path": str(artifact),
                "touchstone_sha256": artifact_hash,
            }
            for path_key in ("geometry_path", "project_path"):
                if solved.get(path_key) is None:
                    continue
                bound_path = Path(str(solved[path_key])).expanduser().resolve()
                if not bound_path.is_file():
                    raise CalibrationError(
                        f"probe {index} {path_key} artifact is missing: {bound_path}"
                    )
                artifact_record[path_key] = str(bound_path)
                artifact_record[path_key.replace("_path", "_sha256")] = _file_sha256(
                    bound_path
                )
            if solved.get("aedt_process_id") is not None:
                try:
                    solved_process_id = int(solved["aedt_process_id"])
                except (TypeError, ValueError) as exc:
                    raise CalibrationError(
                        f"probe {index} returned an invalid aedt_process_id"
                    ) from exc
                if owned_process_id is not None and solved_process_id != owned_process_id:
                    raise CalibrationError(
                        f"probe {index} was solved by AEDT process {solved_process_id}, "
                        f"not owned process {owned_process_id}"
                    )
                artifact_record["aedt_process_id"] = solved_process_id
            probe_artifacts.append(artifact_record)
            records.append(
                SplitPeakProbe(
                    perturbation_mm=size,
                    f_low_hz=extracted["f_low_hz"],
                    f_high_hz=extracted["f_high_hz"],
                    source="hfss",
                    touchstone_path=str(artifact),
                    touchstone_sha256=artifact_hash,
                    solver_succeeded=True,
                )
            )
    calibration = fit_corner_perturbation_calibration(
        records,
        loop_side_mm,
        min_r2=min_r2,
        max_relative_error=max_relative_error,
    )
    calibration["execution"] = {
        "mode": "single_owned_session",
        "session_count": 1,
        "probe_count": 3,
        "owned_aedt_process_id": owned_process_id,
        "probe_artifacts": probe_artifacts,
        "live_provenance_attested": False,
        "synthetic_exclusion_verified": False,
        "provenance": "unattested injected session and artifacts",
    }
    # Re-hash after appending execution metadata.
    calibration.pop("calibration_sha256", None)
    calibration["calibration_sha256"] = artifact_identity(calibration)
    return calibration


@contextmanager
def _owned_pyaedt_desktop(non_graphical: bool = True) -> Iterator[Any]:
    """Open exactly one fresh pinned AEDT desktop and always release it."""

    from ansys.aedt.core import Desktop

    desktop = Desktop(
        version=PINNED_AEDT_VERSION,
        non_graphical=non_graphical,
        new_desktop=True,
        close_on_exit=False,
    )
    try:
        yield desktop
    finally:
        released = desktop.release_desktop(close_projects=True, close_on_exit=True)
        if released is False:
            raise MultimodeError("owned AEDT desktop release returned False")


def _solve_probe_in_owned_desktop(
    desktop: Any,
    spec: Any,
    perturbation_mm: float,
    index: int,
    out_root: Path,
    *,
    npts: int,
    cores: int,
    non_graphical: bool,
) -> dict[str, Any]:
    """Build and solve one probe while attached only to ``desktop``."""

    from ansys.aedt.core import Hfss
    from filterlib import hfss_validate

    tag = f"probe_{index + 1}_{perturbation_mm:.6f}mm".replace(".", "p")
    probe_dir = out_root / tag
    if probe_dir.exists():
        raise LiveCalibrationRefused(
            f"refusing to overwrite existing live probe directory: {probe_dir}"
        )
    probe_dir.mkdir(parents=True)
    geometry = single_loop_calibration_probe_geometry(spec, perturbation_mm)
    hfss_validate.validate_geometry_dict(geometry)
    geometry_path = probe_dir / "geometry.yaml"
    write_artifact(geometry_path, geometry)
    project_path = probe_dir / f"{tag}.aedt"
    touchstone_path = probe_dir / f"{tag}.s2p"
    fstart = 0.82 * float(spec.f0_hz)
    fstop = 1.18 * float(spec.f0_hz)

    hfss = Hfss(
        project=str(project_path),
        design=tag,
        solution_type="Modal",
        version=PINNED_AEDT_VERSION,
        non_graphical=non_graphical,
        new_desktop=False,
        close_on_exit=False,
        port=int(desktop.port),
        aedt_process_id=int(desktop.aedt_process_id),
    )
    try:
        attached_pid = int(hfss.desktop_class.aedt_process_id)
        if attached_pid != int(desktop.aedt_process_id):
            raise LiveCalibrationRefused(
                "PyAEDT Hfss app did not bind to the owned campaign desktop"
            )
        hfss_validate._build_model(hfss, geometry, fstart)
        setup = hfss.create_setup("Setup1")
        if setup in (None, False):
            raise MultimodeError("HFSS failed to create Setup1")
        setup.props["Frequency"] = f"{fstop / 1e9:.6g}GHz"
        setup.props["MaxDeltaS"] = 0.02
        setup.props["MaximumPasses"] = 14
        setup.props["MinimumPasses"] = 2
        setup.props["MinimumConvergedPasses"] = 1
        if setup.update() is False:
            raise MultimodeError("HFSS Setup1 update returned False")
        sweep = hfss.create_linear_count_sweep(
            setup="Setup1",
            unit="GHz",
            start_frequency=fstart / 1e9,
            stop_frequency=fstop / 1e9,
            num_of_freq_points=int(npts),
            name="Sweep1",
            save_fields=False,
            save_rad_fields=False,
            sweep_type="Interpolating",
        )
        if sweep in (None, False):
            raise MultimodeError("HFSS failed to create Sweep1")
        if hfss.save_project(str(project_path)) is False:
            raise MultimodeError("HFSS project save returned False")
        if not hfss.analyze_setup("Setup1", cores=int(cores), blocking=True):
            raise MultimodeError("HFSS analyze_setup returned False")
        exported = hfss.export_touchstone(
            setup="Setup1",
            sweep="Sweep1",
            output_file=str(touchstone_path),
            renormalization=False,
            gamma_impedance_comments=False,
        )
        exported_path = Path(exported) if isinstance(exported, str) else touchstone_path
        if not exported or not exported_path.is_file():
            raise MultimodeError("HFSS did not produce the requested Touchstone artifact")
        if hfss.save_project(str(project_path)) is False:
            raise MultimodeError("HFSS final project save returned False")
        return {
            "solver_succeeded": True,
            "touchstone_path": str(exported_path.resolve()),
            "project_path": str(project_path.resolve()),
            "geometry_path": str(geometry_path.resolve()),
            "aedt_process_id": attached_pid,
        }
    finally:
        closed = hfss.close_project(save=True)
        if closed is False:
            raise MultimodeError(f"HFSS failed to close probe project {project_path}")


def run_live_hfss_calibration(
    spec: Any,
    probe_sizes_mm: Sequence[float],
    out_root: str | Path,
    *,
    allow_launch: bool = False,
    coordination_confirmed: bool = False,
    require_idle_desktop: bool = True,
    npts: int = 401,
    cores: int = 4,
    non_graphical: bool = True,
) -> dict[str, Any]:
    """Preferred single-session route, currently blocked by evidence gates.

    The default is a refusal.  Both explicit launch authorization and campaign
    coordination are required, and any pre-existing AEDT process blocks the
    default route.  This function has no synthetic or analytical success
    fallback.  Static API inspection proves that PyAEDT 1.0.1 exposes the
    required port/process attachment parameters, but the existing filterlib
    lowerer does not yet implement the canonical bound production runner.  The
    preflight therefore refuses before creating an output directory or
    importing PyAEDT.
    """

    _validate_four_pole_spec(spec)
    if int(npts) < 51:
        raise ValueError("live split extraction requires npts >= 51")
    if int(cores) < 1:
        raise ValueError("cores must be >= 1")
    preflight = preflight_live_hfss_calibration(
        probe_sizes_mm,
        allow_launch=allow_launch,
        coordination_confirmed=coordination_confirmed,
        require_idle_desktop=require_idle_desktop,
    )
    if not preflight["can_launch"]:
        raise LiveCalibrationRefused("; ".join(preflight["blockers"]))
    out_root = Path(out_root).expanduser().resolve()
    if out_root.exists() and any(out_root.iterdir()):
        raise LiveCalibrationRefused(
            f"live calibration output directory must be new or empty: {out_root}"
        )
    out_root.mkdir(parents=True, exist_ok=True)
    write_artifact(out_root / "campaign_preflight.yaml", preflight)
    status_path = out_root / "campaign_status.yaml"
    write_artifact(status_path, {
                "state": "running",
                "route": preflight["route"],
                "scientific_evidence": False,
            }, overwrite=True)
    side = _square_loop_dimensions(spec)["outer_side_mm"]

    def solve(desktop: Any, size: float, index: int) -> Mapping[str, Any]:
        return _solve_probe_in_owned_desktop(
            desktop,
            spec,
            size,
            index,
            out_root,
            npts=int(npts),
            cores=int(cores),
            non_graphical=non_graphical,
        )

    try:
        calibration = run_three_probe_campaign(
            probe_sizes_mm,
            session_factory=lambda: _owned_pyaedt_desktop(non_graphical),
            probe_solver=solve,
            loop_side_mm=side,
        )
    except Exception as exc:
        write_artifact(status_path, {
                    "state": "failed",
                    "route": preflight["route"],
                    "scientific_evidence": False,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }, overwrite=True)
        raise
    try:
        bound = calibration["execution"]["probe_artifacts"]
        required_bound_keys = {
            "touchstone_path",
            "touchstone_sha256",
            "geometry_path",
            "geometry_sha256",
            "project_path",
            "project_sha256",
            "aedt_process_id",
        }
        if len(bound) != 3 or any(not required_bound_keys <= set(item) for item in bound):
            raise CalibrationError(
                "live campaign lacks complete hash-bound Touchstone/geometry/project provenance"
            )
        process_ids = {int(item["aedt_process_id"]) for item in bound}
        owned_process_id = calibration["execution"].get("owned_aedt_process_id")
        if len(process_ids) != 1 or owned_process_id not in process_ids:
            raise CalibrationError("live campaign probes do not share the one owned AEDT process")
    except Exception as exc:
        write_artifact(status_path, {
                    "state": "failed",
                    "route": preflight["route"],
                    "scientific_evidence": False,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }, overwrite=True)
        raise
    calibration["evidence"].update(
        {
            "scope": "hfss_api_artifacts_unattested",
            "scientific_evidence": False,
            "live_provenance_attested": False,
            "limitation": (
                "Touchstone/project hashes and a shared PID do not prove the required "
                "license, checkpoint, semantic-readback, message, and convergence gates"
            ),
        }
    )
    calibration["execution"].update(
        {
            "route": preflight["route"],
            "pyaedt_version": preflight["pyaedt_version"],
            "aedt_version": PINNED_AEDT_VERSION,
            "live_executed": True,
            "compatibility_fallback": False,
            "live_provenance_attested": False,
            "desktop_release_verified": True,
        }
    )
    calibration.pop("calibration_sha256", None)
    calibration["calibration_sha256"] = artifact_identity(calibration)
    calibration_path = out_root / "calibration_hfss.yaml"
    write_artifact(calibration_path, calibration)
    write_artifact(status_path, {
                "state": "evidence_only",
                "route": preflight["route"],
                "scientific_evidence": False,
                "evidence_only_outcome": True,
                "calibration_path": str(calibration_path),
                "calibration_sha256": calibration["calibration_sha256"],
            }, overwrite=True)
    return calibration


def run_per_launch_compatibility_calibration(
    spec: Any,
    probe_sizes_mm: Sequence[float],
    out_root: str | Path,
    *,
    acknowledge_no_session_reuse: bool = False,
    allow_launch: bool = False,
    coordination_confirmed: bool = False,
    npts: int = 401,
) -> dict[str, Any]:
    """Explicit legacy fallback, currently blocked by the same evidence gates.

    It is never selected automatically.  The returned evidence prominently
    records that session reuse was not achieved.
    """

    if not acknowledge_no_session_reuse:
        raise LiveCalibrationRefused(
            "per-launch fallback requires acknowledge_no_session_reuse=true"
        )
    preflight = preflight_live_hfss_calibration(
        probe_sizes_mm,
        allow_launch=allow_launch,
        coordination_confirmed=coordination_confirmed,
    )
    if not preflight["can_launch"]:
        raise LiveCalibrationRefused("; ".join(preflight["blockers"]))
    from filterlib import hfss_validate

    out_root = Path(out_root).expanduser().resolve()
    if out_root.exists() and any(out_root.iterdir()):
        raise LiveCalibrationRefused(f"fallback output directory must be new or empty: {out_root}")
    out_root.mkdir(parents=True, exist_ok=True)
    write_artifact(out_root / "campaign_preflight.yaml", preflight)
    records: list[SplitPeakProbe] = []
    bound_artifacts: list[dict[str, Any]] = []
    for index, size in enumerate(sorted(float(v) for v in probe_sizes_mm)):
        tag = f"fallback_probe_{index + 1}_{size:.6f}mm".replace(".", "p")
        probe_dir = out_root / tag
        probe_dir.mkdir()
        geometry = single_loop_calibration_probe_geometry(spec, size)
        geometry_path = probe_dir / "geometry.yaml"
        write_artifact(geometry_path, geometry)
        result = hfss_validate.validate_geometry(
            geometry_path,
            0.82 * float(spec.f0_hz),
            1.18 * float(spec.f0_hz),
            npts=int(npts),
            out_s2p=probe_dir / f"{tag}.s2p",
            version=PINNED_AEDT_VERSION,
            project_dir=probe_dir / "project",
        )
        artifact = Path(result["s2p_path"]).resolve()
        project = Path(result["project_path"]).resolve()
        if not artifact.is_file() or not project.is_file():
            raise CalibrationError(
                "per-launch HFSS result is missing its Touchstone or native project artifact"
            )
        extracted = _parse_touchstone_split(artifact)
        bound_artifacts.append(
            {
                "perturbation_mm": size,
                "touchstone_path": str(artifact),
                "touchstone_sha256": extracted["touchstone_sha256"],
                "geometry_path": str(geometry_path.resolve()),
                "geometry_sha256": _file_sha256(geometry_path.resolve()),
                "project_path": str(project),
                "project_sha256": _file_sha256(project),
            }
        )
        records.append(
            SplitPeakProbe(
                perturbation_mm=size,
                f_low_hz=extracted["f_low_hz"],
                f_high_hz=extracted["f_high_hz"],
                source="hfss",
                touchstone_path=str(artifact),
                touchstone_sha256=extracted["touchstone_sha256"],
                solver_succeeded=True,
            )
        )
    calibration = fit_corner_perturbation_calibration(
        records, _square_loop_dimensions(spec)["outer_side_mm"]
    )
    calibration["evidence"].update(
        {
            "scope": "hfss_per_launch_api_artifacts_unattested",
            "scientific_evidence": False,
            "live_provenance_attested": False,
            "limitation": (
                "legacy hfss_validate launches do not satisfy the bound production "
                "HFSS evidence contract"
            ),
        }
    )
    calibration["execution"] = {
        "mode": "per_launch_compatibility_fallback",
        "session_count": 3,
        "probe_count": 3,
        "single_session_reuse": False,
        "compatibility_fallback": True,
        "automatic": False,
        "live_executed": True,
        "live_provenance_attested": False,
        "evidence_only_outcome": True,
        "probe_artifacts": bound_artifacts,
        "synthetic_exclusion_verified": False,
        "limitation": "fresh AEDT launch per probe; not equivalent to the preferred single-session route",
    }
    calibration.pop("calibration_sha256", None)
    calibration["calibration_sha256"] = artifact_identity(calibration)
    write_artifact(out_root / "calibration_hfss_per_launch_fallback.yaml", calibration)
    return calibration


__all__ = [
    "CALIBRATION_SCHEMA",
    "NETWORK_SCHEMA",
    "MODE_LABELS",
    "CalibrationError",
    "LiveCalibrationRefused",
    "SplitPeakProbe",
    "coupling_from_split_peaks",
    "split_peaks_for_coupling",
    "find_split_peaks",
    "fit_corner_perturbation_calibration",
    "predict_modal_coupling",
    "perturbation_for_modal_coupling",
    "dual_mode_coupling_matrix",
    "four_mode_network",
    "multimode_sparameters",
    "dual_mode_square_loop_geometry",
    "single_loop_calibration_probe_geometry",
    "preflight_live_hfss_calibration",
    "run_three_probe_campaign",
    "run_live_hfss_calibration",
    "run_per_launch_compatibility_calibration",
]
