"""Measured coverage import and nearest-receiver comparison with a native result.

A measurement record declares its provenance (``measured`` or ``synthetic``),
frequency, calibrated transmitter power, receiver positions and measured dBm,
calibration identity, scene identity, RIS state/model identity and timestamps.
``compare`` refuses a frequency or scene-identity mismatch and otherwise reports
residual statistics of measured minus native power at nearest receivers within an
explicit position tolerance. A synthetic record never counts as measured
correlation; the report says so.
"""
from __future__ import annotations

from datetime import datetime
import math
import re

from metaclaw_core.yaml_io import read_yaml

SCHEMA = "metaclaw.coverage-measurement/1"
REPORT_SCHEMA = "metaclaw.coverage-measurement-comparison/1"
PROVENANCE_KINDS = ("measured", "synthetic")
_HASH = re.compile(r"^[0-9a-f]{64}$")


def _finite(value, name):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(name + " must be a finite number")
    return float(value)


def _vector(value, name):
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(name + " must contain three coordinates")
    return [_finite(v, name) for v in value]


def _text(value, name):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(name + " must be a non-empty string")
    return value


def _timestamp(value, name):
    text = _text(value, name)
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(name + " must be an ISO 8601 timestamp") from exc
    if parsed.tzinfo is None:
        raise ValueError(name + " must carry an explicit timezone")
    return text


def validate_record(data):
    """Return the validated record or raise ValueError naming the first defect."""
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        raise ValueError("Measurement record must declare " + SCHEMA)
    provenance = data.get("provenance")
    if not isinstance(provenance, dict) or provenance.get("kind") not in PROVENANCE_KINDS:
        raise ValueError("provenance.kind must be measured or synthetic")
    _text(provenance.get("description"), "provenance.description")
    frequency = _finite(data.get("frequencyHz"), "frequencyHz")
    if frequency <= 0:
        raise ValueError("frequencyHz must be positive")
    transmitter = data.get("transmitter")
    if not isinstance(transmitter, dict):
        raise ValueError("transmitter is required")
    _vector(transmitter.get("positionM"), "transmitter.positionM")
    _finite(transmitter.get("powerDbm"), "transmitter.powerDbm")
    _text(transmitter.get("calibrationId"), "transmitter.calibrationId")
    calibration = data.get("calibration")
    if not isinstance(calibration, dict) or calibration.get("id") != transmitter["calibrationId"]:
        raise ValueError("calibration.id must match transmitter.calibrationId")
    _text(calibration.get("method"), "calibration.method")
    if _finite(calibration.get("uncertaintyDb"), "calibration.uncertaintyDb") < 0:
        raise ValueError("calibration.uncertaintyDb must be nonnegative")
    _timestamp(calibration.get("performedAt"), "calibration.performedAt")
    scene = data.get("sceneIdentity")
    if not isinstance(scene, dict) or scene.get("preset") not in ("house_reference", "city_reference"):
        raise ValueError("sceneIdentity.preset must be house_reference or city_reference")
    if not isinstance(scene.get("sourceSha256"), str) or not _HASH.match(scene["sourceSha256"]):
        raise ValueError("sceneIdentity.sourceSha256 must be a 64-character hex digest")
    ris = data.get("risState")
    if not isinstance(ris, dict):
        raise ValueError("risState is required")
    _text(ris.get("model"), "risState.model")
    _text(ris.get("identity"), "risState.identity")
    if ris.get("phaseDesign") is not None:
        _text(ris.get("phaseDesign"), "risState.phaseDesign")
    receivers = data.get("receivers")
    if not isinstance(receivers, list) or not receivers:
        raise ValueError("At least one measured receiver is required")
    for index, entry in enumerate(receivers):
        if not isinstance(entry, dict):
            raise ValueError(f"receivers[{index}] must be a mapping")
        _vector(entry.get("positionM"), f"receivers[{index}].positionM")
        _finite(entry.get("measuredDbm"), f"receivers[{index}].measuredDbm")
        _timestamp(entry.get("measuredAt"), f"receivers[{index}].measuredAt")
    timestamps = data.get("timestamps")
    if not isinstance(timestamps, dict):
        raise ValueError("timestamps are required")
    started, ended = _timestamp(timestamps.get("startedAt"), "timestamps.startedAt"), _timestamp(timestamps.get("endedAt"), "timestamps.endedAt")
    if datetime.fromisoformat(ended) < datetime.fromisoformat(started):
        raise ValueError("timestamps.endedAt precedes startedAt")
    return data


def load_record(path):
    return validate_record(read_yaml(path))


def compare(record, native_result, *, position_tolerance_m=.05, native_record="best"):
    """Nearest-receiver residuals (measured minus native) after identity checks."""
    record = validate_record(record)
    if not isinstance(native_result, dict) or native_result.get("status") != "completed":
        raise ValueError("A completed native result is required")
    if type(position_tolerance_m) not in (int, float) or not 0 < position_tolerance_m <= 5:
        raise ValueError("position_tolerance_m must lie in (0, 5] metres")
    if native_record not in ("baseline", "best"):
        raise ValueError("native_record must be baseline or best")
    scene = native_result["scene"]
    if not math.isclose(record["frequencyHz"], scene["frequencyHz"], rel_tol=1e-9, abs_tol=0):
        raise ValueError(f"Measurement frequency {record['frequencyHz']:g} Hz differs from the native result frequency {scene['frequencyHz']:g} Hz")
    identity = record["sceneIdentity"]
    if identity["preset"] != scene.get("scenePreset"):
        raise ValueError("Measurement scene preset differs from the native result")
    if identity["sourceSha256"] != native_result.get("binding", {}).get("geometrySourceSha256"):
        raise ValueError("Measurement scene source identity differs from the native result binding")
    transmitter = scene.get("transmitter", {})
    native_position = _vector(transmitter.get("positionM"), "native transmitter.positionM")
    if math.dist(record["transmitter"]["positionM"], native_position) > 1e-9:
        raise ValueError("Measurement transmitter position differs from the native result")
    native_power = _finite(transmitter.get("powerDbm"), "native transmitter.powerDbm")
    if not math.isclose(record["transmitter"]["powerDbm"], native_power, rel_tol=0, abs_tol=1e-9):
        raise ValueError("Measurement transmitter power differs from the native result; no power normalization is applied")
    if record["risState"].get("phaseDesign") != native_result.get("request", {}).get("phaseDesign"):
        raise ValueError("Measurement RIS phase design differs from the native result")
    positions = scene["receiversM"]
    powers = native_result[native_record]["receivedPowerDbm"]
    matched, unmatched, native_no_path, residuals = [], [], [], []
    for index, entry in enumerate(record["receivers"]):
        point = entry["positionM"]
        nearest = min(range(len(positions)), key=lambda i: math.dist(point, positions[i]))
        distance = math.dist(point, positions[nearest])
        if distance > position_tolerance_m:
            unmatched.append({"measuredIndex": index, "nearestNativeIndex": nearest, "distanceM": distance})
            continue
        native_power = powers[nearest]
        if native_power is None:
            native_no_path.append({"measuredIndex": index, "nativeIndex": nearest, "distanceM": distance, "measuredDbm": entry["measuredDbm"]})
            continue
        residual = entry["measuredDbm"] - native_power
        residuals.append(residual)
        matched.append({"measuredIndex": index, "nativeIndex": nearest, "distanceM": distance,
                        "measuredDbm": entry["measuredDbm"], "nativeDbm": native_power, "residualDb": residual})
    count = len(residuals)
    mean = sum(residuals) / count if count else None
    variance = sum((r - mean) ** 2 for r in residuals) / count if count else None
    synthetic = record["provenance"]["kind"] == "synthetic"
    return {
        "schema": REPORT_SCHEMA, "provenanceKind": record["provenance"]["kind"],
        "measuredCorrelation": "missing (synthetic record; exercises the comparison software only)" if synthetic else "measured record compared",
        "nativeRecord": native_record, "positionToleranceM": float(position_tolerance_m),
        "frequencyHz": record["frequencyHz"], "sceneIdentity": dict(identity), "risState": dict(record["risState"]),
        "calibration": dict(record["calibration"]), "transmitterPowerDbm": record["transmitter"]["powerDbm"],
        "nativeTransmitterPowerDbm": scene["transmitter"].get("powerDbm"),
        "matchedCount": count, "unmatchedCount": len(unmatched), "nativeNoPathCount": len(native_no_path),
        "residualStatistics": {"meanDb": mean, "stdDb": math.sqrt(variance) if count else None,
                               "rmsDb": math.sqrt(sum(r * r for r in residuals) / count) if count else None,
                               "maxAbsDb": max(abs(r) for r in residuals) if count else None,
                               "minDb": min(residuals) if count else None, "maxDb": max(residuals) if count else None},
        "matched": matched, "unmatched": unmatched, "nativeNoPath": native_no_path,
        "meaning": "Residuals are measured minus native received power at the nearest native receiver within the tolerance; they do not adjust the native result.",
    }
