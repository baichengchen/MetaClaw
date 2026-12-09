from __future__ import annotations

import csv
from metaclaw_core import yaml_io
from metaclaw_hfss.runtime.native_protocol import codec_source
import math
import re
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional

from modules.simulation_outcome import failure_outcome, preparation_outcome


ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent.parent
METACLAW_DIR = REPO_ROOT / ".metaclaw"
RUNTIME_DIR = METACLAW_DIR / "runtime"
HANDOFF_DIR = METACLAW_DIR / "handoffs"
LATEST_STATE_FILE = RUNTIME_DIR / "antenna_design_state.yaml"
LIGHT_SPEED_MM_GHZ = 299.792458
DEFAULT_MAX_ITERATIONS = 3
HFSS_TRIAL_HISTORY_LIMIT = 25
HFSS_TRIAL_PARAM_KEYS = (
    "feed_gap_mm",
    "trace_width_mm",
    "ground_clearance_mm",
    "matching_stub_length_mm",
    "radiator_height_mm",
    "fan_angle_deg",
    "resonant_path_mm",
)
HFSS_COORDINATE_SEARCH_STEPS = (
    ("feed_gap_mm", -0.012),
    ("feed_gap_mm", 0.012),
    ("trace_width_mm", 0.025),
    ("trace_width_mm", -0.025),
    ("ground_clearance_mm", 0.18),
    ("ground_clearance_mm", -0.18),
    ("matching_stub_length_mm", 0.08),
    ("matching_stub_length_mm", -0.08),
    ("resonant_path_mm", -0.07),
    ("resonant_path_mm", 0.07),
    ("fan_angle_deg", -0.75),
    ("fan_angle_deg", 0.75),
    ("radiator_height_mm", 0.08),
    ("radiator_height_mm", -0.08),
)

LogFn = Callable[[str], None]
PhaseFn = Callable[[str, str, float], None]


def _now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def detect_pyaedt_available() -> bool:
    try:
        import ansys.aedt.core  # noqa: F401
    except Exception:
        return False
    return True


def _safe_float(value: Any, fallback: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return fallback


def _safe_optional_float(value: Any) -> Optional[float]:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _extract_number_before_unit(text: str, unit_pattern: str) -> Optional[float]:
    match = re.search(rf"\b([0-9]+(?:\.[0-9]+)?)\s*{unit_pattern}\b", text, re.IGNORECASE)
    if not match:
        return None
    return _safe_float(match.group(1), 0.0)


def _extract_board_size_mm(text: str) -> Optional[Dict[str, float]]:
    match = re.search(
        r"\b([0-9]+(?:\.[0-9]+)?)\s*(?:x|by)\s*([0-9]+(?:\.[0-9]+)?)\s*mm\b",
        text,
        re.IGNORECASE,
    )
    if not match:
        return None
    return {
        "length_mm": _safe_float(match.group(1), 0.0),
        "width_mm": _safe_float(match.group(2), 0.0),
    }


def wavelength_mm(frequency_ghz: float) -> float:
    if frequency_ghz <= 0:
        return math.inf
    return LIGHT_SPEED_MM_GHZ / frequency_ghz


def _wifi_bands_from_text(text: str) -> List[Dict[str, Any]]:
    lower = text.lower()
    bands: List[Dict[str, Any]] = []

    explicit_freq = _extract_number_before_unit(lower, r"ghz")
    if explicit_freq:
        bands.append(_band_from_frequency(explicit_freq, source="explicit"))

    if re.search(r"\b2\.?4\s*(?:ghz|g|band)?\b", lower) or "2.4" in lower:
        bands.append({"name": "2.4 GHz Wi-Fi", "center_ghz": 2.45, "span_ghz": 0.10, "source": "wifi_2g4"})
    if re.search(r"\b5\s*(?:ghz|g|band)\b", lower) or "5ghz" in lower:
        bands.append({"name": "5 GHz Wi-Fi", "center_ghz": 5.50, "span_ghz": 0.70, "source": "wifi_5g"})
    if re.search(r"\b6\s*(?:ghz|g|band|e)\b", lower) or "6e" in lower:
        bands.append({"name": "6 GHz Wi-Fi", "center_ghz": 6.50, "span_ghz": 1.20, "source": "wifi_6g"})

    if not bands and re.search(r"\bwi[-\s]?fi\b", lower):
        bands.append({"name": "2.4 GHz Wi-Fi", "center_ghz": 2.45, "span_ghz": 0.10, "source": "default_wifi"})

    deduped: List[Dict[str, Any]] = []
    seen = set()
    for band in bands:
        key = round(float(band["center_ghz"]), 3)
        if key in seen:
            continue
        seen.add(key)
        deduped.append(band)
    return deduped


def _band_from_frequency(frequency_ghz: float, source: str) -> Dict[str, Any]:
    if frequency_ghz < 3:
        name = "2.4 GHz Wi-Fi"
        span = 0.10
    elif frequency_ghz < 6:
        name = "5 GHz Wi-Fi"
        span = 0.70
    elif frequency_ghz < 8:
        name = "6 GHz Wi-Fi"
        span = 1.20
    else:
        name = f"{frequency_ghz:g} GHz RF"
        span = max(0.1, frequency_ghz * 0.05)
    return {"name": name, "center_ghz": frequency_ghz, "span_ghz": span, "source": source}


def _extract_substrate(text: str) -> Dict[str, Any]:
    lower = text.lower()
    if "fr4" in lower or "fr-4" in lower:
        return {"material": "FR4", "eps_r": 4.4, "loss_tangent": 0.02, "thickness_mm": 1.6}
    if "rogers" in lower and "5880" in lower:
        return {"material": "Rogers RT5880", "eps_r": 2.2, "loss_tangent": 0.0009, "thickness_mm": 0.787}
    if "ro4350" in lower or "4350" in lower:
        return {"material": "Rogers RO4350B", "eps_r": 3.66, "loss_tangent": 0.0037, "thickness_mm": 0.508}
    if "ro4003" in lower or "4003" in lower:
        return {"material": "Rogers RO4003C", "eps_r": 3.55, "loss_tangent": 0.0027, "thickness_mm": 0.508}
    return {"material": "FR4", "eps_r": 4.4, "loss_tangent": 0.02, "thickness_mm": 1.6}


def _extract_constraints(text: str, substrate: Mapping[str, Any]) -> Dict[str, Any]:
    board = _extract_board_size_mm(text) or {"length_mm": 50.0, "width_mm": 20.0}
    height = _extract_number_before_unit(text, r"mm\s*(?:tall|height|high)")
    if height is None:
        height = 8.0 if re.search(r"\b3d|three[-\s]?dimensional|folded|vertical\b", text, re.IGNORECASE) else 1.6
    return {
        "board_length_mm": board["length_mm"],
        "board_width_mm": board["width_mm"],
        "max_height_mm": height,
        "substrate_material": substrate["material"],
        "substrate_eps_r": substrate["eps_r"],
        "substrate_loss_tangent": substrate["loss_tangent"],
        "substrate_thickness_mm": substrate["thickness_mm"],
        "metal": "copper",
        "minimum_trace_width_mm": 0.15,
        "minimum_gap_mm": 0.15,
        "feed_impedance_ohm": 50.0,
    }


def _choose_template(text: str, bands: List[Mapping[str, Any]]) -> Dict[str, Any]:
    lower = text.lower()
    wants_fan = bool(re.search(r"\bfan|fan[-\s]?shaped|radial|blade\b", lower))
    wants_3d = bool(re.search(r"\b3d|three[-\s]?dimensional|folded|vertical|volumetric|conformal\b", lower))
    dual_or_more = len(bands) > 1 or bool(re.search(r"\bdual[-\s]?band|tri[-\s]?band|multi[-\s]?band\b", lower))

    if wants_fan and wants_3d:
        return {
            "family": "3d_fan_folded_monopole",
            "label": "3D fan-shaped folded monopole",
            "reason": "The request combines a fan-like appearance with a 3D antenna requirement.",
        }
    if wants_fan:
        return {
            "family": "fan_shaped_planar_monopole",
            "label": "Fan-shaped printed monopole",
            "reason": "The request prioritizes a fan-like visible geometry.",
        }
    if wants_3d:
        return {
            "family": "3d_folded_ifa",
            "label": "3D folded inverted-F antenna",
            "reason": "The request asks for a 3D antenna and benefits from a compact folded resonant path.",
        }
    if dual_or_more:
        return {
            "family": "dual_band_ifa",
            "label": "Dual-band inverted-F antenna",
            "reason": "Multiple Wi-Fi bands require coupled or branched resonant paths.",
        }
    return {
        "family": "printed_ifa",
        "label": "Printed inverted-F antenna",
        "reason": "Single-band Wi-Fi on a PCB is a good fit for an IFA seed.",
    }


def parse_antenna_requirements(description: str, max_iterations: int = DEFAULT_MAX_ITERATIONS) -> Dict[str, Any]:
    text = str(description or "").strip()
    substrate = _extract_substrate(text)
    bands = _wifi_bands_from_text(text) or [{"name": "2.4 GHz Wi-Fi", "center_ghz": 2.45, "span_ghz": 0.10, "source": "fallback"}]
    template = _choose_template(text, bands)
    constraints = _extract_constraints(text, substrate)
    wants_fan = bool(re.search(r"\bfan|fan[-\s]?shaped|radial|blade\b", text, re.IGNORECASE))
    wants_3d = bool(re.search(r"\b3d|three[-\s]?dimensional|folded|vertical|volumetric|conformal\b", text, re.IGNORECASE))

    functional_requirements = [
        {
            "id": "wifi_band",
            "category": "RF",
            "requirement": "Operate in the requested Wi-Fi band(s).",
            "mandatory": True,
            "verification": "HFSS S11, impedance, efficiency, and realized gain reports.",
        },
        {
            "id": "hfss_formulation",
            "category": "Solver",
            "requirement": "Generate an explicit HFSS setup for excitation, sweep, boundaries, fields, and reports.",
            "mandatory": True,
            "verification": "PyAEDT payload review plus HFSS readback.",
        },
        {
            "id": "manufacturing_rules",
            "category": "Fabrication",
            "requirement": "Respect trace width, gap, substrate, copper, and keepout constraints.",
            "mandatory": True,
            "verification": "Rule checker before HFSS solve and before export.",
        },
    ]
    if wants_fan:
        functional_requirements.append(
            {
                "id": "fan_appearance",
                "category": "Functional Form",
                "requirement": "The visible radiator should read as a fan or fan blade pattern.",
                "mandatory": True,
                "verification": "Geometry rule check and user visual review before fabrication.",
            }
        )
    if wants_3d:
        functional_requirements.append(
            {
                "id": "three_dimensional",
                "category": "Functional Form",
                "requirement": "The radiator is not purely planar and includes controlled vertical or folded geometry.",
                "mandatory": True,
                "verification": "3D geometry bounding-box and clearance check.",
            }
        )

    checklist = _build_requirement_checklist(functional_requirements)
    return {
        "request": text,
        "created_at": _now_iso(),
        "max_iterations": max(1, int(max_iterations or DEFAULT_MAX_ITERATIONS)),
        "target_bands": bands,
        "primary_frequency_ghz": float(bands[0]["center_ghz"]),
        "template": template,
        "constraints": constraints,
        "functional_requirements": functional_requirements,
        "requirement_checklist": checklist,
    }


def _build_requirement_checklist(requirements: List[Mapping[str, Any]]) -> List[Dict[str, Any]]:
    checklist: List[Dict[str, Any]] = []
    for req in requirements:
        checklist.append(
            {
                "id": str(req["id"]),
                "category": str(req["category"]),
                "item": str(req["requirement"]),
                "status": "planned",
                "mandatory": bool(req.get("mandatory", True)),
                "verification": str(req.get("verification") or ""),
                "evidence": "",
            }
        )
    checklist.extend(
        [
            {
                "id": "excitation_port",
                "category": "HFSS Formulation",
                "item": "Define the antenna feed as a 50 ohm lumped or coaxial port with an integration line from signal conductor to ground reference.",
                "status": "planned",
                "mandatory": True,
                "verification": "PyAEDT port object and HFSS readback.",
                "evidence": "",
            },
            {
                "id": "waveform_sweep",
                "category": "HFSS Formulation",
                "item": "Use driven frequency-domain sinusoidal excitation with adaptive solve at each band center and interpolating sweeps over the requested Wi-Fi bands.",
                "status": "planned",
                "mandatory": True,
                "verification": "HFSS setup and sweep definitions.",
                "evidence": "",
            },
            {
                "id": "near_far_fields",
                "category": "HFSS Formulation",
                "item": "Define near-field sampling surfaces and far-field radiation sphere reports with gain, realized gain, efficiency, and pattern cuts.",
                "status": "planned",
                "mandatory": True,
                "verification": "HFSS report definitions and exported CSV files.",
                "evidence": "",
            },
            {
                "id": "revision_policy",
                "category": "Iteration",
                "item": "Apply bounded geometry revisions based on S11, resonance shift, bandwidth, gain, efficiency, and unmet functional-form constraints.",
                "status": "planned",
                "mandatory": True,
                "verification": "Iteration log with before/after parameters and revision reasons.",
                "evidence": "",
            },
        ]
    )
    return checklist


def derive_seed_parameters(requirements: Mapping[str, Any]) -> Dict[str, float]:
    constraints = requirements["constraints"]
    f = float(requirements["primary_frequency_ghz"])
    lam0 = wavelength_mm(f)
    er = float(constraints["substrate_eps_r"])
    eps_eff = (er + 1.0) / 2.0
    guided_lambda = lam0 / math.sqrt(eps_eff)
    quarter_wave = guided_lambda / 4.0
    board_length = float(constraints["board_length_mm"])
    board_width = float(constraints["board_width_mm"])
    max_height = float(constraints["max_height_mm"])
    family = str(requirements["template"]["family"])

    params: Dict[str, float] = {
        "frequency_ghz": f,
        "wavelength0_mm": lam0,
        "effective_eps_r": eps_eff,
        "guided_wavelength_mm": guided_lambda,
        "target_resonant_path_mm": quarter_wave,
        "board_length_mm": board_length,
        "board_width_mm": board_width,
        "substrate_thickness_mm": float(constraints["substrate_thickness_mm"]),
        "feed_gap_mm": max(0.5, float(constraints["minimum_gap_mm"]) * 4.0),
        "trace_width_mm": max(0.8, float(constraints["minimum_trace_width_mm"]) * 6.0),
        "ground_clearance_mm": min(max(3.0, quarter_wave * 0.25), board_length * 0.35),
        "matching_stub_length_mm": quarter_wave * 0.18,
        "shorting_pin_diameter_mm": 0.6,
        "radiator_height_mm": min(max_height, max(1.0, quarter_wave * 0.35)),
    }

    if family in {"fan_shaped_planar_monopole", "3d_fan_folded_monopole"}:
        params.update(
            {
                "fan_radius_mm": min(board_length * 0.42, quarter_wave * 0.95),
                "fan_angle_deg": 70.0,
                "fan_rib_count": 5.0,
                "outer_arc_width_mm": max(1.0, quarter_wave * 0.05),
                "resonant_path_mm": quarter_wave * 0.98,
            }
        )
    elif family == "dual_band_ifa":
        params.update(
            {
                "low_band_path_mm": quarter_wave,
                "high_band_path_mm": quarter_wave * 0.45,
                "branch_gap_mm": 0.8,
                "resonant_path_mm": quarter_wave,
            }
        )
    else:
        params.update(
            {
                "radiator_length_mm": min(board_length * 0.70, quarter_wave),
                "radiator_width_mm": max(1.0, quarter_wave * 0.08),
                "resonant_path_mm": min(board_length * 0.85, quarter_wave),
            }
        )
    return params


def _coerce_param_seed(base: Mapping[str, float], candidate: Optional[Mapping[str, Any]]) -> Dict[str, float]:
    merged = dict(base)
    if not isinstance(candidate, Mapping):
        return merged
    for key, base_value in base.items():
        value = _safe_optional_float(candidate.get(key))
        if value is not None:
            merged[key] = value
        else:
            merged[key] = float(base_value)
    return merged


def _metrics_s11_value(metrics: Optional[Mapping[str, Any]]) -> Optional[float]:
    if not isinstance(metrics, Mapping):
        return None
    return _safe_optional_float(metrics.get("s11_db"))


def _is_real_hfss_metrics(metrics: Optional[Mapping[str, Any]]) -> bool:
    if not isinstance(metrics, Mapping):
        return False
    return str(metrics.get("source", "")).startswith("hfss_export")


def _is_better_hfss_metric(candidate: Optional[Mapping[str, Any]], incumbent: Optional[Mapping[str, Any]]) -> bool:
    if not _is_real_hfss_metrics(candidate):
        return False
    candidate_s11 = _metrics_s11_value(candidate)
    incumbent_s11 = _metrics_s11_value(incumbent)
    if candidate_s11 is None:
        return False
    if incumbent_s11 is None:
        return True
    return candidate_s11 < incumbent_s11


def _is_strictly_better_hfss_metric(
    candidate: Optional[Mapping[str, Any]],
    incumbent: Optional[Mapping[str, Any]],
    *,
    min_delta_db: float = 1e-4,
) -> bool:
    if not _is_real_hfss_metrics(candidate):
        return False
    candidate_s11 = _metrics_s11_value(candidate)
    incumbent_s11 = _metrics_s11_value(incumbent)
    if candidate_s11 is None:
        return False
    if incumbent_s11 is None:
        return True
    return candidate_s11 < incumbent_s11 - abs(float(min_delta_db))


def _saved_data_path(path: Path) -> Path:
    """Read original files only when a current same-name record is absent."""
    for candidate in (path.with_suffix('.yaml'), path.with_suffix('.yml'), path.with_suffix('.json')):
        if candidate.exists() or candidate.is_symlink():
            return candidate
    return path


def _read_data_mapping(path_value: Any) -> Dict[str, Any]:
    if not path_value:
        return {}
    path = _saved_data_path(Path(str(path_value)))
    if not path.is_file():
        return {}
    try:
        loaded = yaml_io.read_yaml(path)
    except Exception:
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _best_known_from_result_payload(payload: Mapping[str, Any]) -> Dict[str, Any]:
    best = payload.get("best_iteration") if isinstance(payload.get("best_iteration"), Mapping) else {}
    params = best.get("params") if isinstance(best.get("params"), Mapping) else {}
    metrics = best.get("metrics") if isinstance(best.get("metrics"), Mapping) else {}
    if not params or not _is_real_hfss_metrics(metrics) or _metrics_s11_value(metrics) is None:
        return {}
    return {
        "params": dict(params),
        "metrics": dict(metrics),
        "handoff_file": payload.get("handoff_file", ""),
        "result_file": payload.get("result_file", ""),
        "pyaedt_script_file": payload.get("pyaedt_script_file", ""),
        "project_file": (
            payload.get("hfss_execution_result", {}).get("readback", {}).get("project_path")
            if isinstance(payload.get("hfss_execution_result"), Mapping)
            and isinstance(payload.get("hfss_execution_result", {}).get("readback"), Mapping)
            else ""
        ),
        "source": "result_payload",
    }


def _select_best_known_hfss(*candidates: Optional[Mapping[str, Any]]) -> Dict[str, Any]:
    best: Dict[str, Any] = {}
    for candidate in candidates:
        if not isinstance(candidate, Mapping):
            continue
        metrics = candidate.get("metrics") if isinstance(candidate.get("metrics"), Mapping) else {}
        params = candidate.get("params") if isinstance(candidate.get("params"), Mapping) else {}
        if not params or not _is_real_hfss_metrics(metrics) or _metrics_s11_value(metrics) is None:
            continue
        if not best or _is_better_hfss_metric(metrics, best.get("metrics")):
            best = dict(candidate)
    return best


def _subset_trial_params(params: Mapping[str, Any]) -> Dict[str, float]:
    subset: Dict[str, float] = {}
    for key in HFSS_TRIAL_PARAM_KEYS:
        value = _safe_optional_float(params.get(key))
        if value is not None:
            subset[key] = round(value, 6)
    return subset


def _axis_outcome_metadata(
    params: Mapping[str, Any],
    reference_params: Mapping[str, Any],
    previous_metrics: Mapping[str, Any],
    current_metrics: Mapping[str, Any],
    *,
    seed_source: str = "",
) -> Dict[str, Any]:
    changed_params = []
    for key in HFSS_TRIAL_PARAM_KEYS:
        current_value = _safe_optional_float(params.get(key))
        reference_value = _safe_optional_float(reference_params.get(key))
        if current_value is None or reference_value is None:
            continue
        delta = current_value - reference_value
        if abs(delta) <= 1e-6:
            continue
        changed_params.append(
            {
                "key": key,
                "reference": round(reference_value, 6),
                "current": round(current_value, 6),
                "delta": round(delta, 6),
                "direction": "positive" if delta > 0 else "negative",
            }
        )
    previous_s11 = _metrics_s11_value(previous_metrics)
    current_s11 = _metrics_s11_value(current_metrics)
    trend = ""
    delta_db = None
    if previous_s11 is not None and current_s11 is not None:
        delta_db = round(current_s11 - previous_s11, 6)
        trend = "improved" if delta_db < 0 else "regressed" if delta_db > 0 else "unchanged"
    if not changed_params and not seed_source and trend == "":
        return {}
    return {
        "seed_source": seed_source,
        "primary_axis": changed_params[0]["key"] if len(changed_params) == 1 else "",
        "changed_params": changed_params,
        "outcome": trend,
        "s11_delta_db": delta_db,
        "previous_s11_db": round(previous_s11, 6) if previous_s11 is not None else None,
        "current_s11_db": round(current_s11, 6) if current_s11 is not None else None,
    }


def _hfss_trial_signature(trial: Mapping[str, Any]) -> tuple:
    params = trial.get("params") if isinstance(trial.get("params"), Mapping) else {}
    signature = []
    for key in HFSS_TRIAL_PARAM_KEYS:
        value = _safe_optional_float(params.get(key))
        if value is not None:
            signature.append((key, round(value, 6)))
    return tuple(signature)


def _normalize_hfss_trial(trial: Mapping[str, Any]) -> Dict[str, Any]:
    params_source = trial.get("params") if isinstance(trial.get("params"), Mapping) else {}
    all_params_source = trial.get("all_params") if isinstance(trial.get("all_params"), Mapping) else params_source
    metrics = trial.get("metrics") if isinstance(trial.get("metrics"), Mapping) else {}
    if not params_source or not _is_real_hfss_metrics(metrics) or _metrics_s11_value(metrics) is None:
        return {}
    params = {}
    for key in HFSS_TRIAL_PARAM_KEYS:
        value = _safe_optional_float(params_source.get(key))
        if value is not None:
            params[key] = round(value, 6)
    if not params:
        return {}
    axis_outcome = trial.get("axis_outcome") if isinstance(trial.get("axis_outcome"), Mapping) else {}
    return {
        "params": params,
        "all_params": dict(all_params_source),
        "metrics": dict(metrics),
        "s11_db": round(float(_metrics_s11_value(metrics)), 6),
        "seed_source": str(trial.get("seed_source", "") or axis_outcome.get("seed_source", "")),
        "axis_outcome": dict(axis_outcome),
        "status": trial.get("status", ""),
        "accepted_for_fabrication": bool(trial.get("accepted_for_fabrication", False)),
        "result_file": str(trial.get("result_file", "") or ""),
        "handoff_file": str(trial.get("handoff_file", "") or ""),
        "project_file": str(trial.get("project_file", "") or ""),
        "source": str(trial.get("source", "") or "hfss_trial"),
        "recorded_at": str(trial.get("recorded_at", "") or _now_iso()),
    }


def _hfss_trial_from_result_payload(
    payload: Mapping[str, Any],
    *,
    source: str = "result_payload",
    result_file: Optional[Path] = None,
) -> Dict[str, Any]:
    best = payload.get("best_iteration") if isinstance(payload.get("best_iteration"), Mapping) else {}
    params = best.get("params") if isinstance(best.get("params"), Mapping) else {}
    metrics = best.get("metrics") if isinstance(best.get("metrics"), Mapping) else {}
    if not params or not _is_real_hfss_metrics(metrics) or _metrics_s11_value(metrics) is None:
        return {}
    execution = payload.get("hfss_execution_result") if isinstance(payload.get("hfss_execution_result"), Mapping) else {}
    readback = execution.get("readback") if isinstance(execution.get("readback"), Mapping) else {}
    revision_source = payload.get("revision_source") if isinstance(payload.get("revision_source"), Mapping) else {}
    seed_source = str(revision_source.get("seed_source", "") or "")
    previous_metrics = revision_source.get("previous_metrics") if isinstance(revision_source.get("previous_metrics"), Mapping) else {}
    prior_best = revision_source.get("best_known") if isinstance(revision_source.get("best_known"), Mapping) else {}
    prior_best_params = prior_best.get("params") if isinstance(prior_best.get("params"), Mapping) else {}
    previous_params = revision_source.get("previous_params") if isinstance(revision_source.get("previous_params"), Mapping) else {}
    reference_params = prior_best_params if seed_source.startswith("trial_history_coordinate") and prior_best_params else previous_params
    axis_outcome = _axis_outcome_metadata(
        params,
        reference_params,
        previous_metrics,
        metrics,
        seed_source=seed_source,
    )
    trial = {
        "params": {key: params[key] for key in HFSS_TRIAL_PARAM_KEYS if key in params},
        "all_params": dict(params),
        "metrics": dict(metrics),
        "seed_source": seed_source,
        "axis_outcome": axis_outcome,
        "status": best.get("status") or payload.get("status", ""),
        "accepted_for_fabrication": bool(best.get("accepted_for_fabrication", False)),
        "result_file": payload.get("result_file") or str(result_file or ""),
        "handoff_file": payload.get("handoff_file", ""),
        "project_file": readback.get("project_path", ""),
        "source": source,
        "recorded_at": payload.get("updated_at") or payload.get("timestamp") or "",
    }
    return _normalize_hfss_trial(trial)


def _append_hfss_trial_history(
    history: Any,
    trial: Optional[Mapping[str, Any]] = None,
    *,
    limit: int = HFSS_TRIAL_HISTORY_LIMIT,
) -> List[Dict[str, Any]]:
    candidates: List[Mapping[str, Any]] = []
    if isinstance(history, list):
        candidates.extend(item for item in history if isinstance(item, Mapping))
    if isinstance(trial, Mapping):
        candidates.append(trial)

    by_signature: Dict[tuple, Dict[str, Any]] = {}
    order: List[tuple] = []
    for candidate in candidates:
        normalized = _normalize_hfss_trial(candidate)
        if not normalized:
            continue
        signature = _hfss_trial_signature(normalized)
        if not signature:
            continue
        if signature not in by_signature:
            order.append(signature)
        by_signature[signature] = normalized

    compacted = [by_signature[signature] for signature in order if signature in by_signature]
    return compacted[-max(1, int(limit)) :]


def _load_hfss_trial_history(
    output_root: Path,
    state: Mapping[str, Any],
    previous_result_payload: Mapping[str, Any],
    *,
    limit: int = HFSS_TRIAL_HISTORY_LIMIT,
) -> List[Dict[str, Any]]:
    history = _append_hfss_trial_history(state.get("hfss_trial_history", []), limit=limit)
    previous_trial = _hfss_trial_from_result_payload(previous_result_payload, source="previous_result_payload")
    history = _append_hfss_trial_history(history, previous_trial, limit=limit)

    state_trial = _hfss_trial_from_result_payload(state, source="latest_runtime_state")
    history = _append_hfss_trial_history(history, state_trial, limit=limit)

    handoff_dir = output_root / ".metaclaw" / "handoffs"
    if handoff_dir.is_dir():
        by_stem = {}
        for suffix in ('.json', '.yml', '.yaml'):
            for candidate in handoff_dir.glob('antenna_design_result_*' + suffix):
                by_stem[candidate.stem] = candidate
        result_files = sorted(by_stem.values())[-limit * 3 :]
        for result_path in result_files:
            payload = _read_data_mapping(result_path)
            if not payload:
                continue
            payload.setdefault("result_file", str(result_path))
            artifact_trial = _hfss_trial_from_result_payload(
                payload,
                source="result_artifact",
                result_file=result_path,
            )
            history = _append_hfss_trial_history(history, artifact_trial, limit=limit)
    return history


def _param_sets_close(left: Mapping[str, Any], right: Mapping[str, Any], *, tolerance: float = 1e-6) -> bool:
    if not left or not right:
        return False
    shared_keys = set(left.keys()).intersection(right.keys())
    if not shared_keys:
        return False
    numeric_count = 0
    for key in shared_keys:
        left_value = _safe_optional_float(left.get(key))
        right_value = _safe_optional_float(right.get(key))
        if left_value is None or right_value is None:
            continue
        numeric_count += 1
        if abs(left_value - right_value) > tolerance:
            return False
    return numeric_count > 0


def _seed_matches_measured_trial(
    params: Mapping[str, Any],
    history: List[Mapping[str, Any]],
    *,
    tolerance: float = 1e-6,
) -> bool:
    if not params:
        return False
    for trial in history:
        trial_params = trial.get("params") if isinstance(trial.get("params"), Mapping) else {}
        if trial_params and _param_sets_close(params, trial_params, tolerance=tolerance):
            return True
    return False


def _clamp_revision_param(key: str, value: float, requirements: Mapping[str, Any], best_params: Mapping[str, Any]) -> float:
    constraints = requirements.get("constraints") if isinstance(requirements.get("constraints"), Mapping) else {}
    board_length = _safe_float(
        best_params.get("board_length_mm"),
        _safe_float(constraints.get("board_length_mm"), 50.0),
    )
    max_height = _safe_float(
        constraints.get("max_height_mm"),
        max(_safe_float(best_params.get("radiator_height_mm"), 8.0), 1.0),
    )
    min_gap = _safe_float(constraints.get("minimum_gap_mm"), 0.15)
    min_trace = _safe_float(constraints.get("minimum_trace_width_mm"), 0.15)
    target_path = _safe_float(best_params.get("target_resonant_path_mm"), 18.0)
    bounds = {
        "feed_gap_mm": (min_gap * 2.0, min(board_length * 0.12, 3.0)),
        "trace_width_mm": (min_trace, 2.0),
        "ground_clearance_mm": (max(1.5, min_gap * 4.0), board_length * 0.45),
        "matching_stub_length_mm": (0.25, board_length * 0.5),
        "radiator_height_mm": (0.5, max_height),
        "fan_angle_deg": (35.0, 120.0),
        "resonant_path_mm": (target_path * 0.70, min(board_length * 0.90, target_path * 1.40)),
    }
    if key not in bounds:
        return value
    low, high = bounds[key]
    return min(high, max(low, value))


def _coordinate_search_seed(
    requirements: Mapping[str, Any],
    anchor_params: Mapping[str, Any],
    history: List[Mapping[str, Any]],
) -> Dict[str, Any]:
    if not isinstance(anchor_params, Mapping) or not anchor_params:
        return {}
    for scale in (1.0, 1.5, 2.0, 0.5):
        for key, base_delta in HFSS_COORDINATE_SEARCH_STEPS:
            base_value = _safe_optional_float(anchor_params.get(key))
            if base_value is None:
                continue
            candidate = dict(anchor_params)
            proposed = _clamp_revision_param(key, base_value + base_delta * scale, requirements, anchor_params)
            if abs(proposed - base_value) <= 1e-9:
                continue
            candidate[key] = proposed
            rounded = {name: round(value, 6) if isinstance(value, float) else value for name, value in candidate.items()}
            if not _seed_matches_measured_trial(rounded, history):
                return rounded
    return {}


def _opposite_recovery_seed(
    requirements: Mapping[str, Any],
    best_known_params: Mapping[str, Any],
    failed_params: Mapping[str, Any],
    *,
    step_scale: float = 0.5,
) -> Dict[str, Any]:
    if not isinstance(best_known_params, Mapping) or not isinstance(failed_params, Mapping):
        return {}
    tunable_keys = {
        "feed_gap_mm",
        "trace_width_mm",
        "ground_clearance_mm",
        "matching_stub_length_mm",
        "radiator_height_mm",
        "fan_angle_deg",
        "resonant_path_mm",
    }
    scale = max(0.05, min(1.0, float(step_scale)))
    seed = dict(best_known_params)
    changed = False
    for key in tunable_keys:
        best_value = _safe_optional_float(best_known_params.get(key))
        failed_value = _safe_optional_float(failed_params.get(key))
        if best_value is None or failed_value is None:
            continue
        delta = failed_value - best_value
        if abs(delta) <= 1e-9:
            continue
        proposed = best_value - delta * scale
        seed[key] = _clamp_revision_param(key, proposed, requirements, best_known_params)
        changed = True
    if not changed:
        return {}
    return {key: round(value, 6) if isinstance(value, float) else value for key, value in seed.items()}


def _momentum_recovery_seed(
    requirements: Mapping[str, Any],
    current_params: Mapping[str, Any],
    anchor_params: Mapping[str, Any],
    *,
    step_scale: float = 0.5,
) -> Dict[str, Any]:
    if not isinstance(current_params, Mapping) or not isinstance(anchor_params, Mapping):
        return {}
    tunable_keys = {
        "feed_gap_mm",
        "trace_width_mm",
        "ground_clearance_mm",
        "matching_stub_length_mm",
        "radiator_height_mm",
        "fan_angle_deg",
        "resonant_path_mm",
    }
    scale = max(0.05, min(1.0, float(step_scale)))
    seed = dict(current_params)
    changed = False
    for key in tunable_keys:
        current_value = _safe_optional_float(current_params.get(key))
        anchor_value = _safe_optional_float(anchor_params.get(key))
        if current_value is None or anchor_value is None:
            continue
        delta = current_value - anchor_value
        if abs(delta) <= 1e-9:
            continue
        proposed = current_value + delta * scale
        seed[key] = _clamp_revision_param(key, proposed, requirements, current_params)
        changed = True
    if not changed:
        return {}
    return {key: round(value, 6) if isinstance(value, float) else value for key, value in seed.items()}


def load_latest_revision_seed(output_root: Path = REPO_ROOT) -> Dict[str, Any]:
    state = load_latest_antenna_state(output_root)
    revision_plan = state.get("hfss_revision_plan") if isinstance(state.get("hfss_revision_plan"), Mapping) else {}
    next_params = revision_plan.get("next_params") if isinstance(revision_plan.get("next_params"), Mapping) else {}
    best = state.get("best_iteration") if isinstance(state.get("best_iteration"), Mapping) else {}
    revision_source = state.get("revision_source") if isinstance(state.get("revision_source"), Mapping) else {}
    best_metrics = best.get("metrics") if isinstance(best.get("metrics"), Mapping) else {}
    best_params = best.get("params") if isinstance(best.get("params"), Mapping) else {}
    state_best_known = state.get("hfss_best_known") if isinstance(state.get("hfss_best_known"), Mapping) else {}
    previous_result_payload = _read_data_mapping(revision_source.get("previous_result_file"))
    current_result_payload = _read_data_mapping(state.get("result_file"))
    trial_history = _load_hfss_trial_history(output_root, state, previous_result_payload)
    previous_best_known = _best_known_from_result_payload(previous_result_payload)
    current_best_known = {
        "params": dict(best_params),
        "metrics": dict(best_metrics),
        "handoff_file": state.get("handoff_file", ""),
        "result_file": state.get("result_file", ""),
        "pyaedt_script_file": state.get("pyaedt_script_file", ""),
        "project_file": (
            state.get("hfss_execution_result", {}).get("readback", {}).get("project_path")
            if isinstance(state.get("hfss_execution_result"), Mapping)
            and isinstance(state.get("hfss_execution_result", {}).get("readback"), Mapping)
            else ""
        ),
        "source": "latest_state",
    }
    best_known = _select_best_known_hfss(state_best_known, current_best_known, previous_best_known)
    previous_metrics = best_metrics
    retry_after_failure = False
    seed_source = "hfss_revision_plan.next_params"
    seed_params = next_params
    reason = str(revision_plan.get("reason", "") or "")
    stalled_axis = ""
    stalled_axis_outcome: Dict[str, Any] = {}
    metric_delta = state.get("hfss_metric_delta") if isinstance(state.get("hfss_metric_delta"), Mapping) else {}
    s11_delta = (
        metric_delta.get("deltas", {}).get("s11_db")
        if isinstance(metric_delta.get("deltas"), Mapping)
        and isinstance(metric_delta.get("deltas", {}).get("s11_db"), Mapping)
        else {}
    )
    if seed_params and s11_delta.get("trend") == "regressed" and best_known:
        recovery_requirements = (
            current_result_payload.get("requirements")
            if isinstance(current_result_payload.get("requirements"), Mapping)
            else previous_result_payload.get("requirements") if isinstance(previous_result_payload.get("requirements"), Mapping) else {}
        )
        if recovery_requirements:
            repeated_recovery = (
                revision_plan.get("revision_basis") == "best_known_regression_recovery"
                or _param_sets_close(seed_params, best_params)
            )
            if repeated_recovery:
                opposite_seed = _opposite_recovery_seed(
                    recovery_requirements,
                    best_known.get("params", {}),
                    best_params,
                    step_scale=0.5,
                )
                if opposite_seed:
                    seed_params = opposite_seed
                    seed_source = "best_known_opposite_recovery"
                    reason = (
                        "Previous best-known recovery branch also regressed. "
                        "Exploring a bounded opposite branch around the best known HFSS geometry instead of repeating the failed recovery seed."
                    )
            else:
                recovery_plan = _hfss_acceptance_plan(
                    recovery_requirements,
                    best_known.get("params", {}),
                    best_known.get("metrics", {}),
                    reference_params=best_known.get("params", {}),
                    step_scale=0.5,
                    revision_basis="best_known_regression_recovery",
                )
                recovery_params = (
                    recovery_plan.get("next_params")
                    if isinstance(recovery_plan.get("next_params"), Mapping)
                    else {}
                )
                if recovery_params:
                    seed_params = recovery_params
                    seed_source = "best_known_regression_recovery"
                    reason = str(recovery_plan.get("reason", reason) or reason)
    elif seed_params and s11_delta.get("trend") == "improved":
        recovery_requirements = (
            current_result_payload.get("requirements")
            if isinstance(current_result_payload.get("requirements"), Mapping)
            else previous_result_payload.get("requirements") if isinstance(previous_result_payload.get("requirements"), Mapping) else {}
        )
        prior_best = revision_source.get("best_known") if isinstance(revision_source.get("best_known"), Mapping) else {}
        prior_best_params = prior_best.get("params") if isinstance(prior_best.get("params"), Mapping) else {}
        prior_seed_source = revision_source.get("seed_source")
        if (
            recovery_requirements
            and prior_best_params
            and prior_seed_source in {"best_known_opposite_recovery", "best_known_momentum"}
        ):
            momentum_seed = _momentum_recovery_seed(
                recovery_requirements,
                best_params,
                prior_best_params,
                step_scale=0.5,
            )
            if momentum_seed:
                seed_params = momentum_seed
                seed_source = "best_known_momentum"
                reason = (
                    "The bounded recovery branch improved real HFSS S11. "
                    "Continuing a smaller momentum step from the new best geometry instead of returning to the previously regressed direction."
                )
        elif (
            recovery_requirements
            and prior_best_params
            and prior_seed_source in {"trial_history_coordinate_search", "trial_history_coordinate_momentum"}
        ):
            if _is_strictly_better_hfss_metric(best_metrics, prior_best.get("metrics")):
                coordinate_momentum_seed = _momentum_recovery_seed(
                    recovery_requirements,
                    best_params,
                    prior_best_params,
                    step_scale=1.0,
                )
                if coordinate_momentum_seed and not _seed_matches_measured_trial(coordinate_momentum_seed, trial_history):
                    seed_params = coordinate_momentum_seed
                    seed_source = "trial_history_coordinate_momentum"
                    reason = (
                        "The last coordinate-search probe produced a new best real HFSS S11, so the next run continues "
                        "the same single-axis direction from the new best measured geometry before mixing in another parameter."
                    )
            else:
                reason = (
                    "The last coordinate-search probe recovered or tied the best-known real HFSS S11 without improving it; "
                    "continuing coordinate search around the best measured geometry instead of adding momentum."
                )
    exploratory_regression = (
        seed_params
        and s11_delta.get("trend") == "regressed"
        and revision_source.get("seed_source") in {"best_known_momentum", "trial_history_coordinate_search", "trial_history_coordinate_momentum"}
    )
    coordinate_followup = (
        seed_params
        and revision_source.get("seed_source") in {"trial_history_coordinate_search", "trial_history_coordinate_momentum"}
        and seed_source != "trial_history_coordinate_momentum"
        and state.get("status") == "hfss_revision_required"
    )
    duplicate_seed = _seed_matches_measured_trial(seed_params, trial_history) if seed_params else False
    if seed_params and best_known and trial_history and (exploratory_regression or coordinate_followup or duplicate_seed):
        coordinate_requirements = (
            current_result_payload.get("requirements")
            if isinstance(current_result_payload.get("requirements"), Mapping)
            else previous_result_payload.get("requirements") if isinstance(previous_result_payload.get("requirements"), Mapping) else {}
        )
        coordinate_seed = _coordinate_search_seed(
            coordinate_requirements,
            best_known.get("params", {}),
            trial_history,
        )
        if coordinate_seed:
            previous_seed_source = seed_source
            last_seed_source = str(revision_source.get("seed_source") or previous_seed_source)
            if exploratory_regression:
                source_previous_metrics = (
                    revision_source.get("previous_metrics")
                    if isinstance(revision_source.get("previous_metrics"), Mapping)
                    else {}
                )
                stalled_axis_outcome = _axis_outcome_metadata(
                    best_params,
                    best_known.get("params", {}) if isinstance(best_known.get("params"), Mapping) else {},
                    source_previous_metrics,
                    best_metrics,
                    seed_source=last_seed_source,
                )
                stalled_axis = str(stalled_axis_outcome.get("primary_axis", "") or "")
            seed_params = coordinate_seed
            seed_source = "trial_history_coordinate_search"
            if exploratory_regression:
                reason = (
                    "The last exploratory HFSS seed regressed, so the next run uses a one-parameter coordinate-search probe "
                    "around the best measured geometry instead of continuing the same branch. "
                    f"Last seed source: {last_seed_source}; replaced pending seed source: {previous_seed_source}."
                )
            elif coordinate_followup:
                reason = (
                    reason.rstrip(". ")
                    + ". The last coordinate-search HFSS probe still failed acceptance, so the next run advances to another "
                    "unmeasured one-parameter probe around the best measured geometry. "
                    f"Last seed source: {last_seed_source}; replaced pending seed source: {previous_seed_source}."
                )
            else:
                reason = (
                    "The proposed HFSS revision seed matches an already measured trial, so the next run uses a fresh "
                    "coordinate-search probe around the best measured geometry. "
                    f"Last seed source: {last_seed_source}; replaced pending seed source: {previous_seed_source}."
                )
    if not seed_params and state.get("status") == "hfss_execution_failed":
        revision_source_params = (
            revision_source.get("params")
            if isinstance(revision_source.get("params"), Mapping)
            else {}
        )
        source_previous_metrics = (
            revision_source.get("previous_metrics")
            if isinstance(revision_source.get("previous_metrics"), Mapping)
            else {}
        )
        previous_metrics = source_previous_metrics or best_metrics
        seed_params = best_params or revision_source_params
        seed_source = "best_iteration.params_after_execution_failure" if best_params else "revision_source.params_after_execution_failure"
        retry_after_failure = bool(seed_params)
        if retry_after_failure:
            source_reason = str(revision_source.get("reason", "") or "")
            reason = (
                "Retrying the last executable HFSS seed after a solver execution failure. "
                "The next run should regenerate the solver setup around that same geometry. "
                + source_reason
            ).strip()
    if not seed_params:
        return {
            "success": False,
            "message": "No stored HFSS revision seed is available.",
            "state_file": str(output_root / ".metaclaw" / "runtime" / "antenna_design_state.yaml"),
        }
    return {
        "success": True,
        "params": dict(seed_params),
        "previous_metrics": dict(previous_metrics),
        "previous_status": state.get("status"),
        "previous_handoff_file": state.get("handoff_file"),
        "previous_result_file": state.get("result_file"),
        "previous_pyaedt_script_file": state.get("pyaedt_script_file"),
        "previous_project_file": (
            state.get("hfss_execution_result", {}).get("readback", {}).get("project_path")
            if isinstance(state.get("hfss_execution_result"), Mapping)
            and isinstance(state.get("hfss_execution_result", {}).get("readback"), Mapping)
            else ""
        ),
        "state_file": str(output_root / ".metaclaw" / "runtime" / "antenna_design_state.yaml"),
        "reason": reason,
        "seed_source": seed_source,
        "retry_after_failure": retry_after_failure,
        "previous_params": dict(best_params),
        "best_known": dict(best_known),
        "trial_history": trial_history,
        "stalled_axis": stalled_axis,
        "stalled_axis_outcome": stalled_axis_outcome,
    }


def build_hfss_formulation(requirements: Mapping[str, Any], params: Mapping[str, float]) -> Dict[str, Any]:
    f = float(params["frequency_ghz"])
    lam0 = wavelength_mm(f)
    span = max(float(requirements["target_bands"][0].get("span_ghz", f * 0.05)), 0.05)
    start = max(0.1, f - span / 2.0)
    stop = f + span / 2.0
    max_dim = max(float(params.get("board_length_mm", 0.0)), float(params.get("board_width_mm", 0.0)))
    fraunhofer_mm = 2.0 * max_dim * max_dim / max(lam0, 1e-9)

    return {
        "solver": {
            "engine": "hfss",
            "solution_type": "Terminal",
            "adaptive_frequency_ghz": f,
            "max_delta_s": 0.02,
            "basis_order": "mixed",
        },
        "excitation_port": {
            "type": "lumped_port",
            "impedance_ohm": float(requirements["constraints"]["feed_impedance_ohm"]),
            "integration_line": "signal_conductor_to_ground_reference",
            "port_plane": "feed_gap_cross_section",
            "deembed": False,
            "acceptance_checks": [
                "Port touches signal conductor and ground reference.",
                "Port rectangle is small relative to wavelength but resolves feed gap.",
                "Only one intended driven terminal is excited unless a MIMO topology is requested.",
            ],
            "formula": "S11 = (Zin - Z0) / (Zin + Z0), Z0 = 50 ohm",
        },
        "waveform": {
            "type": "frequency_domain_sinusoidal",
            "normalization": "1 W accepted-power reference for gain reports",
            "sweep": {
                "kind": "interpolating",
                "start_ghz": round(start, 4),
                "stop_ghz": round(stop, 4),
                "points": 161,
            },
        },
        "boundaries": {
            "airbox_padding_mm": round(max(lam0 / 4.0, 10.0), 3),
            "outer_boundary": "radiation",
            "ground_reference": "finite_conductive_ground_plane",
            "open_region_rule": "radiation boundary at least lambda0/4 away from radiator when practical",
        },
        "near_field": {
            "definition": "Complex E and H solved on the adaptive FEM mesh; optional sampled planes near feed, radiator, and ground edge.",
            "requested_reports": ["E_mag_near_feed", "surface_current_on_radiator", "current_density_on_ground"],
        },
        "far_field": {
            "definition": "HFSS transforms equivalent currents on the radiation boundary to the r -> infinity field.",
            "measurement_rule": "Physical far-field distance R >= 2*D^2/lambda0.",
            "fraunhofer_distance_mm": round(fraunhofer_mm, 3),
            "requested_reports": ["realized_gain_3d", "gain_theta_phi_cuts", "radiation_efficiency", "front_back_ratio"],
        },
        "mesh": {
            "initial_max_length_mm": round(lam0 / 15.0, 3),
            "feed_gap_refinement_mm": round(max(float(requirements["constraints"]["minimum_gap_mm"]) / 2.0, 0.05), 3),
            "metal_edge_refinement": True,
        },
        "outputs": ["S11_dB", "VSWR", "Zin", "realized_gain_dBi", "radiation_efficiency", "far_field_patterns"],
    }


def _check_manufacturing(requirements: Mapping[str, Any], params: Mapping[str, float]) -> List[str]:
    constraints = requirements["constraints"]
    warnings: List[str] = []
    if float(params.get("trace_width_mm", 0.0)) < float(constraints["minimum_trace_width_mm"]):
        warnings.append("trace_width_mm below minimum fabrication rule")
    if float(params.get("feed_gap_mm", 0.0)) < float(constraints["minimum_gap_mm"]):
        warnings.append("feed_gap_mm below minimum fabrication rule")
    if float(params.get("radiator_height_mm", 0.0)) > float(constraints["max_height_mm"]):
        warnings.append("radiator_height_mm exceeds max_height_mm")
    if float(params.get("resonant_path_mm", 0.0)) > float(constraints["board_length_mm"]) * 1.2:
        warnings.append("resonant_path_mm may not fit board without folding")
    return warnings


def _estimate_iteration_metrics(requirements: Mapping[str, Any], params: Mapping[str, float]) -> Dict[str, Any]:
    f_target = float(params["frequency_ghz"])
    path = max(float(params.get("resonant_path_mm", params["target_resonant_path_mm"])), 1e-6)
    target_path = float(params["target_resonant_path_mm"])
    estimated_resonance = f_target * target_path / path
    ratio_error = abs(math.log(max(estimated_resonance, 1e-6) / f_target))
    match_quality = math.exp(-(ratio_error**2) / (2 * 0.10**2))
    s11_db = -6.0 - 24.0 * match_quality
    bandwidth = max(0.025, f_target * (0.018 + 0.035 * match_quality))
    family = str(requirements["template"]["family"])
    form_bonus = 0.4 if "fan" in family else 0.0
    height_bonus = min(float(params.get("radiator_height_mm", 0.0)) / 10.0, 0.8)
    gain_dbi = 1.0 + 2.2 * match_quality + form_bonus + height_bonus
    efficiency = min(0.92, 0.45 + 0.35 * match_quality + (0.08 if float(requirements["constraints"]["substrate_loss_tangent"]) < 0.005 else 0.0))

    return {
        "source": "analytical_proxy_not_hfss",
        "estimated_resonance_ghz": round(estimated_resonance, 4),
        "s11_db": round(s11_db, 2),
        "bandwidth_ghz": round(bandwidth, 4),
        "realized_gain_dbi": round(gain_dbi, 2),
        "radiation_efficiency": round(efficiency, 3),
        "hfss_required_for_signoff": True,
    }


def _score(metrics: Mapping[str, Any]) -> float:
    s11_score = max(0.0, min(35.0, -float(metrics.get("s11_db", 0.0))))
    bw_score = float(metrics.get("bandwidth_ghz", 0.0)) * 8.0
    gain_score = float(metrics.get("realized_gain_dbi", 0.0)) * 2.0
    eff_score = float(metrics.get("radiation_efficiency", 0.0)) * 10.0
    return round(s11_score + bw_score + gain_score + eff_score, 4)


def _revise_params(requirements: Mapping[str, Any], params: Mapping[str, float], metrics: Mapping[str, Any]) -> Dict[str, Any]:
    revised = dict(params)
    f_target = float(params["frequency_ghz"])
    estimated = float(metrics["estimated_resonance_ghz"])
    reason: List[str] = []

    if estimated > f_target * 1.015:
        scale = min(1.12, estimated / f_target)
        revised["resonant_path_mm"] = float(params.get("resonant_path_mm", params["target_resonant_path_mm"])) * scale
        reason.append("Estimated resonance is high; lengthened resonant path.")
    elif estimated < f_target * 0.985:
        scale = max(0.88, estimated / f_target)
        revised["resonant_path_mm"] = float(params.get("resonant_path_mm", params["target_resonant_path_mm"])) * scale
        reason.append("Estimated resonance is low; shortened resonant path.")
    else:
        revised["feed_gap_mm"] = max(float(requirements["constraints"]["minimum_gap_mm"]) * 2.0, float(params.get("feed_gap_mm", 0.6)) * 0.92)
        revised["matching_stub_length_mm"] = float(params.get("matching_stub_length_mm", 1.0)) * 1.04
        reason.append("Resonance is close; adjusted feed coupling and matching stub.")

    family = str(requirements["template"]["family"])
    if "fan" in family:
        revised["fan_angle_deg"] = min(110.0, float(params.get("fan_angle_deg", 70.0)) + 5.0)
        reason.append("Preserved fan appearance while increasing aperture angle.")
    if "3d" in family:
        revised["radiator_height_mm"] = min(
            float(requirements["constraints"]["max_height_mm"]),
            float(params.get("radiator_height_mm", 1.0)) * 1.05,
        )
        reason.append("Maintained 3D form within height constraint.")

    return {"params": revised, "reason": " ".join(reason)}


def _scaled_revision_value(base_value: float, proposed_value: float, step_scale: float) -> float:
    scale = max(0.0, min(1.0, float(step_scale)))
    return base_value + (proposed_value - base_value) * scale


def _blend_revision_params(base: Mapping[str, float], proposed: Mapping[str, Any], step_scale: float) -> Dict[str, Any]:
    if step_scale >= 0.999:
        return dict(proposed)
    blended: Dict[str, Any] = dict(proposed)
    for key, proposed_value in proposed.items():
        base_value = _safe_optional_float(base.get(key))
        numeric_proposed = _safe_optional_float(proposed_value)
        if base_value is not None and numeric_proposed is not None:
            blended[key] = _scaled_revision_value(base_value, numeric_proposed, step_scale)
    return blended


def _hfss_acceptance_plan(
    requirements: Mapping[str, Any],
    params: Mapping[str, Any],
    metrics: Mapping[str, Any],
    *,
    reference_params: Optional[Mapping[str, Any]] = None,
    step_scale: float = 1.0,
    revision_basis: str = "current_hfss_result",
) -> Dict[str, Any]:
    target_band = requirements.get("target_bands", [{}])[0] if isinstance(requirements.get("target_bands"), list) else {}
    target_freq = _safe_float(params.get("frequency_ghz"), _safe_float(target_band.get("center_ghz"), 2.45))
    target_span = max(0.05, _safe_float(target_band.get("span_ghz"), target_freq * 0.05))
    resonance = _safe_float(metrics.get("estimated_resonance_ghz"), target_freq)
    s11_db = _safe_float(metrics.get("s11_db"), 0.0)
    bandwidth = _safe_float(metrics.get("bandwidth_ghz"), 0.0)
    checks = [
        {
            "id": "s11_match",
            "status": "passed" if s11_db <= -10.0 else "failed",
            "measured": round(s11_db, 4),
            "target": "<= -10 dB",
        },
        {
            "id": "bandwidth",
            "status": "passed" if bandwidth >= target_span else "failed",
            "measured": round(bandwidth, 6),
            "target": f">= {target_span:.6g} GHz",
        },
        {
            "id": "resonance_alignment",
            "status": "passed" if abs(resonance - target_freq) <= target_span / 2.0 else "review",
            "measured": round(resonance, 6),
            "target": f"{target_freq:.6g} GHz +/- {target_span / 2.0:.6g} GHz",
        },
    ]
    accepted = all(check["status"] == "passed" for check in checks[:2])
    base_input = reference_params if isinstance(reference_params, Mapping) and reference_params else params
    base_params = {k: _safe_float(v, 0.0) for k, v in base_input.items()}
    revision = _revise_params(requirements, base_params, metrics)
    revised_params = _blend_revision_params(base_params, revision.get("params", {}), step_scale)
    reason = str(revision.get("reason") or "")
    if s11_db > -10.0:
        min_gap = _safe_float(requirements.get("constraints", {}).get("minimum_gap_mm"), 0.2)
        board_length = _safe_float(base_params.get("board_length_mm"), _safe_float(requirements.get("constraints", {}).get("board_length_mm"), 50.0))
        base_feed_gap = _safe_float(base_params.get("feed_gap_mm"), 0.6)
        base_stub = _safe_float(base_params.get("matching_stub_length_mm"), 1.0)
        base_ground_clearance = _safe_float(base_params.get("ground_clearance_mm"), 4.5)
        proposed_feed_gap = max(min_gap * 2.0, base_feed_gap * 0.88)
        proposed_stub = base_stub * 1.12
        proposed_ground_clearance = min(
            board_length * 0.45,
            max(6.0, base_ground_clearance * 1.2),
        )
        revised_params["feed_gap_mm"] = _scaled_revision_value(base_feed_gap, proposed_feed_gap, step_scale)
        revised_params["matching_stub_length_mm"] = _scaled_revision_value(base_stub, proposed_stub, step_scale)
        revised_params["ground_clearance_mm"] = min(
            board_length * 0.45,
            _scaled_revision_value(base_ground_clearance, proposed_ground_clearance, step_scale),
        )
        reason = (
            reason
            + " HFSS S11 is above the -10 dB target; tightened feed coupling, lengthened the matching stub, and increased the radiator ground keepout."
        ).strip()
    if bandwidth < target_span:
        base_trace = _safe_float(base_params.get("trace_width_mm"), 0.9)
        proposed_trace = min(2.0, base_trace * 1.08)
        revised_params["trace_width_mm"] = _scaled_revision_value(base_trace, proposed_trace, step_scale)
        reason = (reason + " HFSS bandwidth is below the requested band span; widened the radiator trace within the current process envelope.").strip()
    if step_scale < 0.999:
        reason = (
            reason
            + f" Revision step scale {step_scale:.3g} was used from basis {revision_basis} to avoid continuing a regressed HFSS branch."
        ).strip()
    rounded_params = {key: round(value, 6) if isinstance(value, float) else value for key, value in revised_params.items()}
    return {
        "accepted_for_fabrication": accepted,
        "status": "hfss_passed" if accepted else "hfss_revision_required",
        "checks": checks,
        "next_params": {} if accepted else rounded_params,
        "reason": "HFSS checks passed." if accepted else reason,
        "revision_basis": revision_basis,
        "step_scale": round(float(step_scale), 6),
    }


def _compare_hfss_metrics(previous: Mapping[str, Any], current: Mapping[str, Any]) -> Dict[str, Any]:
    fields = (
        ("s11_db", "dB", "lower_is_better"),
        ("bandwidth_ghz", "GHz", "higher_is_better"),
        ("estimated_resonance_ghz", "GHz", "target_alignment"),
    )
    deltas: Dict[str, Any] = {}
    for key, unit, direction in fields:
        previous_value = _safe_optional_float(previous.get(key))
        current_value = _safe_optional_float(current.get(key))
        if previous_value is None or current_value is None:
            continue
        delta = current_value - previous_value
        if direction == "lower_is_better":
            trend = "improved" if delta < 0 else "regressed" if delta > 0 else "unchanged"
        elif direction == "higher_is_better":
            trend = "improved" if delta > 0 else "regressed" if delta < 0 else "unchanged"
        else:
            trend = "changed" if delta else "unchanged"
        deltas[key] = {
            "previous": round(previous_value, 6),
            "current": round(current_value, 6),
            "delta": round(delta, 6),
            "unit": unit,
            "trend": trend,
        }
    return {
        "success": bool(deltas),
        "deltas": deltas,
    }


def _update_checklist(
    checklist: List[Mapping[str, Any]],
    requirements: Mapping[str, Any],
    params: Mapping[str, float],
    hfss_formulation: Mapping[str, Any],
    warnings: List[str],
) -> List[Dict[str, Any]]:
    updated = [dict(item) for item in checklist]
    for item in updated:
        item_id = item["id"]
        if item_id in {"wifi_band", "hfss_formulation", "excitation_port", "waveform_sweep", "near_far_fields", "revision_policy"}:
            item["status"] = "ready_for_hfss"
            item["evidence"] = "Formulated in the generated HFSS payload and iteration plan."
        if item_id == "manufacturing_rules":
            item["status"] = "blocked" if warnings else "ready_for_hfss"
            item["evidence"] = "; ".join(warnings) if warnings else "No deterministic rule violations in seed geometry."
        if item_id == "fan_appearance":
            item["status"] = "ready_for_user_review" if "fan" in str(requirements["template"]["family"]) else "blocked"
            item["evidence"] = f"Template: {requirements['template']['label']}"
        if item_id == "three_dimensional":
            height = float(params.get("radiator_height_mm", 0.0))
            item["status"] = "ready_for_hfss" if height > float(requirements["constraints"]["substrate_thickness_mm"]) else "blocked"
            item["evidence"] = f"Radiator height {height:.3f} mm."
    return updated


def _trace_step(step: str, status: str, description: str, **extra: Any) -> Dict[str, Any]:
    payload = {
        "step": step,
        "status": status,
        "description": description,
        "timestamp": _now_iso(),
    }
    payload.update(extra)
    return payload


def _upsert_trace_step(result: Dict[str, Any], step: str, status: str, description: str, **extra: Any) -> None:
    trace = result.setdefault("workflow_trace", [])
    if not isinstance(trace, list):
        result["workflow_trace"] = []
        trace = result["workflow_trace"]
    for item in reversed(trace):
        if isinstance(item, dict) and item.get("step") == step:
            item["status"] = status
            item["description"] = description
            item["timestamp"] = _now_iso()
            item.update(extra)
            return
    trace.append(_trace_step(step, status, description, **extra))


def _tail_text(value: Any, max_chars: int = 4000) -> str:
    text = str(value or "")
    if len(text) <= max_chars:
        return text
    return text[-max_chars:]


def _parse_numeric_token(value: Any) -> Optional[float]:
    text = str(value or "").strip().replace("\ufeff", "")
    if not text:
        return None
    match = re.match(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?", text)
    if not match:
        return None
    return _safe_float(match.group(0), 0.0)


def _unit_scale_from_touchstone(unit: str) -> float:
    normalized = unit.strip().lower()
    if normalized == "hz":
        return 1e-9
    if normalized == "khz":
        return 1e-6
    if normalized == "mhz":
        return 1e-3
    if normalized == "ghz":
        return 1.0
    return 1.0


def _s_param_to_db(value_a: float, value_b: float, fmt: str) -> float:
    normalized = fmt.strip().lower()
    if normalized == "db":
        return value_a
    if normalized == "ma":
        return 20.0 * math.log10(max(abs(value_a), 1e-15))
    if normalized == "ri":
        magnitude = math.hypot(value_a, value_b)
        return 20.0 * math.log10(max(magnitude, 1e-15))
    return value_a


def parse_touchstone_metrics(path: Path) -> Dict[str, Any]:
    file_path = Path(path)
    freq_unit = "ghz"
    data_format = "ma"
    rows: List[Dict[str, float]] = []
    try:
        lines = file_path.read_text(encoding="utf-8", errors="replace").splitlines()
    except Exception as exc:
        return {"success": False, "file": str(file_path), "message": f"Could not read Touchstone file: {exc}"}

    for raw_line in lines:
        line = raw_line.split("!", 1)[0].strip()
        if not line:
            continue
        if line.startswith("#"):
            parts = line[1:].lower().split()
            for unit in ("hz", "khz", "mhz", "ghz"):
                if unit in parts:
                    freq_unit = unit
                    break
            for fmt in ("db", "ma", "ri"):
                if fmt in parts:
                    data_format = fmt
                    break
            continue
        values = [_parse_numeric_token(item) for item in line.split()]
        numeric = [value for value in values if value is not None]
        if len(numeric) < 3:
            continue
        rows.append(
            {
                "frequency_ghz": numeric[0] * _unit_scale_from_touchstone(freq_unit),
                "s11_db": _s_param_to_db(float(numeric[1]), float(numeric[2]), data_format),
            }
        )

    return _summarize_s11_rows(rows, source_file=file_path, source_type="touchstone")


def parse_hfss_csv_metrics(path: Path) -> Dict[str, Any]:
    file_path = Path(path)
    rows: List[Dict[str, float]] = []
    try:
        with file_path.open("r", encoding="utf-8", errors="replace", newline="") as handle:
            reader = csv.reader(handle)
            header: List[str] = []
            for raw_row in reader:
                row = [cell.strip() for cell in raw_row]
                numeric = [_parse_numeric_token(cell) for cell in row]
                numeric_values = [value for value in numeric if value is not None]
                if len(numeric_values) < 2:
                    if row and any(cell for cell in row):
                        header = row
                    continue
                freq = numeric_values[0]
                if header and "mhz" in " ".join(header).lower():
                    freq *= 1e-3
                elif header and "hz" in " ".join(header).lower() and "ghz" not in " ".join(header).lower():
                    freq *= 1e-9
                rows.append({"frequency_ghz": freq, "s11_db": numeric_values[1]})
    except Exception as exc:
        return {"success": False, "file": str(file_path), "message": f"Could not read HFSS CSV file: {exc}"}

    return _summarize_s11_rows(rows, source_file=file_path, source_type="csv")


def _summarize_s11_rows(rows: List[Mapping[str, float]], *, source_file: Path, source_type: str) -> Dict[str, Any]:
    clean_rows = [
        {"frequency_ghz": float(row["frequency_ghz"]), "s11_db": float(row["s11_db"])}
        for row in rows
        if math.isfinite(float(row.get("frequency_ghz", math.nan))) and math.isfinite(float(row.get("s11_db", math.nan)))
    ]
    if not clean_rows:
        return {"success": False, "file": str(source_file), "source_type": source_type, "message": "No numeric S11 rows found."}

    clean_rows.sort(key=lambda row: row["frequency_ghz"])
    best = min(clean_rows, key=lambda row: row["s11_db"])
    below = [row for row in clean_rows if row["s11_db"] <= -10.0]
    bandwidth = 0.0
    if below:
        bandwidth = max(row["frequency_ghz"] for row in below) - min(row["frequency_ghz"] for row in below)

    return {
        "success": True,
        "file": str(source_file),
        "source_type": source_type,
        "row_count": len(clean_rows),
        "metrics": {
            "source": f"hfss_export_{source_type}",
            "estimated_resonance_ghz": round(best["frequency_ghz"], 6),
            "s11_db": round(best["s11_db"], 4),
            "bandwidth_ghz": round(max(0.0, bandwidth), 6),
            "hfss_required_for_signoff": False,
        },
    }


def parse_hfss_export_metrics(readback: Mapping[str, Any]) -> Dict[str, Any]:
    exported = readback.get("exported_files") if isinstance(readback.get("exported_files"), list) else []
    candidates = [Path(str(path)) for path in exported]
    if readback.get("readback_file"):
        candidates.append(Path(str(readback["readback_file"])).parent)

    parsed: List[Dict[str, Any]] = []
    seen = set()
    for candidate in candidates:
        files: List[Path]
        if candidate.is_dir():
            files = list(candidate.glob("*.csv")) + list(candidate.glob("*.s?p"))
        else:
            files = [candidate]
        for file_path in files:
            key = str(file_path.resolve()) if file_path.exists() else str(file_path)
            if key in seen:
                continue
            seen.add(key)
            suffix = file_path.suffix.lower()
            if suffix == ".csv":
                result = parse_hfss_csv_metrics(file_path)
            elif re.fullmatch(r"\.s\d+p", suffix):
                result = parse_touchstone_metrics(file_path)
            else:
                continue
            if result.get("success"):
                parsed.append(result)

    if not parsed:
        return {
            "success": False,
            "message": "No parseable HFSS S-parameter exports found.",
            "parsed_files": [],
        }

    best = min(parsed, key=lambda item: float(item["metrics"]["s11_db"]))
    return {
        "success": True,
        "message": "Parsed HFSS exported S-parameter metrics.",
        "metrics": best["metrics"],
        "parsed_files": parsed,
    }


def _extract_hfss_readback(stdout: str) -> Dict[str, Any]:
    marker = "METACLAW_HFSS_READBACK="
    readback_file = ""
    for line in str(stdout or "").splitlines():
        text = line.strip()
        if text.startswith(marker):
            readback_file = text[len(marker) :].strip()
    if not readback_file:
        return {}

    path = Path(readback_file)
    payload: Dict[str, Any] = {"readback_file": str(path)}
    if not path.is_file():
        payload["readback_error"] = "Readback marker was emitted, but the file does not exist."
        return payload
    try:
        loaded = yaml_io.read_yaml(path)
    except Exception as exc:
        payload["readback_error"] = f"Could not parse HFSS readback YAML: {exc}"
        return payload
    if isinstance(loaded, dict):
        payload.update(loaded)
    else:
        payload["readback_error"] = "HFSS readback YAML did not contain an object."
    return payload


def validate_pyaedt_script(script_file: Path) -> Dict[str, Any]:
    script_path = Path(script_file)
    validation: Dict[str, Any] = {
        "success": False,
        "script_file": str(script_path),
        "checked_at": _now_iso(),
        "syntax_ok": False,
        "checks": [],
        "message": "",
    }
    try:
        source = script_path.read_text(encoding="utf-8")
    except Exception as exc:
        validation["message"] = f"Could not read generated PyAEDT script: {exc}"
        return validation

    semantic_checks = [
        ("imports_pyaedt", "from ansys.aedt.core import Desktop, Hfss" in source),
        ("defines_lumped_port", "lumped_port" in source or "lumped port" in source.lower()),
        ("defines_frequency_sweep", "create_linear_count_sweep" in source),
        ("defines_radiation_boundary", "assign_radiation" in source or "create_open_region" in source),
        ("supports_real_solve", "hfss.analyze(" in source),
        ("defines_reports", "create_report" in source),
        ("exports_reports", "export_report_to_file" in source and "export_results" in source),
        ("writes_readback", "METACLAW_HFSS_READBACK=" in source),
        ("saves_project", "save_project" in source),
        ("cleans_hfss_desktop", "release_desktop" in source and "close_projects=True" in source and "close_desktop=True" in source),
        ("captures_aedt_messages", "collect_aedt_messages" in source and "GetMessages" in source),
        ("unites_radiator_metal", "hfss.modeler.unite" in source and "united_radiator" in source),
        ("uses_partial_ground_keepout", "GROUND_CLEARANCE" in source and "partial_ground_with_radiator_keepout" in source),
        ("defines_explicit_planar_port_sheet", "explicit_planar_lumped_port_sheet" in source and "create_port_sheet=False" in source),
    ]
    validation["checks"] = [
        {"id": check_id, "status": "passed" if passed else "failed"}
        for check_id, passed in semantic_checks
    ]

    try:
        compile(source, str(script_path), "exec")
        validation["syntax_ok"] = True
    except SyntaxError as exc:
        validation["message"] = f"Generated PyAEDT script has a syntax error: {exc}"
        return validation
    except Exception as exc:
        validation["message"] = f"Generated PyAEDT script could not be compiled: {exc}"
        return validation

    failed = [check_id for check_id, passed in semantic_checks if not passed]
    if failed:
        validation["message"] = "Generated PyAEDT script is syntactically valid but missing checks: " + ", ".join(failed)
        return validation

    validation["success"] = True
    validation["message"] = "Generated PyAEDT script passed syntax and required HFSS handoff checks."
    return validation


def execute_pyaedt_script(
    script_file: Path,
    *,
    timeout_sec: int = 300,
    solve: bool = False,
    log: Optional[LogFn] = None,
) -> Dict[str, Any]:
    """Fail closed for the retired arbitrary-script HFSS execution path.

    Generated scripts remain useful review artifacts, but they are not a
    trustworthy solver contract: executing one would bypass canonical SimIR
    validation, hash binding, solver ownership, and retained evidence checks.
    The compatibility entry point is kept so stale callers receive a
    deterministic refusal instead of silently regaining launch authority.
    """

    script_path = Path(script_file)
    export_dir = script_path.parent / f"{script_path.stem}_exports"
    logger = log or (lambda _message: None)
    message = (
        "Direct execution of generated PyAEDT scripts is disabled. Translate "
        "the reviewed design into hash-bound SimIR and use the canonical HFSS runner."
    )
    logger(f"[antenna] {message}")
    return {
        "success": False,
        "status": "blocked",
        "stage": "legacy_generated_script_execution_blocked",
        "script_file": str(script_path),
        "export_dir": str(export_dir),
        "command": [],
        "requested_timeout_sec": int(timeout_sec),
        "solve_requested": bool(solve),
        "launch_attempted": False,
        "native_execution": False,
        "solver_execution_verified": False,
        "result_semantics_verified": False,
        "outcome_contract": failure_outcome("legacy_generated_script_execution_blocked"),
        "canonical_route": "hfss_simir",
        "message": message,
    }


def run_antenna_design_loop(
    description: str,
    *,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
    run_hfss: bool = False,
    hfss_available: bool = False,
    solve_hfss: bool = False,
    initial_params: Optional[Mapping[str, Any]] = None,
    revision_source: Optional[Mapping[str, Any]] = None,
    log: Optional[LogFn] = None,
    phase: Optional[PhaseFn] = None,
    output_root: Path = REPO_ROOT,
) -> Dict[str, Any]:
    logger = log or (lambda _message: None)
    phase_cb = phase or (lambda _phase, _detail, _progress: None)

    phase_cb("Requirements", "Parsing functional and RF requirements.", 0.05)
    logger("[antenna] Parsing user demand into RF, geometry, solver, and fabrication requirements.")
    requirements = parse_antenna_requirements(description, max_iterations=max_iterations)
    seed_params = derive_seed_parameters(requirements)
    params = _coerce_param_seed(seed_params, initial_params)
    iterations: List[Dict[str, Any]] = []
    trace: List[Dict[str, Any]] = [
        _trace_step("command_received", "completed", "User antenna design request received.", request=description),
        _trace_step("requirements_parsed", "completed", "Functional demands converted into a requirement checklist."),
        _trace_step("template_selected", "completed", "Selected a parametric antenna family.", template=requirements["template"]),
    ]
    seed_mode = "hfss_revision_seed" if isinstance(initial_params, Mapping) and initial_params else "derived_seed"
    if seed_mode == "hfss_revision_seed":
        trace.append(
            _trace_step(
                "revision_seed_loaded",
                "completed",
                "Loaded stored HFSS revision seed as the starting geometry.",
                source=(revision_source or {}).get("previous_handoff_file", ""),
            )
        )
        logger("[antenna] Loaded stored HFSS revision seed as the starting geometry.")

    best: Optional[Dict[str, Any]] = None
    hfss_formulation: Dict[str, Any] = {}
    warnings: List[str] = []

    for index in range(max(1, int(max_iterations))):
        iter_num = index + 1
        phase_cb("Planning", f"Antenna iteration {iter_num}/{max_iterations}.", 0.10 + 0.70 * (index / max(1, max_iterations)))
        logger(f"[antenna] Iteration {iter_num}/{max_iterations}: building HFSS formulation and revision checklist.")
        hfss_formulation = build_hfss_formulation(requirements, params)
        warnings = _check_manufacturing(requirements, params)
        metrics = _estimate_iteration_metrics(requirements, params)
        score = _score(metrics)
        iteration = {
            "iteration": iter_num,
            "params": {k: round(v, 6) if isinstance(v, float) else v for k, v in params.items()},
            "hfss_formulation": hfss_formulation,
            "rule_warnings": warnings,
            "metrics": metrics,
            "score": score,
            "accepted_for_fabrication": False,
            "status": "needs_hfss_validation",
            "seed_mode": seed_mode if index == 0 else "bounded_revision",
        }
        if best is None or score > float(best["score"]):
            best = iteration
        iterations.append(iteration)
        logger(
            "[antenna] Proxy result: "
            f"S11 {metrics['s11_db']} dB, resonance {metrics['estimated_resonance_ghz']} GHz, "
            f"gain {metrics['realized_gain_dbi']} dBi, score {score}."
        )
        if warnings:
            logger(f"[antenna] Rule warnings: {'; '.join(warnings)}")

        if index < max_iterations - 1:
            revision = _revise_params(requirements, params, metrics)
            params = revision["params"]
            logger(f"[antenna] Revision: {revision['reason']}")
            trace.append(
                _trace_step(
                    "iteration_revision",
                    "completed",
                    f"Prepared bounded revision after iteration {iter_num}.",
                    reason=revision["reason"],
                )
            )

    execute_hfss_after_write = False
    if run_hfss:
        trace.append(
            _trace_step(
                "hfss_execution",
                "blocked",
                "Direct generated-script execution is disabled; use the canonical hash-bound SimIR HFSS runner.",
            )
        )
        logger(
            "[antenna] HFSS launch request retained as intent only; direct generated-script execution is disabled."
        )
    else:
        trace.append(
            _trace_step("hfss_execution", "not_requested", "Generated HFSS-ready formulation without starting a solve.")
        )

    checklist = _update_checklist(
        list(requirements["requirement_checklist"]),
        requirements,
        dict(best["params"] if best else params),
        hfss_formulation,
        warnings,
    )

    result: Dict[str, Any] = {
        "success": True,
        "status": "needs_hfss_validation",
        "created_at": _now_iso(),
        "request": description,
        "requirements": {**requirements, "requirement_checklist": checklist},
        "iterations": iterations,
        "best_iteration": best,
        "seed_mode": seed_mode,
        "revision_source": dict(revision_source) if isinstance(revision_source, Mapping) else None,
        "hfss_execution_options": {
            "run_hfss": bool(run_hfss),
            "hfss_available": bool(hfss_available),
            "solve_hfss": bool(solve_hfss),
            "execution_authorized": False,
            "launch_attempted": False,
            "canonical_route": "hfss_simir",
            "used_revision_seed": seed_mode == "hfss_revision_seed",
        },
        "solver_execution_verified": False,
        "result_semantics_verified": False,
        "launch_attempted": False,
        "outcome_contract": preparation_outcome("hfss_handoff_prepared"),
        "workflow_trace": trace,
        "message": "Antenna design loop produced an HFSS-ready plan and timestamped handoff; numerical signoff still requires HFSS validation.",
    }
    _write_artifacts(
        result,
        output_root=output_root,
        execute_hfss=execute_hfss_after_write,
        solve_hfss=solve_hfss,
        log=logger,
    )
    phase_cb("Handoff", "Timestamped handoff and state files written.", 0.98)
    logger(f"[antenna] Handoff summary: {result.get('handoff_file')}")
    logger(f"[antenna] State YAML: {result.get('state_file')}")
    phase_cb("Completed", "Antenna design iteration plan is ready for review.", 1.0)
    return result


def _write_artifacts(
    result: Dict[str, Any],
    *,
    output_root: Path = REPO_ROOT,
    execute_hfss: bool = False,
    solve_hfss: bool = False,
    log: Optional[LogFn] = None,
) -> None:
    handoff_dir = output_root / ".metaclaw" / "handoffs"
    runtime_dir = output_root / ".metaclaw" / "runtime"
    handoff_dir.mkdir(parents=True, exist_ok=True)
    runtime_dir.mkdir(parents=True, exist_ok=True)
    stamp = _stamp()
    state_file = runtime_dir / "antenna_design_state.yaml"
    handoff_file = handoff_dir / f"antenna_design_handoff_{stamp}.md"
    result_file = handoff_dir / f"antenna_design_result_{stamp}.yaml"
    pyaedt_script_file = handoff_dir / f"antenna_design_hfss_{stamp}.py"

    result["storage_format"] = "metaclaw.antenna-design-loop/yaml/2"
    result["handoff_file"] = str(handoff_file)
    result["state_file"] = str(state_file)
    result["result_file"] = str(result_file)
    result["pyaedt_script_file"] = str(pyaedt_script_file)
    revision_source = result.get("revision_source") if isinstance(result.get("revision_source"), Mapping) else {}
    source_trial_history = revision_source.get("trial_history") if isinstance(revision_source.get("trial_history"), list) else []
    if source_trial_history:
        result["hfss_trial_history"] = _append_hfss_trial_history(source_trial_history)
    pyaedt_script_file.write_text(render_pyaedt_hfss_script(result), encoding="utf-8")

    logger = log or (lambda _message: None)
    validation = validate_pyaedt_script(pyaedt_script_file)
    result["pyaedt_script_validation"] = validation
    if validation.get("success"):
        logger(f"[antenna] PyAEDT script validation passed: {pyaedt_script_file}")
    else:
        logger(f"[antenna] PyAEDT script validation failed: {validation.get('message', '')}")

    if execute_hfss:
        if not validation.get("success"):
            execution = {
                "success": False,
                "status": "blocked",
                "script_file": str(pyaedt_script_file),
                "message": "Generated PyAEDT script validation failed; execution skipped.",
            }
            result["hfss_execution_result"] = execution
            result["status"] = "hfss_execution_blocked"
            result["message"] = "Antenna design loop generated an HFSS script, but validation blocked execution."
            _upsert_trace_step(
                result,
                "hfss_execution",
                "blocked",
                execution["message"],
            )
        else:
            execution = execute_pyaedt_script(pyaedt_script_file, solve=solve_hfss, log=logger)
            execution.setdefault("script_file", str(pyaedt_script_file))
            execution.setdefault("message", "HFSS execution result recorded.")
            result["hfss_execution_result"] = execution
            if execution.get("success"):
                readback = execution.get("readback") if isinstance(execution.get("readback"), Mapping) else {}
                solve_requested = bool(readback.get("solve_requested"))
                solve_success = bool(readback.get("solve_success"))
                parsed_metrics = execution.get("parsed_metrics") if isinstance(execution.get("parsed_metrics"), Mapping) else {}
                hfss_revision_plan = None
                if solve_success and parsed_metrics.get("success"):
                    metrics = parsed_metrics.get("metrics") if isinstance(parsed_metrics.get("metrics"), Mapping) else {}
                    if metrics and isinstance(result.get("best_iteration"), dict):
                        best_iteration = result["best_iteration"]
                        best_iteration["metrics"] = dict(metrics)
                        best_iteration["score"] = _score(metrics)
                        revision_source = result.get("revision_source") if isinstance(result.get("revision_source"), Mapping) else {}
                        previous_metrics = revision_source.get("previous_metrics") if isinstance(revision_source.get("previous_metrics"), Mapping) else {}
                        previous_params = revision_source.get("previous_params") if isinstance(revision_source.get("previous_params"), Mapping) else {}
                        source_best_known = revision_source.get("best_known") if isinstance(revision_source.get("best_known"), Mapping) else {}
                        current_best_known = {
                            "params": dict(best_iteration.get("params", {})),
                            "metrics": dict(metrics),
                            "handoff_file": result.get("handoff_file", ""),
                            "result_file": result.get("result_file", ""),
                            "pyaedt_script_file": result.get("pyaedt_script_file", ""),
                            "project_file": readback.get("project_path", ""),
                            "source": "current_hfss_result",
                        }
                        previous_best_known = {
                            "params": dict(previous_params),
                            "metrics": dict(previous_metrics),
                            "handoff_file": revision_source.get("previous_handoff_file", ""),
                            "result_file": revision_source.get("previous_result_file", ""),
                            "pyaedt_script_file": revision_source.get("previous_pyaedt_script_file", ""),
                            "project_file": revision_source.get("previous_project_file", ""),
                            "source": "previous_hfss_result",
                        }
                        best_known = _select_best_known_hfss(source_best_known, previous_best_known, current_best_known)
                        result["hfss_best_known"] = best_known
                        revision_basis = "current_hfss_result"
                        reference_params: Optional[Mapping[str, Any]] = None
                        step_scale = 1.0
                        if best_known and _is_better_hfss_metric(best_known.get("metrics"), metrics):
                            revision_basis = "best_known_regression_recovery"
                            reference_params = best_known.get("params") if isinstance(best_known.get("params"), Mapping) else None
                            step_scale = 0.5
                        hfss_revision_plan = _hfss_acceptance_plan(
                            result.get("requirements", {}),
                            best_iteration.get("params", {}),
                            metrics,
                            reference_params=reference_params,
                            step_scale=step_scale,
                            revision_basis=revision_basis,
                        )
                        best_iteration["accepted_for_fabrication"] = bool(hfss_revision_plan.get("accepted_for_fabrication"))
                        best_iteration["status"] = str(hfss_revision_plan.get("status") or "hfss_metrics_parsed")
                        best_iteration["hfss_acceptance"] = hfss_revision_plan
                        result["hfss_revision_plan"] = hfss_revision_plan
                        if previous_metrics:
                            result["hfss_metric_delta"] = _compare_hfss_metrics(previous_metrics, metrics)
                        current_trial = _hfss_trial_from_result_payload(
                            result,
                            source="current_hfss_result",
                            result_file=result_file,
                        )
                        result["hfss_trial_history"] = _append_hfss_trial_history(
                            result.get("hfss_trial_history", []),
                            current_trial,
                        )
                if solve_requested and solve_success:
                    if hfss_revision_plan and not hfss_revision_plan.get("accepted_for_fabrication"):
                        result["status"] = "hfss_revision_required"
                        result["message"] = "Generated PyAEDT script solved Setup1, parsed HFSS exports, and produced a bounded next-geometry revision plan."
                        trace_description = "Generated PyAEDT script solved Setup1 and produced a revision plan from HFSS readback."
                    else:
                        result["status"] = "hfss_solve_completed"
                        result["message"] = "Generated PyAEDT script executed, solved Setup1, and recorded HFSS exports/readback."
                        trace_description = "Generated PyAEDT script solved Setup1 and recorded HFSS readback."
                else:
                    result["status"] = "hfss_project_prepared"
                    result["message"] = "Generated PyAEDT script executed and prepared an HFSS project; solve/readback signoff is still required."
                    trace_description = "Generated PyAEDT script executed and prepared the HFSS project."
                _upsert_trace_step(
                    result,
                    "hfss_execution",
                    "completed",
                    trace_description,
                    returncode=execution.get("returncode"),
                    duration_sec=execution.get("duration_sec"),
                )
            else:
                result["status"] = "hfss_execution_failed"
                result["message"] = "Generated PyAEDT script was validated but failed during HFSS execution; inspect captured logs."
                _upsert_trace_step(
                    result,
                    "hfss_execution",
                    "failed",
                    str(execution.get("message") or "Generated PyAEDT script execution failed."),
                    returncode=execution.get("returncode"),
                    duration_sec=execution.get("duration_sec"),
                )

    state_payload = _compact_state(result)
    yaml_io.write_yaml(result_file, result)
    yaml_io.write_yaml(state_file, state_payload, overwrite=True)
    handoff_file.write_text(render_handoff_summary(result), encoding="utf-8")


def _compact_state(result: Mapping[str, Any]) -> Dict[str, Any]:
    requirements = result.get("requirements") if isinstance(result.get("requirements"), Mapping) else {}
    best = result.get("best_iteration") if isinstance(result.get("best_iteration"), Mapping) else None
    return {
        "storage_format": "metaclaw.antenna-design-loop/yaml/2",
        "updated_at": _now_iso(),
        "status": result.get("status"),
        "request": result.get("request"),
        "template": requirements.get("template"),
        "target_bands": requirements.get("target_bands"),
        "checklist": requirements.get("requirement_checklist", []),
        "best_iteration": best,
        "iteration_count": len(result.get("iterations", [])) if isinstance(result.get("iterations"), list) else 0,
        "handoff_file": result.get("handoff_file"),
        "result_file": result.get("result_file"),
        "pyaedt_script_file": result.get("pyaedt_script_file"),
        "pyaedt_script_validation": result.get("pyaedt_script_validation"),
        "hfss_execution_result": result.get("hfss_execution_result"),
        "hfss_execution_options": result.get("hfss_execution_options"),
        "hfss_revision_plan": result.get("hfss_revision_plan"),
        "hfss_metric_delta": result.get("hfss_metric_delta"),
        "hfss_best_known": result.get("hfss_best_known"),
        "hfss_trial_history": result.get("hfss_trial_history", []),
        "seed_mode": result.get("seed_mode"),
        "revision_source": result.get("revision_source"),
        "workflow_trace": result.get("workflow_trace", []),
        "message": result.get("message"),
    }


def load_latest_antenna_state(output_root: Path = REPO_ROOT) -> Dict[str, Any]:
    state_file = _saved_data_path(output_root / ".metaclaw" / "runtime" / "antenna_design_state.yaml")
    if not state_file.is_file():
        return {
            "updated_at": "",
            "status": "not_started",
            "request": "",
            "template": None,
            "target_bands": [],
            "checklist": [],
            "best_iteration": None,
            "iteration_count": 0,
            "handoff_file": "",
            "result_file": "",
            "pyaedt_script_file": "",
            "pyaedt_script_validation": None,
            "hfss_execution_result": None,
            "hfss_execution_options": None,
            "hfss_revision_plan": None,
            "hfss_metric_delta": None,
            "hfss_best_known": None,
            "hfss_trial_history": [],
            "seed_mode": "",
            "revision_source": None,
            "workflow_trace": [],
            "message": "No antenna design loop has run yet.",
        }
    try:
        payload = yaml_io.read_yaml(state_file)
        if not isinstance(payload, dict):
            raise ValueError("Antenna design state must be a mapping")
    except Exception as exc:
        return {
            "updated_at": "",
            "status": "error",
            "request": "",
            "template": None,
            "target_bands": [],
            "checklist": [],
            "best_iteration": None,
            "iteration_count": 0,
            "handoff_file": "",
            "result_file": "",
            "pyaedt_script_file": "",
            "pyaedt_script_validation": None,
            "hfss_execution_result": None,
            "hfss_execution_options": None,
            "hfss_revision_plan": None,
            "hfss_metric_delta": None,
            "hfss_best_known": None,
            "hfss_trial_history": [],
            "seed_mode": "",
            "revision_source": None,
            "workflow_trace": [],
            "message": f"Could not read antenna design state: {exc}",
        }
    return payload if isinstance(payload, dict) else {}


def render_pyaedt_hfss_script(result: Mapping[str, Any]) -> str:
    requirements = result.get("requirements") if isinstance(result.get("requirements"), Mapping) else {}
    constraints = requirements.get("constraints") if isinstance(requirements.get("constraints"), Mapping) else {}
    template = requirements.get("template") if isinstance(requirements.get("template"), Mapping) else {}
    best = result.get("best_iteration") if isinstance(result.get("best_iteration"), Mapping) else {}
    params = best.get("params") if isinstance(best.get("params"), Mapping) else {}
    formulation = best.get("hfss_formulation") if isinstance(best.get("hfss_formulation"), Mapping) else {}
    sweep = formulation.get("waveform", {}).get("sweep", {}) if isinstance(formulation.get("waveform"), Mapping) else {}

    def f(name: str, fallback: float) -> float:
        return _safe_float(params.get(name), fallback)

    family = str(template.get("family") or "printed_ifa")
    substrate = str(constraints.get("substrate_material") or "FR4_epoxy").replace("FR4", "FR4_epoxy")
    metal = str(constraints.get("metal") or "copper")
    board_l = f("board_length_mm", 50.0)
    board_w = f("board_width_mm", 20.0)
    sub_h = f("substrate_thickness_mm", 1.6)
    trace_w = f("trace_width_mm", 0.9)
    feed_gap = f("feed_gap_mm", 0.6)
    ground_clearance = f("ground_clearance_mm", 4.5)
    path_len = f("resonant_path_mm", f("target_resonant_path_mm", 18.0))
    radius = f("fan_radius_mm", path_len)
    fan_angle = f("fan_angle_deg", 70.0)
    rib_count = max(3, int(round(f("fan_rib_count", 5.0))))
    height = f("radiator_height_mm", sub_h)
    freq = f("frequency_ghz", 2.45)
    start = _safe_float(sweep.get("start_ghz"), max(0.1, freq * 0.95))
    stop = _safe_float(sweep.get("stop_ghz"), freq * 1.05)
    points = int(_safe_float(sweep.get("points"), 161))
    air_pad = max(f("wavelength0_mm", 122.0) / 4.0, 10.0)

    return f'''# Auto-generated by MetaClaw antenna_design_loop.py.
# Generated: {_now_iso()}
# Request: {str(result.get("request") or "").replace(chr(10), " ")}
# Template: {str(template.get("label") or family)}
#
# This script is a concrete HFSS/PyAEDT artifact for the best deterministic
# iteration. It can prepare the AEDT project, optionally run Setup1, export
# reports, and write a readback YAML file for MetaClaw.

from __future__ import annotations

import argparse
import csv
_yaml_namespace = {{"__name__": "metaclaw_generated_readback_yaml"}}
exec(compile({codec_source()!r}, "metaclaw_readback_yaml", "exec"), _yaml_namespace)
import math
import sys
import traceback
from pathlib import Path

from ansys.aedt.core import Desktop, Hfss
from ansys.aedt.core.generic.constants import Gravity, Plane


OUT_DIR = Path(__file__).resolve().parent
PROJECT_PATH = OUT_DIR / f"{{Path(__file__).stem}}.aedt"
DESIGN_NAME = "antenna_iter_{int(best.get("iteration", 1) or 1)}"
DEFAULT_EXPORT_DIR = OUT_DIR / f"{{DESIGN_NAME}}_exports"

FREQ_GHZ = {freq:.9g}
SWEEP_START_GHZ = {start:.9g}
SWEEP_STOP_GHZ = {stop:.9g}
SWEEP_POINTS = {points}
BOARD_L = {board_l:.9g}
BOARD_W = {board_w:.9g}
SUB_H = {sub_h:.9g}
TRACE_W = {trace_w:.9g}
FEED_GAP = {feed_gap:.9g}
GROUND_CLEARANCE = {ground_clearance:.9g}
RESONANT_PATH = {path_len:.9g}
FAN_RADIUS = {radius:.9g}
FAN_ANGLE_DEG = {fan_angle:.9g}
FAN_RIB_COUNT = {rib_count}
RADIATOR_HEIGHT = {height:.9g}
AIR_PAD = {air_pad:.9g}
SUBSTRATE_MATERIAL = {substrate!r}
METAL_MATERIAL = {metal!r}
TEMPLATE_FAMILY = {family!r}
REPORTS = {{
    "S11_dB": "dB(S(Port1,Port1))",
    "VSWR": "VSWR(Port1)",
    "Zin_imag": "im(Z(Port1,Port1))",
    "Zin_real": "re(Z(Port1,Port1))",
}}


def set_var(hfss, name: str, value_mm: float) -> None:
    hfss[name] = f"{{value_mm}}mm"


def object_name(obj) -> str:
    return str(getattr(obj, "name", obj))


def create_box(hfss, name, origin, size, material):
    return hfss.modeler.create_box(origin, size, name=name, material=material)


def try_call(label, func, *args, **kwargs):
    try:
        return func(*args, **kwargs)
    except Exception as exc:
        print(f"WARN: {{label}} failed: {{exc}}")
        return None


def assign_radiation(hfss, obj):
    for method_name in ("assign_radiation_boundary_to_objects", "assign_radiation_boundary_to_faces"):
        method = getattr(hfss, method_name, None)
        if callable(method):
            result = try_call("radiation boundary", method, obj, name="RadiationBoundary")
            if result is not None:
                return result
    print("WARN: Radiation boundary assignment needs manual review.")
    return None


def create_standard_reports(hfss):
    created = []
    for report_name, expression in REPORTS.items():
        report = try_call(
            f"report {{report_name}}",
            hfss.post.create_report,
            expressions=[expression],
            setup_sweep_name="Setup1 : Sweep1",
            plot_name=report_name,
        )
        if report is not None:
            created.append(report_name)
    return created


def touchstone_s11_rows(path: Path):
    unit_scale = {{
        "hz": 1.0e-9,
        "khz": 1.0e-6,
        "mhz": 1.0e-3,
        "ghz": 1.0,
    }}
    freq_scale = 1.0
    data_format = "ma"
    rows = []
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    except Exception:
        return rows
    for raw_line in lines:
        line = raw_line.strip()
        if not line or line.startswith("!"):
            continue
        if line.startswith("#"):
            parts = [part.lower() for part in line[1:].split()]
            if parts:
                freq_scale = unit_scale.get(parts[0], freq_scale)
            if "db" in parts:
                data_format = "db"
            elif "ri" in parts:
                data_format = "ri"
            elif "ma" in parts:
                data_format = "ma"
            continue
        parts = line.split()
        if len(parts) < 3:
            continue
        try:
            freq_ghz = float(parts[0]) * freq_scale
            first = float(parts[1])
            second = float(parts[2])
        except ValueError:
            continue
        if data_format == "db":
            s11_db = first
            angle_deg = second
        elif data_format == "ri":
            magnitude = math.hypot(first, second)
            s11_db = 20.0 * math.log10(max(magnitude, 1.0e-15))
            angle_deg = math.degrees(math.atan2(second, first))
        else:
            s11_db = 20.0 * math.log10(max(abs(first), 1.0e-15))
            angle_deg = second
        rows.append((freq_ghz, s11_db, angle_deg))
    return rows


def write_sparameter_csv_from_touchstone(export_dir: Path):
    for touchstone_file in sorted(export_dir.glob("*.s1p")):
        rows = touchstone_s11_rows(touchstone_file)
        if not rows:
            continue
        csv_path = export_dir / "S11_from_touchstone.csv"
        with csv_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["frequency_ghz", "s11_db", "s11_angle_deg", "source_touchstone"])
            for freq_ghz, s11_db, angle_deg in rows:
                writer.writerow([f"{{freq_ghz:.9g}}", f"{{s11_db:.9g}}", f"{{angle_deg:.9g}}", touchstone_file.name])
        return str(csv_path)
    return None


def export_report_csvs(hfss, export_dir: Path, export_aedt_plot_csvs: bool = False):
    exported = []
    missing_reports = []
    export_dir.mkdir(parents=True, exist_ok=True)
    if export_aedt_plot_csvs:
        for report_name in REPORTS:
            path = try_call(
                f"export report {{report_name}}",
                hfss.post.export_report_to_file,
                str(export_dir),
                report_name,
                ".csv",
            )
            if path and Path(path).is_file():
                exported.append(str(path))
            elif path:
                missing_reports.append(str(path))
    touchstone_files = try_call(
        "export results",
        hfss.export_results,
        export_folder=str(export_dir),
        touchstone_format="DbPhase",
        impedance=50,
    )
    if isinstance(touchstone_files, list):
        exported.extend(str(path) for path in touchstone_files if Path(path).is_file())
    derived_csv = write_sparameter_csv_from_touchstone(export_dir)
    if derived_csv:
        exported.append(derived_csv)
    return exported


def collect_aedt_messages(hfss):
    payload = {{
        "global": [],
        "project": [],
        "design": [],
        "warnings": [],
        "errors": [],
    }}
    desktop = getattr(hfss, "odesktop", None)
    if desktop is None:
        return payload
    project = str(getattr(hfss, "project_name", "") or "")
    design = str(getattr(hfss, "design_name", "") or "")
    queries = (
        ("global", ("", "", 0)),
        ("project", (project, "", 0)),
        ("design", (project, design, 0)),
        ("warnings", (project, design, 1)),
        ("errors", (project, design, 2)),
    )
    for label, query_args in queries:
        try:
            messages = list(desktop.GetMessages(*query_args))
        except Exception as exc:
            messages = ["Could not read AEDT messages: " + str(exc)]
        payload[label] = [str(message) for message in messages[-50:]]
    return payload


def write_readback(export_dir: Path, payload):
    export_dir.mkdir(parents=True, exist_ok=True)
    readback_file = export_dir / "metaclaw_hfss_readback.yaml"
    _yaml_namespace["write_yaml"](readback_file, payload, overwrite=True)
    print(f"METACLAW_HFSS_READBACK={{readback_file}}")
    return readback_file


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Prepare or solve the MetaClaw generated HFSS antenna project.")
    parser.add_argument("--solve", action="store_true", help="Run HFSS Analyze for Setup1 after creating the project.")
    parser.add_argument("--export-dir", default=str(DEFAULT_EXPORT_DIR), help="Directory for readback JSON and exported reports.")
    parser.add_argument("--close-desktop", action="store_true", help="Accepted for compatibility; AEDT cleanup always runs.")
    args = parser.parse_args(argv)
    export_dir = Path(args.export_dir).resolve()
    readback = {{
        "script_version": 2,
        "project_path": str(PROJECT_PATH),
        "design_name": DESIGN_NAME,
        "template_family": TEMPLATE_FAMILY,
        "frequency_ghz": FREQ_GHZ,
        "sweep_start_ghz": SWEEP_START_GHZ,
        "sweep_stop_ghz": SWEEP_STOP_GHZ,
        "sweep_points": SWEEP_POINTS,
        "solve_requested": bool(args.solve),
        "solve_success": None,
        "project_saved": False,
        "created_objects": [],
        "radiator_components": [],
        "united_radiator": None,
        "created_reports": [],
        "exported_files": [],
        "report_export_strategy": "touchstone_export_with_derived_s11_csv",
        "aedt_messages": {{}},
        "warnings": [],
        "errors": [],
    }}
    desktop = None
    hfss = None
    try:
        hfss = Hfss(
            project=str(PROJECT_PATH),
            design=DESIGN_NAME,
            solution_type="Terminal",
            new_desktop=True,
            close_on_exit=True,
        )
        desktop = getattr(hfss, "desktop_class", None)
        hfss.modeler.model_units = "mm"
        readback["aedt_messages"]["after_open"] = collect_aedt_messages(hfss)

        set_var(hfss, "centerFrequency", FREQ_GHZ * 1000.0)
        set_var(hfss, "boardL", BOARD_L)
        set_var(hfss, "boardW", BOARD_W)
        set_var(hfss, "subH", SUB_H)
        set_var(hfss, "traceW", TRACE_W)
        set_var(hfss, "feedGap", FEED_GAP)
        set_var(hfss, "groundClearance", GROUND_CLEARANCE)
        set_var(hfss, "resonantPath", RESONANT_PATH)
        set_var(hfss, "airPad", AIR_PAD)

        feed_origin_x = -BOARD_L * 0.46
        feed_length = max(3.0, BOARD_L * 0.12)
        feed_end_x = feed_origin_x + feed_length
        radiator_anchor_x = -BOARD_L * 0.36
        ground_edge_x = min(
            feed_end_x - max(FEED_GAP, TRACE_W * 0.5),
            radiator_anchor_x - min(max(GROUND_CLEARANCE, TRACE_W * 2.0), feed_length * 0.65),
        )
        ground_edge_x = max(-BOARD_L / 2.0 + TRACE_W, min(ground_edge_x, BOARD_L / 2.0 - TRACE_W))
        ground_length = max(TRACE_W * 2.0, ground_edge_x + BOARD_L / 2.0)

        substrate = create_box(hfss, "Substrate", [-BOARD_L / 2, -BOARD_W / 2, 0], [BOARD_L, BOARD_W, SUB_H], SUBSTRATE_MATERIAL)
        ground = create_box(hfss, "Ground", [-BOARD_L / 2, -BOARD_W / 2, -0.035], [ground_length, BOARD_W, 0.035], METAL_MATERIAL)
        feed = create_box(hfss, "FeedTrace", [feed_origin_x, -TRACE_W / 2, SUB_H], [feed_length, TRACE_W, 0.035], METAL_MATERIAL)
        readback["ground_reference"] = {{
            "strategy": "partial_ground_with_radiator_keepout",
            "ground_edge_x_mm": ground_edge_x,
            "ground_length_mm": ground_length,
            "feed_origin_x_mm": feed_origin_x,
            "feed_end_x_mm": feed_end_x,
            "ground_clearance_mm": GROUND_CLEARANCE,
        }}

        radiator_objects = [feed]
        if "fan" in TEMPLATE_FAMILY:
            angle0 = -FAN_ANGLE_DEG / 2.0
            angle_step = FAN_ANGLE_DEG / max(1, FAN_RIB_COUNT - 1)
            for idx in range(FAN_RIB_COUNT):
                angle = math.radians(angle0 + idx * angle_step)
                length = FAN_RADIUS * (0.82 + 0.18 * (idx / max(1, FAN_RIB_COUNT - 1)))
                cx = -BOARD_L * 0.36 + math.cos(angle) * length / 2.0
                cy = math.sin(angle) * length / 2.0
                rib = create_box(
                    hfss,
                    f"FanRib_{{idx + 1}}",
                    [cx - length / 2.0, cy - TRACE_W / 2.0, SUB_H],
                    [length, TRACE_W, 0.035],
                    METAL_MATERIAL,
                )
                try_call("rotate fan rib", hfss.modeler.rotate, rib, axis="Z", angle=math.degrees(angle))
                radiator_objects.append(rib)
            arc = create_box(
                hfss,
                "FanOuterArcApprox",
                [-BOARD_L * 0.36 + FAN_RADIUS * 0.55, -FAN_RADIUS * 0.38, SUB_H],
                [max(TRACE_W, FAN_RADIUS * 0.10), FAN_RADIUS * 0.76, 0.035],
                METAL_MATERIAL,
            )
            radiator_objects.append(arc)
        else:
            radiator = create_box(hfss, "Radiator", [-BOARD_L * 0.36, -TRACE_W / 2.0, SUB_H], [min(RESONANT_PATH, BOARD_L * 0.78), TRACE_W, 0.035], METAL_MATERIAL)
            radiator_objects.append(radiator)

        if "3d" in TEMPLATE_FAMILY or RADIATOR_HEIGHT > SUB_H + 0.5:
            vertical = create_box(hfss, "VerticalFold", [-BOARD_L * 0.08, -TRACE_W / 2.0, SUB_H], [TRACE_W, TRACE_W, max(0.5, RADIATOR_HEIGHT - SUB_H)], METAL_MATERIAL)
            top = create_box(hfss, "TopFold", [-BOARD_L * 0.08, -TRACE_W / 2.0, RADIATOR_HEIGHT], [max(3.0, RESONANT_PATH * 0.25), TRACE_W, 0.035], METAL_MATERIAL)
            radiator_objects.extend([vertical, top])

        radiator_components = [obj for obj in radiator_objects if obj is not None]
        readback["radiator_components"] = [object_name(obj) for obj in radiator_components]
        radiator = feed
        if len(radiator_components) > 1:
            united_name = try_call("unite radiator metal", hfss.modeler.unite, radiator_components, purge=True)
            if united_name:
                readback["united_radiator"] = str(united_name)
                radiator = try_call("resolve united radiator", hfss.modeler.__getitem__, str(united_name)) or str(united_name)
            else:
                readback["warnings"].append("Radiator metal unite returned no object; solve may fail if conductive parts intersect.")

        feed_ground_overlap_min_x = max(feed_origin_x, -BOARD_L / 2.0)
        feed_ground_overlap_max_x = min(feed_end_x, ground_edge_x)
        if feed_ground_overlap_max_x <= feed_ground_overlap_min_x:
            port_x = max(feed_origin_x + TRACE_W * 0.5, min(feed_end_x - TRACE_W * 0.5, ground_edge_x - TRACE_W * 0.25))
            readback["warnings"].append("Feed trace and ground overlap is narrow; placed the port sheet at the nearest bounded feed/ground edge.")
        else:
            port_x = 0.5 * (feed_ground_overlap_min_x + feed_ground_overlap_max_x)
        port_width = max(TRACE_W * 1.25, 0.75)
        port_height = SUB_H
        port_origin = [port_x, -port_width / 2.0, 0.0]
        port_line = [[port_x, 0.0, SUB_H], [port_x, 0.0, 0.0]]
        port_sheet = try_call(
            "planar lumped-port sheet",
            hfss.modeler.create_rectangle,
            Plane.YZ,
            port_origin,
            [port_width, port_height],
            name="Port1Sheet",
            material="vacuum",
            is_covered=True,
        )
        readback["port_definition"] = {{
            "type": "explicit_planar_lumped_port_sheet",
            "sheet_name": object_name(port_sheet) if port_sheet is not None and port_sheet is not False else "",
            "plane": "YZ",
            "x_mm": port_x,
            "origin_mm": port_origin,
            "width_y_mm": port_width,
            "height_z_mm": port_height,
            "integration_line_start_mm": port_line[0],
            "integration_line_end_mm": port_line[1],
            "create_port_sheet": False,
            "reference_strategy": "sheet_spans_signal_feed_to_ground",
        }}
        port = None
        if port_sheet is not None and port_sheet is not False:
            port = try_call(
                "lumped port",
                hfss.lumped_port,
                assignment=port_sheet,
                create_port_sheet=False,
                integration_line=port_line,
                name="Port1",
                impedance=50,
                renormalize=True,
                deembed=False,
            )
        if port is None:
            readback["warnings"].append("Lumped port creation returned no object; inspect feed, ground, and Port1Sheet manually.")

        open_region = try_call(
            "open radiation region",
            hfss.create_open_region,
            frequency=f"{{FREQ_GHZ}}GHz",
            boundary="Radiation",
            apply_infinite_ground=False,
        )
        if not open_region:
            readback["warnings"].append("Open radiation region creation returned False.")

        setup = hfss.create_setup("Setup1")
        setup.props["Frequency"] = f"{{FREQ_GHZ}}GHz"
        setup.props["MaximumPasses"] = 10
        setup.props["MinimumPasses"] = 3
        setup.props["MaxDeltaS"] = 0.02
        try_call("setup update", setup.update)
        sweep = try_call(
            "frequency sweep",
            hfss.create_linear_count_sweep,
            setup="Setup1",
            unit="GHz",
            start_frequency=SWEEP_START_GHZ,
            stop_frequency=SWEEP_STOP_GHZ,
            num_of_freq_points=SWEEP_POINTS,
            name="Sweep1",
            sweep_type="Interpolating",
            save_fields=True,
            save_rad_fields=True,
        )
        if sweep is None:
            readback["warnings"].append("Sweep1 creation returned no object.")

        created_conductors = [readback["united_radiator"]] if readback["united_radiator"] else readback["radiator_components"]
        readback["created_objects"] = [str(obj) for obj in created_conductors if obj] + [object_name(obj) for obj in [substrate, ground] if obj is not None]
        project_saved = bool(try_call("save project", hfss.save_project, str(PROJECT_PATH), overwrite=True))
        readback["project_saved"] = project_saved
        readback["aedt_messages"]["after_setup"] = collect_aedt_messages(hfss)

        if args.solve:
            readback["aedt_messages"]["before_solve"] = collect_aedt_messages(hfss)
            readback["solve_success"] = bool(hfss.analyze(setup="Setup1", blocking=True))
            readback["aedt_messages"]["after_solve"] = collect_aedt_messages(hfss)
            if readback["solve_success"]:
                readback["exported_files"] = export_report_csvs(hfss, export_dir)
                if any(Path(path).name == "S11_from_touchstone.csv" for path in readback["exported_files"]):
                    readback["created_reports"].append("S11_from_touchstone")
            else:
                readback["errors"].append("HFSS analyze returned False for Setup1.")
        else:
            readback["solve_success"] = False

        readback["aedt_messages"]["final"] = collect_aedt_messages(hfss)
        write_readback(export_dir, readback)
        print(f"HFSS antenna project prepared: {{PROJECT_PATH}}")
        return 0 if not readback["errors"] else 2
    except Exception:
        readback["errors"].append(traceback.format_exc())
        if hfss is not None:
            readback["aedt_messages"]["exception"] = collect_aedt_messages(hfss)
        write_readback(export_dir, readback)
        return 1
    finally:
        release_target = hfss if hfss is not None and hasattr(hfss, "release_desktop") else desktop
        release = getattr(release_target, "release_desktop", None)
        if callable(release):
            try_call("release desktop", release, close_projects=True, close_desktop=True)


if __name__ == "__main__":
    sys.exit(main())
'''


def render_handoff_summary(result: Mapping[str, Any]) -> str:
    requirements = result.get("requirements") if isinstance(result.get("requirements"), Mapping) else {}
    template = requirements.get("template") if isinstance(requirements.get("template"), Mapping) else {}
    constraints = requirements.get("constraints") if isinstance(requirements.get("constraints"), Mapping) else {}
    bands = requirements.get("target_bands") if isinstance(requirements.get("target_bands"), list) else []
    checklist = requirements.get("requirement_checklist") if isinstance(requirements.get("requirement_checklist"), list) else []
    iterations = result.get("iterations") if isinstance(result.get("iterations"), list) else []
    best = result.get("best_iteration") if isinstance(result.get("best_iteration"), Mapping) else None
    trace = result.get("workflow_trace") if isinstance(result.get("workflow_trace"), list) else []
    validation = result.get("pyaedt_script_validation") if isinstance(result.get("pyaedt_script_validation"), Mapping) else {}
    execution = result.get("hfss_execution_result") if isinstance(result.get("hfss_execution_result"), Mapping) else {}
    options = result.get("hfss_execution_options") if isinstance(result.get("hfss_execution_options"), Mapping) else {}
    revision_plan = result.get("hfss_revision_plan") if isinstance(result.get("hfss_revision_plan"), Mapping) else {}
    revision_source = result.get("revision_source") if isinstance(result.get("revision_source"), Mapping) else {}
    metric_delta = result.get("hfss_metric_delta") if isinstance(result.get("hfss_metric_delta"), Mapping) else {}
    best_known = result.get("hfss_best_known") if isinstance(result.get("hfss_best_known"), Mapping) else {}
    trial_history = result.get("hfss_trial_history") if isinstance(result.get("hfss_trial_history"), list) else []

    lines = [
        "# MetaClaw Antenna Design Handoff",
        "",
        f"- Timestamp: {_now_iso()}",
        f"- Status: {result.get('status', 'unknown')}",
        f"- Request: {result.get('request', '')}",
        f"- Template: {template.get('label', '')} ({template.get('family', '')})",
        f"- Template reason: {template.get('reason', '')}",
        f"- Handoff file: {result.get('handoff_file', '')}",
        f"- Result YAML: {result.get('result_file', '')}",
        f"- PyAEDT script: {result.get('pyaedt_script_file', '')}",
        f"- PyAEDT validation: {validation.get('message', 'not run')}",
        f"- HFSS execution: {execution.get('message', 'not requested')}",
        f"- HFSS options: run={options.get('run_hfss', False)}, solve={options.get('solve_hfss', False)}, available={options.get('hfss_available', False)}",
        f"- Seed mode: {result.get('seed_mode', 'derived_seed')}",
        "",
        "## Target Bands",
    ]
    if revision_source:
        lines.extend(
            [
                "",
                "## Revision Source",
                f"- Previous status: {revision_source.get('previous_status', '')}",
                f"- Previous handoff: {revision_source.get('previous_handoff_file', '')}",
                f"- Previous result: {revision_source.get('previous_result_file', '')}",
                f"- Previous project: {revision_source.get('previous_project_file', '')}",
            ]
        )
    for band in bands:
        if isinstance(band, Mapping):
            lines.append(f"- {band.get('name')}: center {band.get('center_ghz')} GHz, span {band.get('span_ghz')} GHz")
    lines.extend(["", "## Constraints"])
    for key in sorted(constraints.keys()):
        lines.append(f"- {key}: {constraints[key]}")

    lines.extend(["", "## Requirement Checklist"])
    for item in checklist:
        if not isinstance(item, Mapping):
            continue
        lines.append(
            f"- [{item.get('status')}] {item.get('id')}: {item.get('item')} "
            f"Evidence: {item.get('evidence', '')}"
        )

    lines.extend(["", "## Iterations"])
    for item in iterations:
        if not isinstance(item, Mapping):
            continue
        metrics = item.get("metrics") if isinstance(item.get("metrics"), Mapping) else {}
        lines.append(
            f"- Iteration {item.get('iteration')}: score {item.get('score')}, "
            f"S11 {metrics.get('s11_db')} dB, resonance {metrics.get('estimated_resonance_ghz')} GHz, "
            f"gain {metrics.get('realized_gain_dbi')} dBi, source {metrics.get('source')}"
        )
    if best:
        lines.extend(
            [
                "",
                "## Current Best",
                f"- Iteration: {best.get('iteration')}",
                f"- Score: {best.get('score')}",
                f"- Status: {best.get('status')}",
            ]
        )
    if revision_plan:
        lines.extend(["", "## HFSS Acceptance And Next Revision"])
        lines.append(f"- Accepted for fabrication: {revision_plan.get('accepted_for_fabrication')}")
        lines.append(f"- Revision status: {revision_plan.get('status')}")
        if revision_plan.get("revision_basis"):
            lines.append(f"- Revision basis: {revision_plan.get('revision_basis')} (step scale {revision_plan.get('step_scale')})")
        lines.append(f"- Reason: {revision_plan.get('reason')}")
        for check in revision_plan.get("checks", []):
            if isinstance(check, Mapping):
                lines.append(f"- [{check.get('status')}] {check.get('id')}: measured {check.get('measured')}, target {check.get('target')}")
        next_params = revision_plan.get("next_params") if isinstance(revision_plan.get("next_params"), Mapping) else {}
        if next_params:
            lines.append("- Next parameter seed: " + yaml_io.dumps(next_params, sort_keys=True).strip())
    if best_known:
        metrics = best_known.get("metrics") if isinstance(best_known.get("metrics"), Mapping) else {}
        lines.extend(["", "## HFSS Best Known"])
        lines.append(f"- S11: {metrics.get('s11_db')} dB")
        lines.append(f"- Bandwidth: {metrics.get('bandwidth_ghz')} GHz")
        lines.append(f"- Result: {best_known.get('result_file', '')}")
        lines.append(f"- Project: {best_known.get('project_file', '')}")
    if trial_history:
        lines.extend(["", "## HFSS Trial History"])
        lines.append(f"- Stored real HFSS trials: {len(trial_history)}")
        for trial in trial_history[-5:]:
            if not isinstance(trial, Mapping):
                continue
            params = trial.get("params") if isinstance(trial.get("params"), Mapping) else {}
            metrics = trial.get("metrics") if isinstance(trial.get("metrics"), Mapping) else {}
            axis_outcome = trial.get("axis_outcome") if isinstance(trial.get("axis_outcome"), Mapping) else {}
            compact_params = {key: params.get(key) for key in ("feed_gap_mm", "trace_width_mm", "ground_clearance_mm") if key in params}
            axis_text = ""
            if axis_outcome:
                axis_text = (
                    f", axis {axis_outcome.get('primary_axis', '')}, "
                    f"outcome {axis_outcome.get('outcome', '')}, "
                    f"S11 delta {axis_outcome.get('s11_delta_db')}"
                )
            lines.append(
                f"- S11 {metrics.get('s11_db')} dB, status {trial.get('status', '')}, "
                f"params {yaml_io.dumps(compact_params, sort_keys=True).strip()}{axis_text}, result {trial.get('result_file', '')}"
            )
    if metric_delta and isinstance(metric_delta.get("deltas"), Mapping):
        lines.extend(["", "## HFSS Metric Delta"])
        for key, value in metric_delta["deltas"].items():
            if isinstance(value, Mapping):
                lines.append(
                    f"- {key}: previous {value.get('previous')} {value.get('unit')}, "
                    f"current {value.get('current')} {value.get('unit')}, "
                    f"delta {value.get('delta')} ({value.get('trend')})"
                )

    lines.extend(["", "## Workflow Trace"])
    for item in trace:
        if isinstance(item, Mapping):
            lines.append(f"- {item.get('timestamp', '')} [{item.get('status')}] {item.get('step')}: {item.get('description')}")

    lines.extend(
        [
            "",
            "## Done",
            "- Parsed functional language into RF, geometry, solver, fabrication, and iteration requirements.",
            "- Selected a parametric antenna topology and generated seed dimensions.",
            "- Formulated excitation port, waveform/sweep, near-field, far-field, boundary, mesh, and report requirements.",
            "- Ran bounded deterministic design revisions and saved state for continuation.",
            "- Generated and validated an antenna-specific HFSS/PyAEDT project preparation script.",
            "- Added real optional HFSS Setup1 solve and report export/readback support to the generated script.",
            "- Added exported S-parameter CSV/Touchstone parsing for replacing proxy metrics after a real HFSS solve.",
            "- Added HFSS acceptance checks and a bounded next-parameter revision plan from solved S-parameter data.",
            "",
            "## Needs Next",
            "- Extend parsed HFSS metrics beyond S-parameters to realized gain, radiation efficiency, and far-field patterns.",
            "- Execute the next HFSS revision seed and compare before/after S11, resonance, and bandwidth.",
            "- Add visual geometry preview and user approval for functional forms such as fan-shaped and 3D antennas.",
        ]
    )
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Run the MetaClaw antenna design loop.")
    parser.add_argument("description", nargs="+", help="User antenna design request.")
    parser.add_argument("--iterations", type=int, default=DEFAULT_MAX_ITERATIONS)
    parser.add_argument("--run-hfss", action="store_true")
    parser.add_argument("--solve-hfss", action="store_true")
    parser.add_argument("--use-latest-revision", action="store_true", help="Start from the latest stored HFSS revision seed.")
    args = parser.parse_args()
    revision_source = load_latest_revision_seed(REPO_ROOT) if args.use_latest_revision else None
    if args.use_latest_revision and not revision_source.get("success"):
        print(yaml_io.dumps(revision_source))
        sys.exit(2)
    payload = run_antenna_design_loop(
        " ".join(args.description),
        max_iterations=args.iterations,
        run_hfss=args.run_hfss or args.solve_hfss,
        solve_hfss=args.solve_hfss,
        hfss_available=detect_pyaedt_available(),
        initial_params=revision_source.get("params") if revision_source else None,
        revision_source=revision_source,
        log=print,
    )
    print(yaml_io.dumps(_compact_state(payload)))
