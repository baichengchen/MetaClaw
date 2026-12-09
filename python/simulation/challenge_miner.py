"""Deterministic paper challenge miner for MetaClaw.

Builds a challenge index from extracted skill YAML records or canonical records so
the rest of the stack can answer two questions consistently:
1. What problem was each paper trying to solve?
2. Where should MetaClaw do better?
"""

from __future__ import annotations

import argparse
import copy
from metaclaw_core.yaml_io import loads, dumps, read_yaml, YamlError
import os
import re
import stat
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INDEX_ROOT = Path(
    os.environ.get(
        "METACLAW_CHALLENGE_INDEX_OUTPUT_ROOT",
        str(PROJECT_ROOT / ".metaclaw" / "runtime" / "challenge-index"),
    )
).expanduser()
DEFAULT_INDEX_PATH = DEFAULT_INDEX_ROOT / "challenge_index.yaml"
DEFAULT_SKILLS_DIR = Path(__file__).resolve().parent / "skills"
MAX_CHALLENGE_INDEX_BYTES = 16 * 1024 * 1024
MAX_CHALLENGE_INDEX_RECORDS = 50_000
KNOWN_CONFERENCES = ("MobiCom", "MobiSys", "SenSys", "SIGCOMM", "NSDI")
YEAR_RE = re.compile(r"\b(20(?:1[6-9]|2[0-6]))\b")


class ChallengeIndexError(ValueError):
    """Raised when a challenge index is unsafe, malformed, or out of policy."""

DEFAULT_TAXONOMY: List[Dict[str, Any]] = [
    {
        "id": "coverage_optimization",
        "label": "Coverage Optimization",
        "description": "Indoor/outdoor dead zones, RIS-assisted coverage, signal steering",
        "metaclaw_tool": "scene_agent + compute_coverage_map + optimize_ris_phase_for_scene",
        "status": "done",
        "example_papers": ["RFlens (MobiCom 2022)", "GPMS (MobiCom 2024)", "RFMagus (MobiCom 2024)"],
    },
    {
        "id": "ris_phase_design",
        "label": "RIS Phase Design",
        "description": "Per-element phase profile computation, beamforming, anomalous reflection",
        "metaclaw_tool": "ris_phase_profile() + optimize_ris_phase_for_scene()",
        "status": "done",
        "example_papers": ["AutoMS (MobiCom 2024)", "MetaGen (MobiSys 2025)"],
    },
    {
        "id": "rf_sensing",
        "label": "RF Sensing",
        "description": "WiFi/mmWave gesture, pose, health, NLoS sensing",
        "metaclaw_tool": "scene_agent health_sensing template + synthetic sensing pipeline",
        "status": "done",
        "example_papers": ["CGMM (MobiCom 2025)", "BFMSense (NSDI 2024)"],
    },
    {
        "id": "sim_to_real_gap",
        "label": "Sim-to-Real Gap",
        "description": "HFSS vs VNA discrepancy, fabrication tolerances, measurement artifacts",
        "metaclaw_tool": "provenance block + touchstone_utils + sim_to_real_delta field",
        "status": "done",
        "example_papers": ["RFlens (MobiCom 2022)", "MilliMirror (MobiCom 2022)"],
    },
    {
        "id": "on_device_llm",
        "label": "On-Device LLM",
        "description": "LLM inference on mobile/edge, MoE routing, quantization, NPU deployment",
        "metaclaw_tool": "model_stack.deployment_target + future edge inference simulator",
        "status": "tracking",
        "example_papers": ["MobileGPT (MobiCom 2024)", "EdgeLoRA (MobiSys 2025)", "D2MoE (MobiCom 2025)"],
    },
    {
        "id": "ai_infrastructure",
        "label": "AI Infrastructure",
        "description": "GPU clusters, LLM training, RDMA, collective comm, KV-cache, optical fabrics",
        "metaclaw_tool": "challenge tracking + future distributed systems twin",
        "status": "tracking",
        "example_papers": ["MegaScale (NSDI 2024)", "Holmes (NSDI 2025)", "HydraServe (NSDI 2026)"],
    },
    {
        "id": "federated_learning",
        "label": "Federated Learning",
        "description": "FL aggregation, client heterogeneity, privacy, personalization",
        "metaclaw_tool": "model_stack.training_mode=federated + future data-governance loop",
        "status": "tracking",
        "example_papers": ["Hermes (MobiCom 2021)", "FedDL (SenSys 2021)", "ClusterFL (MobiSys 2021)"],
    },
    {
        "id": "satellite_ntn",
        "label": "Satellite / NTN",
        "description": "LEO constellations, Starlink sensing, direct-to-device, satellite mesh",
        "metaclaw_tool": "outdoor scene templates + modality.primary=satellite",
        "status": "partial",
        "example_papers": ["SpaceCore (SIGCOMM 2022)", "PMSat (MobiCom 2023)"],
    },
    {
        "id": "network_management",
        "label": "Network Management",
        "description": "SDN, traffic engineering, congestion control, 5G slicing, LLM-driven ops",
        "metaclaw_tool": "scene_agent + link budget + future network-operations planner",
        "status": "tracking",
        "example_papers": ["NetLLM (SIGCOMM 2024)", "CASSINI (NSDI 2024)"],
    },
    {
        "id": "metasurface_design",
        "label": "Metasurface Design",
        "description": "Unit cell inverse design, pattern generation, material selection, HFSS workflows",
        "metaclaw_tool": "geometry_agent + paper_extractor + HFSS backend + starter skills",
        "status": "done",
        "example_papers": ["AutoMS (MobiCom 2024)", "MetaGen (MobiSys 2025)", "MilliMirror (MobiCom 2022)"],
    },
    {
        "id": "channel_sensing_modeling",
        "label": "Channel / Sensing Modeling",
        "description": "Channel estimation, propagation modeling, digital twins for wireless",
        "metaclaw_tool": "scene_ir + coverage_map + twin_ir + future scan-to-RF twin",
        "status": "done",
        "example_papers": ["RF-Bouncer (NSDI 2023)", "NeRF2 (MobiCom 2023)", "RF Genesis (SenSys 2023)"],
    },
    {
        "id": "other",
        "label": "Other",
        "description": "Papers not fitting the above categories",
        "metaclaw_tool": "general paper_extractor",
        "status": "n/a",
        "example_papers": [],
    },
]

TAXONOMY_BY_ID = {item["id"]: item for item in DEFAULT_TAXONOMY}
CATEGORY_PRIORITY = [
    "coverage_optimization",
    "rf_sensing",
    "channel_sensing_modeling",
    "ris_phase_design",
    "sim_to_real_gap",
    "on_device_llm",
    "ai_infrastructure",
    "federated_learning",
    "satellite_ntn",
    "network_management",
    "metasurface_design",
    "other",
]


def get_default_taxonomy() -> List[Dict[str, Any]]:
    return copy.deepcopy(DEFAULT_TAXONOMY)


def _stringify(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple, set)):
        return " ".join(_stringify(item) for item in value if item is not None)
    if isinstance(value, dict):
        return " ".join(f"{k} {_stringify(v)}" for k, v in value.items())
    return str(value)


def _text_blob(record: Mapping[str, Any], canonical: Mapping[str, Any]) -> str:
    parts = [
        record.get("paper_title"),
        record.get("title"),
        record.get("label"),
        record.get("description"),
        record.get("paper_file"),
        record.get("pdf_path"),
        canonical.get("physics_domain"),
        canonical.get("pattern"),
        canonical.get("outputs"),
        canonical.get("application_context"),
        canonical.get("modality"),
        canonical.get("model_stack"),
        canonical.get("control_loop"),
        canonical.get("deployment"),
        canonical.get("measurement"),
        canonical.get("digital_twin"),
        canonical.get("provenance"),
    ]
    return _stringify(parts).lower()


def _contains_any(text: str, keywords: Sequence[str]) -> bool:
    return any(keyword in text for keyword in keywords)


def _append_score(scores: Dict[str, int], reasons: Dict[str, List[str]], category: str, amount: int, reason: str) -> None:
    scores[category] = scores.get(category, 0) + amount
    reasons.setdefault(category, []).append(reason)


def _has_pattern_definition(pattern: Any) -> bool:
    """Recognize the family in both canonical and engine-specific profiles.

    Canonical 1.0 stores a string; the Polar-SRR handoff stores a mapping
    containing ``family`` and geometric parameters. Other shapes are not
    evidence of a pattern, and must not make challenge-index startup fail.
    """

    family = pattern.get("family") if isinstance(pattern, Mapping) else pattern
    return isinstance(family, str) and family.strip().lower() not in {"", "none"}


def _score_categories(record: Mapping[str, Any], canonical: Mapping[str, Any]) -> Tuple[Dict[str, int], Dict[str, List[str]]]:
    scores: Dict[str, int] = {item["id"]: 0 for item in DEFAULT_TAXONOMY}
    reasons: Dict[str, List[str]] = {}

    text = _text_blob(record, canonical)
    application = canonical.get("application_context") if isinstance(canonical.get("application_context"), dict) else {}
    modality = canonical.get("modality") if isinstance(canonical.get("modality"), dict) else {}
    model_stack = canonical.get("model_stack") if isinstance(canonical.get("model_stack"), dict) else {}
    control_loop = canonical.get("control_loop") if isinstance(canonical.get("control_loop"), dict) else {}
    fabrication = canonical.get("fabrication") if isinstance(canonical.get("fabrication"), dict) else {}
    measurement = canonical.get("measurement") if isinstance(canonical.get("measurement"), dict) else {}
    deployment = canonical.get("deployment") if isinstance(canonical.get("deployment"), dict) else {}
    digital_twin = canonical.get("digital_twin") if isinstance(canonical.get("digital_twin"), dict) else {}
    provenance = canonical.get("provenance") if isinstance(canonical.get("provenance"), dict) else {}
    design_flags = canonical.get("design_flags") if isinstance(canonical.get("design_flags"), dict) else {}

    task_type = str(application.get("task_type") or "").lower()
    objective = str(application.get("objective") or "").lower()
    primary_modality = str(modality.get("primary") or "").lower()
    training_mode = str(model_stack.get("training_mode") or "").lower()
    deployment_target = str(model_stack.get("deployment_target") or "").lower()
    model_family = str(model_stack.get("family") or "").lower()
    control_target = str(control_loop.get("control_target") or "").lower()
    update_policy = str(control_loop.get("update_policy") or "").lower()

    if task_type == "coverage" or _contains_any(text, ("coverage", "dead zone", "steering", "signal steering")):
        _append_score(scores, reasons, "coverage_optimization", 6, "coverage-oriented task or objective")
    if _contains_any(text, ("beamforming", "beam steering", "steer", "coverage map", "dead-zone")):
        _append_score(scores, reasons, "coverage_optimization", 3, "beam/coverage optimization keywords")
    if str(deployment.get("mounting_surface") or "").lower() in {"wall", "ceiling"}:
        _append_score(scores, reasons, "coverage_optimization", 1, "deployment on wall/ceiling surface")

    if bool(design_flags.get("reconfigurable")):
        _append_score(scores, reasons, "ris_phase_design", 4, "reconfigurable surface")
    if _contains_any(" ".join([text, control_target, update_policy]), ("phase", "pin diode", "switch", "state", "beam")):
        _append_score(scores, reasons, "ris_phase_design", 5, "phase/state control language")
    if _contains_any(text, ("anomalous reflection", "reflection phase", "phase profile", "phase map")):
        _append_score(scores, reasons, "ris_phase_design", 4, "explicit RIS phase-profile wording")

    if "sensing" in task_type or _contains_any(text, ("gesture", "health", "glucose", "pose", "activity", "respiration", "localization", "imaging")):
        _append_score(scores, reasons, "rf_sensing", 6, "sensing objective or keywords")
    if primary_modality in {"wifi", "rf", "mmwave", "radar", "wireless"}:
        _append_score(scores, reasons, "rf_sensing", 2, "RF-centric sensing modality")
    if _contains_any(_stringify(measurement.get("instrument_types")).lower(), ("vna", "radar", "sdr")):
        _append_score(scores, reasons, "rf_sensing", 1, "RF measurement instrumentation")

    if fabrication.get("fabricated") or provenance.get("fabricated"):
        _append_score(scores, reasons, "sim_to_real_gap", 3, "fabricated artifact reported")
    if measurement.get("measured") or provenance.get("measured"):
        _append_score(scores, reasons, "sim_to_real_gap", 4, "measured results reported")
    if measurement.get("hardware_in_loop") or model_stack.get("hardware_in_the_loop") or model_stack.get("uses_hardware_in_loop"):
        _append_score(scores, reasons, "sim_to_real_gap", 2, "hardware-in-the-loop workflow")

    if training_mode == "federated" or _contains_any(text, ("federated", "client aggregation", "federation")):
        _append_score(scores, reasons, "federated_learning", 8, "federated training language")

    if _contains_any(" ".join([model_family, deployment_target, text]), ("foundation_model", "foundation model", "llm", "lora", "moe", "transformer")):
        _append_score(scores, reasons, "on_device_llm", 3, "foundation-model/LLM stack")
    if _contains_any(" ".join([deployment_target, text]), ("mobile", "npu", "on-device", "on device", "edge", "quantization")):
        _append_score(scores, reasons, "on_device_llm", 5, "edge/mobile deployment target")

    if _contains_any(text, ("gpu cluster", "rdma", "collective", "kv-cache", "serving", "datacenter", "optical fabric", "inference cluster")):
        _append_score(scores, reasons, "ai_infrastructure", 8, "AI infrastructure keywords")

    if _contains_any(text, ("satellite", "ntn", "leo", "starlink", "space")):
        _append_score(scores, reasons, "satellite_ntn", 8, "satellite / NTN keywords")

    if _contains_any(text, ("sdn", "traffic engineering", "routing", "congestion", "slicing", "network operations", "telemetry")):
        _append_score(scores, reasons, "network_management", 7, "network-management keywords")

    if canonical.get("unit_cell") and canonical.get("layers"):
        _append_score(scores, reasons, "metasurface_design", 3, "unit-cell geometry present")
    if _has_pattern_definition(canonical.get("pattern")):
        _append_score(scores, reasons, "metasurface_design", 2, "non-trivial pattern definition")
    if _contains_any(text, ("metasurface", "transmitarray", "unit cell", "inverse design", "metalens", "helmholtz", "nanopillar")):
        _append_score(scores, reasons, "metasurface_design", 4, "metasurface design language")

    if digital_twin:
        _append_score(scores, reasons, "channel_sensing_modeling", 4, "digital-twin metadata present")
    if _contains_any(text, ("channel", "propagation", "ray tracing", "digital twin", "scene reconstruction", "neural rf", "nerf", "wireless twin")):
        _append_score(scores, reasons, "channel_sensing_modeling", 6, "channel/modeling keywords")

    return scores, reasons


def _pick_primary_category(scores: Mapping[str, int]) -> str:
    best_score = max(scores.values()) if scores else 0
    if best_score <= 0:
        return "other"
    for category in CATEGORY_PRIORITY:
        if scores.get(category, 0) == best_score:
            return category
    return "other"


def _pick_secondary_categories(scores: Mapping[str, int], primary: str) -> List[str]:
    primary_score = scores.get(primary, 0)
    secondary: List[str] = []
    threshold = max(3, primary_score - 2)
    for category in CATEGORY_PRIORITY:
        if category == primary or category == "other":
            continue
        if scores.get(category, 0) >= threshold:
            secondary.append(category)
    return secondary


def _infer_relevance(primary: str, secondary: Sequence[str], canonical: Mapping[str, Any]) -> str:
    high_categories = {
        "coverage_optimization",
        "ris_phase_design",
        "rf_sensing",
        "sim_to_real_gap",
        "metasurface_design",
        "channel_sensing_modeling",
    }
    medium_categories = {"on_device_llm", "satellite_ntn", "network_management", "federated_learning"}
    if primary in high_categories:
        return "high"
    if primary in medium_categories:
        if canonical.get("physics_domain") in {"rf", "electromagnetics", "optics", "acoustics"}:
            return "medium"
        return "low"
    if any(category in high_categories for category in secondary):
        return "high"
    return "low"


def _taxonomy_item(category: str) -> Dict[str, Any]:
    return TAXONOMY_BY_ID.get(category, TAXONOMY_BY_ID["other"])


def _human_readable_category(category: str) -> str:
    return _taxonomy_item(category)["label"]


def _challenge_summary(primary: str, canonical: Mapping[str, Any], text: str) -> str:
    application = canonical.get("application_context") if isinstance(canonical.get("application_context"), dict) else {}
    objective = str(application.get("objective") or application.get("task_type") or "").strip()
    modality = canonical.get("modality") if isinstance(canonical.get("modality"), dict) else {}
    primary_modality = str(modality.get("primary") or canonical.get("physics_domain") or "wireless").strip()

    if primary == "coverage_optimization":
        return f"Targets {objective or 'coverage steering'} and needs scene-specific RIS placement and coverage verification."
    if primary == "ris_phase_design":
        return "Needs per-element phase/state design for a programmable surface under deployment constraints."
    if primary == "rf_sensing":
        return f"Uses {primary_modality or 'RF'} sensing for {objective or 'scene/user inference'} and still depends on calibration-heavy workflows."
    if primary == "sim_to_real_gap":
        return "Reports fabricated or measured behavior, but leaves the simulation-to-measurement loop manual and hard to reproduce."
    if primary == "on_device_llm":
        return f"Pushes {objective or 'foundation-model inference'} onto mobile or edge hardware with tight resource limits."
    if primary == "ai_infrastructure":
        return "Focuses on scaling AI serving/training infrastructure, with deployment coordination as the core systems challenge."
    if primary == "federated_learning":
        return "Optimizes distributed model training under client heterogeneity, privacy, or personalization constraints."
    if primary == "satellite_ntn":
        return "Extends connectivity or sensing into non-terrestrial settings where deployment geometry and link dynamics dominate."
    if primary == "network_management":
        return "Manages network behavior under changing load, topology, or policy requirements."
    if primary == "channel_sensing_modeling":
        return "Builds channel or scene models that need stronger grounding between environment geometry and RF behavior."
    if primary == "metasurface_design":
        return "Describes a structured unit-cell or programmable-surface design that still needs a reproducible simulation-to-deployment record."
    return f"Addresses {_human_readable_category(primary).lower()} with limited structured design metadata."


def _metaclaw_better_summary(primary: str, secondary: Sequence[str]) -> str:
    primary_tool = _taxonomy_item(primary)["metaclaw_tool"]
    if primary == "sim_to_real_gap":
        return f"MetaClaw can keep the record grounded with {primary_tool}, so fabrication and measurement data stay attached to the design intent."
    if primary == "channel_sensing_modeling":
        return f"MetaClaw can connect unit-cell intent to room-scale twins with {primary_tool}, instead of leaving channel models detached from deployment."
    if secondary:
        secondary_tools = ", ".join(_taxonomy_item(category)["metaclaw_tool"] for category in secondary[:2])
        return f"MetaClaw can improve this with {primary_tool}, then layer in {secondary_tools} for the adjacent system gaps."
    return f"MetaClaw can improve this with {primary_tool}, keeping the workflow machine-readable from paper to deployment."


def _portable_title(record: Mapping[str, Any], source_path: Optional[Path]) -> str:
    candidates = [
        record.get("paper_title"),
        record.get("title"),
        record.get("label"),
        record.get("paper_file"),
        record.get("pdf_path"),
    ]
    for candidate in candidates:
        text = str(candidate or "").strip()
        if not text:
            continue
        text = Path(text).stem.replace("_", " ").strip()
        if text:
            return text
    return source_path.stem.replace("_", " ") if source_path else "unknown paper"


def _infer_conf_year(record: Mapping[str, Any], source_path: Optional[Path]) -> Tuple[Optional[str], Optional[int]]:
    blobs = [
        str(record.get("paper_file") or ""),
        str(record.get("pdf_path") or ""),
        str(record.get("paper_title") or ""),
        str(record.get("title") or ""),
        str(source_path or ""),
    ]
    joined = " ".join(blobs)
    conf = None
    for candidate in KNOWN_CONFERENCES:
        if candidate.lower() in joined.lower():
            conf = candidate
            break
    year = None
    match = YEAR_RE.search(joined)
    if match:
        year = int(match.group(1))
    return conf, year


def _canonical_from_record(record: Mapping[str, Any]) -> Optional[Dict[str, Any]]:
    canonical = record.get("canonical")
    if isinstance(canonical, dict):
        return canonical
    canonical_ir = record.get("canonical_ir")
    if isinstance(canonical_ir, dict):
        return canonical_ir
    if "unit_cell" in record and "layers" in record:
        return dict(record)
    return None


def load_record(path: Path) -> Optional[Dict[str, Any]]:
    try:
        payload = read_yaml(path)
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None
    canonical = _canonical_from_record(payload)
    if not canonical:
        return None
    result = dict(payload)
    result["_source_path"] = str(path)
    result["_canonical"] = canonical
    return result


def build_challenge_entry(record: Mapping[str, Any], *, source_path: Optional[Path] = None) -> Dict[str, Any]:
    canonical = _canonical_from_record(record) or {}
    scores, reasons = _score_categories(record, canonical)
    primary = _pick_primary_category(scores)
    secondary = _pick_secondary_categories(scores, primary)
    conf, year = _infer_conf_year(record, source_path)
    title = _portable_title(record, source_path)
    challenge_summary = _challenge_summary(primary, canonical, _text_blob(record, canonical))
    metaclaw_better = _metaclaw_better_summary(primary, secondary)

    entry: Dict[str, Any] = {
        "title": title,
        "conf": conf,
        "year": year,
        "category": primary,
        "secondary_categories": secondary,
        "metaclaw_relevance": _infer_relevance(primary, secondary, canonical),
        "challenge_summary": challenge_summary,
        "metaclaw_better_summary": metaclaw_better,
        "metaclaw_tool": _taxonomy_item(primary)["metaclaw_tool"],
        "tool_candidates": [_taxonomy_item(primary)["metaclaw_tool"]]
        + [_taxonomy_item(category)["metaclaw_tool"] for category in secondary],
        "classification_reasons": reasons.get(primary, []),
    }

    authors = record.get("authors")
    if authors:
        entry["authors"] = authors
    paper_file = record.get("paper_file") or record.get("pdf_path")
    if paper_file:
        entry["filename"] = Path(str(paper_file)).name
    if source_path:
        entry["source_record"] = str(source_path)

    return entry


def iter_record_paths(root: Path) -> Iterable[Path]:
    # YAML owns current records. A same-stem predecessor is read only when
    # no canonical record exists; invalid YAML never enables legacy fallback.
    candidates = sorted(path for suffix in ("*.yaml", "*.yml", "*.json") for path in root.rglob(suffix))
    for path in candidates:
        if path.stem in {"challenge_index", "batch_extraction_log", "batch-extraction-log", "manifest"}:
            continue
        if path.suffix == ".json" and any(path.with_suffix(ext).exists() for ext in (".yaml", ".yml")):
            continue
        if path.suffix == ".yml" and path.with_suffix(".yaml").exists():
            continue
        yield path


def resolve_index_path(index_path: Path) -> Path:
    """Select current YAML, or an unchanged legacy file when YAML is absent."""
    path = Path(index_path)
    if path.suffix.lower() in {".yaml", ".yml"}:
        if path.exists() or path.is_symlink():
            return path
        legacy = path.with_suffix(".json")
        return legacy if legacy.exists() or legacy.is_symlink() else path
    if path.suffix.lower() == ".json":
        for suffix in (".yaml", ".yml"):
            canonical = path.with_suffix(suffix)
            if canonical.exists() or canonical.is_symlink():
                return canonical
    return path


def build_index_from_directory(root: Path) -> List[Dict[str, Any]]:
    entries: List[Dict[str, Any]] = []
    for path in iter_record_paths(root):
        record = load_record(path)
        if not record:
            continue
        entries.append(build_challenge_entry(record, source_path=path))
    entries.sort(key=lambda item: (-(item.get("year") or 0), item.get("conf") or "", item.get("title") or ""))
    return entries


def load_index(
    index_path: Path,
    *,
    max_bytes: int = MAX_CHALLENGE_INDEX_BYTES,
    max_records: int = MAX_CHALLENGE_INDEX_RECORDS,
) -> List[Dict[str, Any]]:
    """Load a bounded UTF-8 challenge index containing only object records."""
    path = resolve_index_path(index_path)
    if max_bytes <= 0 or max_records <= 0:
        raise ValueError("Challenge index limits must be positive")
    if path.is_symlink():
        raise ChallengeIndexError("Challenge index must not be a symbolic link")

    with path.open("rb") as stream:
        metadata = os.fstat(stream.fileno())
        if not stat.S_ISREG(metadata.st_mode):
            raise ChallengeIndexError("Challenge index must be a regular file")
        if metadata.st_size > max_bytes:
            raise ChallengeIndexError(
                f"Challenge index exceeds the {max_bytes}-byte limit"
            )
        raw = stream.read(max_bytes + 1)
    if len(raw) > max_bytes:
        raise ChallengeIndexError(f"Challenge index exceeds the {max_bytes}-byte limit")

    try:
        payload = loads(raw.decode("utf-8"), max_bytes=max_bytes)
    except (UnicodeDecodeError, YamlError, RecursionError) as exc:
        raise ChallengeIndexError("Challenge index must be valid UTF-8 YAML") from exc
    if not isinstance(payload, list):
        raise ChallengeIndexError("Challenge index root must be a YAML sequence")
    if len(payload) > max_records:
        raise ChallengeIndexError(
            f"Challenge index exceeds the {max_records}-record limit"
        )

    records: List[Dict[str, Any]] = []
    for position, record in enumerate(payload):
        if not isinstance(record, Mapping):
            raise ChallengeIndexError(
                f"Challenge index record {position} must be a YAML mapping"
            )
        records.append(dict(record))
    return records


def write_index(entries: Sequence[Mapping[str, Any]], output_path: Path) -> None:
    """Atomically publish a bounded challenge index beside a private temp file."""
    if len(entries) > MAX_CHALLENGE_INDEX_RECORDS:
        raise ChallengeIndexError(
            f"Challenge index exceeds the {MAX_CHALLENGE_INDEX_RECORDS}-record limit"
        )
    records: List[Dict[str, Any]] = []
    for position, record in enumerate(entries):
        if not isinstance(record, Mapping):
            raise ChallengeIndexError(
                f"Challenge index record {position} must be a YAML mapping"
            )
        records.append(dict(record))

    encoded = dumps(records, max_bytes=MAX_CHALLENGE_INDEX_BYTES).encode("utf-8")
    if len(encoded) > MAX_CHALLENGE_INDEX_BYTES:
        raise ChallengeIndexError(
            f"Challenge index exceeds the {MAX_CHALLENGE_INDEX_BYTES}-byte limit"
        )

    output_path = Path(output_path)
    if output_path.suffix.lower() not in {".yaml", ".yml"}:
        raise ChallengeIndexError("New challenge indexes require a .yaml or .yml destination")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.is_symlink():
        raise ChallengeIndexError("Challenge index output must not be a symbolic link")

    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{output_path.name}.",
        suffix=".tmp",
        dir=str(output_path.parent),
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary_path, output_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a MetaClaw challenge index from extracted paper records")
    parser.add_argument("--input-dir", default=str(DEFAULT_SKILLS_DIR), help="Directory containing skill or extracted YAML records (legacy flow files readable)")
    parser.add_argument("--output", default=str(DEFAULT_INDEX_PATH), help="Where to write challenge_index.yaml")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_dir = Path(args.input_dir)
    output_path = Path(args.output)
    entries = build_index_from_directory(input_dir)
    write_index(entries, output_path)
    print(f"Wrote {len(entries)} challenge entries to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
