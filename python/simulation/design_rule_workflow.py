from __future__ import annotations

import json
import math
from metaclaw_core import yaml_io
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional


ROOT = Path(__file__).resolve().parent
REPO_ROOT = ROOT.parent.parent
PAPERS_DIR = REPO_ROOT / "papers"
SKILLS_DIR = ROOT / "skills"
LIGHT_SPEED_M_PER_S = 299_792_458.0
WORKFLOW_TRACE_ORDER = [
    "command_received",
    "intent_parsed",
    "skill_search",
    "skill_selected",
    "skill_read",
    "formula_extraction",
    "parameter_derivation",
    "cad_generation",
    "hfss_setup",
    "hfss_readback",
    "final_report",
]


def _tokenize(text: str) -> List[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _load_skill_file(path: Path) -> Optional[Dict[str, Any]]:
    try:
        payload = yaml_io.read_yaml(path, max_bytes=1024 * 1024)
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None
    payload = dict(payload)
    payload["_source_path"] = str(path)
    payload["_source_file"] = path.name
    return payload


def load_design_rule_skills(skills_dir: Path = SKILLS_DIR) -> List[Dict[str, Any]]:
    if not skills_dir.is_dir():
        return []
    skills: List[Dict[str, Any]] = []
    for path in sorted(skills_dir.glob("*.yaml")):
        payload = _load_skill_file(path)
        if payload:
            skills.append(payload)
    return skills


def _skill_keywords(skill: Mapping[str, Any]) -> List[str]:
    raw_values: List[Any] = []
    for key in ("keywords", "tags"):
        value = skill.get(key)
        if isinstance(value, list):
            raw_values.extend(value)
    for key in ("key", "label", "title", "paper_title", "description", "hfss_pattern", "source_type", "paper_file"):
        value = skill.get(key)
        if isinstance(value, str):
            raw_values.append(value)

    canonical = skill.get("canonical")
    if isinstance(canonical, Mapping):
        for value in canonical.values():
            if isinstance(value, str):
                raw_values.append(value)
            elif isinstance(value, Mapping):
                raw_values.extend(str(item) for item in value.values() if isinstance(item, str))

    keywords: List[str] = []
    seen = set()
    for value in raw_values:
        text = str(value).strip()
        if not text:
            continue
        lowered = text.lower()
        if lowered in seen:
            continue
        seen.add(lowered)
        keywords.append(text)
    return keywords


def _keyword_matches(command: str, keywords: Iterable[str]) -> List[str]:
    command_lower = command.lower()
    command_tokens = set(_tokenize(command))
    matches: List[str] = []
    for keyword in keywords:
        keyword_lower = keyword.lower().strip()
        if not keyword_lower:
            continue
        keyword_tokens = set(_tokenize(keyword_lower))
        if keyword_lower in command_lower or (keyword_tokens and keyword_tokens <= command_tokens):
            matches.append(keyword)
    return matches


def search_design_rule_skills(command: str, skills_dir: Path = SKILLS_DIR) -> Dict[str, Any]:
    skills = load_design_rule_skills(skills_dir)
    scored: List[Dict[str, Any]] = []
    command_tokens = set(_tokenize(command))
    for skill in skills:
        keywords = _skill_keywords(skill)
        matches = _keyword_matches(command, keywords)
        score = len(matches) * 10
        key = str(skill.get("key") or "").lower()
        if "latching" in command_tokens and "latching" in " ".join(keywords).lower():
            score += 8
        if "button" in command_tokens and "button" in " ".join(keywords).lower():
            score += 8
        if "60" in command_tokens and "60" in " ".join(keywords).lower():
            score += 6
        if key == "rf_latching_retroreflector_button":
            score += 3
        if score > 0:
            scored.append(
                {
                    "score": score,
                    "skill": skill,
                    "matched_keywords": matches,
                    "source_path": skill.get("_source_path"),
                }
            )

    scored.sort(key=lambda item: (-int(item["score"]), str(item["skill"].get("key") or "")))
    selected = scored[0] if scored else None
    return {
        "available_count": len(skills),
        "matches": scored,
        "selected": selected,
    }


def extract_frequency_ghz(command: str, fallback: float = 60.0) -> float:
    match = re.search(r"\b([0-9]+(?:\.[0-9]+)?)\s*ghz\b", command, re.IGNORECASE)
    if not match:
        return fallback
    try:
        return float(match.group(1))
    except ValueError:
        return fallback


def derive_latching_button_parameters(
    command: str,
    selected_skill: Optional[Mapping[str, Any]] = None,
) -> Dict[str, Any]:
    defaults = {}
    if selected_skill and isinstance(selected_skill.get("derived_parameters"), Mapping):
        defaults = dict(selected_skill.get("derived_parameters") or {})

    frequency_ghz = extract_frequency_ghz(command, float(defaults.get("frequency_ghz", 60.0)))
    wavelength_mm = LIGHT_SPEED_M_PER_S / (frequency_ghz * 1e9) * 1000.0
    travel_distance_mm = float(defaults.get("travel_distance_mm", round(wavelength_mm / 4.0, 3)))
    z_unlatched_mm = float(defaults.get("z_unlatched_mm", 0.0))
    z_latched_mm = float(defaults.get("z_latched_mm", z_unlatched_mm + travel_distance_mm))
    patch_array_rows = int(defaults.get("patch_array_rows", 3))
    patch_array_cols = int(defaults.get("patch_array_cols", 3))
    top_patch_pairs = int(defaults.get("top_patch_pairs", 4))
    delta_phi_rad = 4.0 * math.pi * travel_distance_mm / wavelength_mm

    return {
        "frequency_ghz": frequency_ghz,
        "wavelength_mm": wavelength_mm,
        "travel_distance_mm": travel_distance_mm,
        "z_unlatched_mm": z_unlatched_mm,
        "z_latched_mm": z_latched_mm,
        "patch_array_rows": patch_array_rows,
        "patch_array_cols": patch_array_cols,
        "top_patch_pairs": top_patch_pairs,
        "round_trip_phase_shift_rad": delta_phi_rad,
        "round_trip_phase_shift_deg": delta_phi_rad * 180.0 / math.pi,
    }


def _extract_formulas(skill: Optional[Mapping[str, Any]]) -> List[Dict[str, str]]:
    if not skill:
        return []
    formulas = skill.get("formulas")
    extracted: List[Dict[str, str]] = []
    if isinstance(formulas, list):
        for item in formulas:
            if isinstance(item, Mapping):
                expression = str(item.get("expression") or "").strip()
                if not expression:
                    continue
                extracted.append(
                    {
                        "name": str(item.get("name") or expression),
                        "expression": expression,
                        "description": str(item.get("description") or ""),
                    }
                )
            elif isinstance(item, str) and item.strip():
                extracted.append({"name": item.strip(), "expression": item.strip(), "description": ""})
    return extracted


def _extract_design_rules(skill: Optional[Mapping[str, Any]]) -> List[str]:
    if not skill:
        return []
    rules = skill.get("design_rules")
    if not isinstance(rules, list):
        return []
    return [str(rule).strip() for rule in rules if str(rule).strip()]


def _trace_step(step: str, description: str, status: str = "completed", **extra: Any) -> Dict[str, Any]:
    payload = {
        "step": step,
        "description": description,
        "status": status,
    }
    payload.update(extra)
    return payload


def build_latching_button_workflow(command: str, skills_dir: Path = SKILLS_DIR) -> Dict[str, Any]:
    search = search_design_rule_skills(command, skills_dir)
    selected_match = search.get("selected") if isinstance(search, Mapping) else None
    selected_skill = None
    matched_keywords: List[str] = []
    if isinstance(selected_match, Mapping):
        selected_skill = selected_match.get("skill") if isinstance(selected_match.get("skill"), Mapping) else None
        matched_keywords = [str(item) for item in selected_match.get("matched_keywords", [])]

    formulas = _extract_formulas(selected_skill)
    design_rules = _extract_design_rules(selected_skill)
    derived_parameters = derive_latching_button_parameters(command, selected_skill)
    paper_file = str(selected_skill.get("paper_file") or "") if selected_skill else ""
    paper_path = str((PAPERS_DIR / paper_file).resolve()) if paper_file else ""
    selected_source = {
        "key": str(selected_skill.get("key") or "") if selected_skill else "",
        "title": str(selected_skill.get("title") or selected_skill.get("label") or "") if selected_skill else "",
        "label": str(selected_skill.get("label") or "") if selected_skill else "",
        "source_type": str(selected_skill.get("source_type") or "") if selected_skill else "",
        "paper_file": paper_file,
        "paper_path": paper_path,
        "source_path": str(selected_skill.get("_source_path") or "") if selected_skill else "",
        "source_file": str(selected_skill.get("_source_file") or "") if selected_skill else "",
    }

    trace = [
        _trace_step("command_received", "User command received.", command=command),
        _trace_step(
            "intent_parsed",
            "Intent parsed as electromechanical/multiphysics RF latching-button generation.",
            intent="multiphysics_generate",
        ),
        _trace_step(
            "skill_search",
            "Searched local Web UI skill/design-rule catalog.",
            available_sources=search.get("available_count", 0),
            match_count=len(search.get("matches", [])),
        ),
        _trace_step(
            "skill_selected",
            "Selected the highest-scoring local design-rule source.",
            selected_source=selected_source,
            matched_keywords=matched_keywords,
            status="completed" if selected_skill else "warning",
        ),
        _trace_step(
            "skill_read",
            "Read the selected local skill/design-rule entry from disk.",
            source_path=selected_source["source_path"],
            status="completed" if selected_skill else "warning",
        ),
        _trace_step(
            "formula_extraction",
            "Extracted formulas and design rules from the selected entry.",
            formulas=formulas,
            design_rules=design_rules,
            status="completed" if formulas or design_rules else "warning",
        ),
        _trace_step(
            "parameter_derivation",
            "Derived task parameters from the extracted formulas.",
            derived_parameters=derived_parameters,
        ),
        _trace_step("cad_generation", "CadQuery CAD generation pending.", status="pending"),
        _trace_step("hfss_setup", "HFSS/PyAEDT setup pending.", status="pending"),
        _trace_step("hfss_readback", "HFSS/PyAEDT readback pending.", status="pending"),
        _trace_step("final_report", "Final workflow report pending.", status="pending"),
    ]

    return {
        "workflow_trace": trace,
        "selected_skill": selected_source,
        "matched_keywords": matched_keywords,
        "formulas": formulas,
        "design_rules": design_rules,
        "derived_parameters": derived_parameters,
        "search": {
            "available_sources": search.get("available_count", 0),
            "match_count": len(search.get("matches", [])),
        },
    }


def mark_workflow_step(
    workflow: Mapping[str, Any],
    step: str,
    *,
    status: str = "completed",
    description: Optional[str] = None,
    **extra: Any,
) -> List[Dict[str, Any]]:
    trace = [dict(item) for item in workflow.get("workflow_trace", []) if isinstance(item, Mapping)]
    for item in trace:
        if item.get("step") == step:
            item["status"] = status
            if description:
                item["description"] = description
            item.update(extra)
            break
    return trace
