"""
Smoke/default metadata check for implemented skills, with an opt-in full HFSS sweep.

Default mode is intentionally light-weight so broad test runs do not launch
HFSS. Use --full or METACLAW_RUN_HFSS_SKILL_SWEEP=1 to run the full
model/simulate/report loop.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path
from typing import Dict


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.chdir(HERE)

from modules.skill_profiles import is_hfss_skill_profile, load_skill_profiles
from modules.pyaedt_integration import (
    create_empty_hfss_project,
    generate_report_step3,
    model_unit_cell_basic,
    run_simulation_step2,
)
import modules.pyaedt_integration as pai


REQUIRED_DEFAULT_KEYS = (
    "frequency_ghz",
    "substrate_material",
    "metal_material",
    "substrate_er",
    "substrate_thickness",
    "cell_width",
    "cell_height",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate MetaClaw implemented skills.")
    parser.add_argument("--full", action="store_true", help="Run the full HFSS modeling/simulation/report sweep.")
    return parser.parse_args()


def full_mode_requested(args: argparse.Namespace) -> bool:
    return args.full or os.environ.get("METACLAW_RUN_HFSS_SKILL_SWEEP") == "1"


def implemented_skills() -> Dict[str, Dict[str, object]]:
    skills = load_skill_profiles()
    return {
        key: value
        for key, value in skills.items()
        if (
            is_hfss_skill_profile(value)
            and value.get("status") == "production"
            and value.get("implemented") is True
            and value.get("ui_enabled") is True
        )
    }


def smoke_validate(skills: Dict[str, Dict[str, object]]) -> int:
    print(f"Smoke-checking {len(skills)} implemented skills...", flush=True)
    if not skills:
        print("ERROR: No implemented skills found.", flush=True)
        return 1

    failures = []
    for skill_key, skill in sorted(skills.items()):
        defaults = skill.get("defaults", {})
        if not isinstance(defaults, dict):
            failures.append(f"{skill_key}: defaults missing or not a dict")
            continue

        missing = [key for key in REQUIRED_DEFAULT_KEYS if key not in defaults]
        if missing:
            failures.append(f"{skill_key}: missing defaults {', '.join(missing)}")
            continue

        pattern = str(skill.get("hfss_pattern") or "").strip()
        if not pattern:
            failures.append(f"{skill_key}: hfss_pattern missing")

    if failures:
        print("Metadata failures:", flush=True)
        for failure in failures[:20]:
            print(f"  - {failure}", flush=True)
        return 1

    print("Smoke metadata check passed.", flush=True)
    for skill_key, skill in list(sorted(skills.items()))[:8]:
        defaults = skill.get("defaults", {})
        print(
            f"  {skill_key}: {skill.get('hfss_pattern', 'unknown')} @ {defaults.get('frequency_ghz')} GHz",
            flush=True,
        )
    return 0


def full_hfss_available() -> bool:
    return bool(getattr(pai, "ENABLE_REAL_HFSS", False)) and bool(getattr(pai, "PYAEDT_AVAILABLE", False))


def _close_hfss_session() -> None:
    try:
        hfss = getattr(pai, "_global_hfss_instance", None)
        if hfss:
            hfss.close_desktop()
    except Exception:
        pass
    pai._global_hfss_instance = None
    pai._global_desktop_instance = None
    pai._global_simulator = None


def _csv_row_count(csv_path: str) -> int:
    try:
        with open(csv_path, "r", encoding="utf-8", newline="") as handle:
            reader = csv.reader(handle)
            rows = list(reader)
        return max(0, len(rows) - 1)
    except Exception:
        return 0


def run_full_sweep(skills: Dict[str, Dict[str, object]]) -> int:
    if not full_hfss_available():
        print("SKIP: Real HFSS/PyAEDT is unavailable for the full sweep on this machine.", flush=True)
        return 0

    print(f"Running full HFSS sweep for {len(skills)} implemented skills...", flush=True)
    print("=" * 60, flush=True)

    results = {}
    for skill_key, skill in sorted(skills.items()):
        defaults = skill.get("defaults", {})
        hfss_profile = skill.get("hfss", {})
        pattern = skill.get("hfss_pattern", "cross_dipole")
        frequency_ghz = defaults.get("frequency_ghz", 10.0)

        print(f"\n--- {skill_key} (pattern={pattern}, freq={frequency_ghz} GHz) ---", flush=True)

        try:
            create_empty_hfss_project()
        except Exception:
            pass

        started_at = time.time()
        try:
            model_result = model_unit_cell_basic(
                pattern_type=pattern,
                frequency_ghz=frequency_ghz,
                substrate_material=defaults.get("substrate_material", "FR4_epoxy"),
                metal_material=defaults.get("metal_material", "copper"),
                substrate_er=defaults.get("substrate_er", 4.4),
                substrate_thickness=defaults.get("substrate_thickness", 1.6),
                cell_width_mm=defaults.get("cell_width", 10.0),
                cell_height_mm=defaults.get("cell_height", 10.0),
                skill_key=skill_key,
                hfss_profile=hfss_profile,
                force_two_port=skill.get("simulation", {}).get("force_two_port", False),
            )
            model_ok = bool(model_result.get("success", False))
            model_error = str(model_result.get("error", ""))[:120] if not model_ok else ""
            print(f"  Model: {model_ok} ({time.time() - started_at:.0f}s) {model_error}", flush=True)
        except Exception as exc:
            model_ok = False
            print(f"  Model EXCEPTION: {str(exc)[:120]}", flush=True)

        sim_ok = False
        if model_ok:
            started_at = time.time()
            try:
                simulation_result = run_simulation_step2()
                sim_ok = bool(simulation_result.get("success", False))
                sim_error = str(simulation_result.get("error", ""))[:120] if not sim_ok else ""
                print(f"  Sim: {sim_ok} ({time.time() - started_at:.0f}s) {sim_error}", flush=True)
            except Exception as exc:
                print(f"  Sim EXCEPTION: {str(exc)[:120]}", flush=True)

        report_ok = False
        if sim_ok:
            try:
                report_result = generate_report_step3()
                report_ok = bool(report_result.get("success", False))
                csv_file = str(report_result.get("csv_file", ""))
                if report_ok and csv_file and os.path.exists(csv_file):
                    print(f"  Report: OK ({_csv_row_count(csv_file)} freq points)", flush=True)
                else:
                    print(f"  Report: {report_ok}", flush=True)
            except Exception as exc:
                print(f"  Report EXCEPTION: {str(exc)[:80]}", flush=True)

        results[skill_key] = {"model": model_ok, "sim": sim_ok, "report": report_ok}
        _close_hfss_session()

    print("\n" + "=" * 60, flush=True)
    print("SUMMARY:", flush=True)

    failures = []
    for skill_key, status in sorted(results.items()):
        label = "PASS" if status["report"] else ("SIM_FAIL" if status["model"] else "MODEL_FAIL")
        print(f"  {skill_key:20s}: {label}", flush=True)
        if label != "PASS":
            failures.append(skill_key)

    return 1 if failures else 0


def main() -> int:
    args = parse_args()
    skills = implemented_skills()
    if full_mode_requested(args):
        return run_full_sweep(skills)
    return smoke_validate(skills)


if __name__ == "__main__":
    sys.exit(main())
