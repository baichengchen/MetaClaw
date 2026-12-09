"""Overnight evaluation of the efficiency advisor.

Comprehensive sweep across all skills, frequency bands, engine
configurations, and constraint scenarios. Outputs a YAML report
and summary CSV for analysis.

Usage:
    python eval_efficiency.py                # full evaluation
    python eval_efficiency.py --quick        # quick smoke test
"""

from __future__ import annotations

import argparse
import csv
from metaclaw_core import yaml_io
from datetime import datetime, timezone
import os
import sys
import time
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulation.efficiency_advisor import recommend, ENGINE_PROFILES

SKILLS_DIR = Path(__file__).resolve().parent / "skills"
OUTPUT_DIR = Path(__file__).resolve().parent.parent.parent / "output" / "eval"

# ---------------------------------------------------------------------------
# Evaluation configurations
# ---------------------------------------------------------------------------

FREQ_BANDS = [0.9, 2.4, 5.5, 10, 24, 28, 60, 77, 110, 160]

ENGINE_CONFIGS = {
    "all":       sorted(ENGINE_PROFILES.keys()),
    "hfss_only": ["hfss"],
    "no_hfss":   [e for e in ENGINE_PROFILES if e != "hfss"],
    "tmm_only":  ["tmm"],
    "cheap":     ["tmm", "witwin"],
    "mid":       ["tmm", "openems"],
    "full_wave": ["openems", "hfss"],
}


def get_all_skills() -> list[str]:
    return sorted(
        f.stem for f in SKILLS_DIR.iterdir()
        if f.is_file() and f.suffix == ".yaml"
    )


# ---------------------------------------------------------------------------
# Evaluation 1: Skill × Frequency sweep
# ---------------------------------------------------------------------------

def eval_skill_freq_sweep(skills: list[str], freqs: list[float]) -> list[dict]:
    """For every (skill, frequency), recommend with all engines and HFSS-only."""
    results = []
    for sk, freq in product(skills, freqs):
        r_all = recommend(sk, {"frequency_ghz": freq}, ENGINE_CONFIGS["all"])
        r_hfss = recommend(sk, {"frequency_ghz": freq}, ENGINE_CONFIGS["hfss_only"])

        tok_all = r_all["dual_analysis"]["total_tokens"]
        tok_hfss = r_hfss["dual_analysis"]["total_tokens"]
        time_all = r_all["dual_analysis"]["total_time_s"]
        time_hfss = r_hfss["dual_analysis"]["total_time_s"]

        results.append({
            "skill": sk,
            "freq_ghz": freq,
            "H": r_all["complexity"]["H"],
            "V": r_all["prior"]["V"],
            "residual": r_all["residual_bits"],
            "strategy_all": " -> ".join(s["engine"] for s in r_all["strategy"]),
            "tokens_all": tok_all,
            "time_all_s": time_all,
            "tokens_hfss": tok_hfss,
            "time_hfss_s": time_hfss,
            "token_savings_pct": round((1 - tok_all / max(tok_hfss, 1)) * 100, 1),
            "time_savings_pct": round((1 - time_all / max(time_hfss, 0.01)) * 100, 1),
        })
    return results


# ---------------------------------------------------------------------------
# Evaluation 2: Engine configuration comparison
# ---------------------------------------------------------------------------

def eval_engine_configs(skills: list[str]) -> list[dict]:
    """For every (skill, engine_config), measure token and time cost."""
    results = []
    for sk in skills:
        for cfg_name, engines in ENGINE_CONFIGS.items():
            r = recommend(sk, {}, engines)
            results.append({
                "skill": sk,
                "config": cfg_name,
                "engines": ",".join(engines),
                "H": r["complexity"]["H"],
                "V": r["prior"]["V"],
                "residual": r["residual_bits"],
                "strategy": " -> ".join(s["engine"] for s in r["strategy"]),
                "total_tokens": r["dual_analysis"]["total_tokens"],
                "total_time_s": r["dual_analysis"]["total_time_s"],
                "n_phases": len(r["strategy"]),
            })
    return results


# ---------------------------------------------------------------------------
# Evaluation 3: Reasoning budget analysis
# ---------------------------------------------------------------------------

def eval_reasoning_budget(skills: list[str]) -> list[dict]:
    """For each skill, compare reasoning recommendations across engine configs."""
    results = []
    for sk in skills:
        r = recommend(sk, {}, ENGINE_CONFIGS["all"])
        for phase in r["reasoning"]["phases"]:
            tok_opt = phase.get("token_optimal", {})
            time_opt = phase.get("time_optimal", {})
            results.append({
                "skill": sk,
                "phase": phase["phase"],
                "engine": phase["engine"],
                "token_optimal_model": tok_opt.get("model", ""),
                "token_optimal_label": tok_opt.get("label", ""),
                "token_optimal_L": tok_opt.get("tokens_per_iter", 0),
                "token_optimal_eta_read": tok_opt.get("eta_read", 0),
                "token_optimal_rate": tok_opt.get("effective_rate", 0),
                "time_optimal_model": time_opt.get("model", ""),
                "time_optimal_label": time_opt.get("label", ""),
                "engine_token_cost": ENGINE_PROFILES.get(phase["engine"], {}).get("token_cost", 0),
            })
    return results


# ---------------------------------------------------------------------------
# Evaluation 4: Paper cost model validation
# ---------------------------------------------------------------------------

def eval_cost_model_predictions() -> list[dict]:
    """Compare predicted costs against paper's reported values (Table 2)."""
    # Reference values from the efficiency paper (Section 7)
    paper_agents = [
        {"name": "A1 (o3+HFSS)",    "eta": 0.68, "V_over_H": 0.54, "predicted_M": 7.2,  "actual_M": 9.1,  "pass_rate": 0.92},
        {"name": "A2 (o3m+HFSS)",   "eta": 0.19, "V_over_H": 0.54, "predicted_M": 6.8,  "actual_M": 12.5, "pass_rate": 0.55},
        {"name": "A3 (Gemma3+MF)",  "eta": 0.36, "V_over_H": 0.47, "predicted_M": 2.1,  "actual_M": 3.8,  "pass_rate": 0.78},
        {"name": "A4 (MetaGen)",     "eta": None, "V_over_H": 0.95, "predicted_M": 0.5,  "actual_M": 0.5,  "pass_rate": 0.75},
        {"name": "A5 (gradient)",    "eta": 0.03, "V_over_H": 0.00, "predicted_M": 160,  "actual_M": 198,  "pass_rate": 0.71},
    ]

    results = []
    for agent in paper_agents:
        ratio = agent["actual_M"] / max(agent["predicted_M"], 0.001)
        results.append({
            **agent,
            "actual_over_predicted": round(ratio, 2),
            "within_2x": ratio <= 2.0,
        })
    return results


# ---------------------------------------------------------------------------
# Evaluation 5: Scaling analysis
# ---------------------------------------------------------------------------

def eval_scaling() -> list[dict]:
    """How does cost scale with task difficulty (H)?"""
    results = []
    # Vary frequency to get different H values
    for freq in [1, 2, 5, 10, 20, 40, 60, 80, 100, 150, 200, 300]:
        r_all = recommend("millimirror", {"frequency_ghz": freq}, ENGINE_CONFIGS["all"])
        r_hfss = recommend("millimirror", {"frequency_ghz": freq}, ENGINE_CONFIGS["hfss_only"])
        results.append({
            "freq_ghz": freq,
            "H": r_all["complexity"]["H"],
            "residual": r_all["residual_bits"],
            "tokens_mf": r_all["dual_analysis"]["total_tokens"],
            "tokens_hfss": r_hfss["dual_analysis"]["total_tokens"],
            "time_mf_s": r_all["dual_analysis"]["total_time_s"],
            "time_hfss_s": r_hfss["dual_analysis"]["total_time_s"],
            "speedup": round(r_hfss["dual_analysis"]["total_time_s"] / max(r_all["dual_analysis"]["total_time_s"], 0.01), 1),
        })
    return results


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------

def write_csv(data: list[dict], path: Path):
    if not data:
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=data[0].keys())
        w.writeheader()
        w.writerows(data)


def run_evaluation(quick: bool = False, *, output_dir: Path | None = None):
    output_dir = Path(output_dir) if output_dir is not None else OUTPUT_DIR / datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')
    output_dir.mkdir(parents=True, exist_ok=False)
    skills = get_all_skills()
    freqs = FREQ_BANDS if not quick else [5.5, 60, 160]

    t0 = time.time()
    report = {}

    print(f"Evaluating {len(skills)} skills x {len(freqs)} frequencies...")
    print(f"Engine configs: {list(ENGINE_CONFIGS.keys())}")
    print()

    # Eval 1: Skill x Freq sweep
    print("[1/5] Skill x Frequency sweep...")
    sweep = eval_skill_freq_sweep(skills, freqs)
    report["skill_freq_sweep"] = sweep
    write_csv(sweep, output_dir / "skill_freq_sweep.csv")
    avg_savings = sum(r["token_savings_pct"] for r in sweep) / len(sweep)
    print(f"  {len(sweep)} evaluations, avg token savings: {avg_savings:.1f}%")

    # Eval 2: Engine config comparison
    print("[2/5] Engine configuration comparison...")
    configs = eval_engine_configs(skills)
    report["engine_configs"] = configs
    write_csv(configs, output_dir / "engine_configs.csv")
    print(f"  {len(configs)} evaluations")

    # Eval 3: Reasoning budget
    print("[3/5] Reasoning budget analysis...")
    reasoning = eval_reasoning_budget(skills)
    report["reasoning_budget"] = reasoning
    write_csv(reasoning, output_dir / "reasoning_budget.csv")
    print(f"  {len(reasoning)} phase recommendations")

    # Eval 4: Paper validation
    print("[4/5] Cost model validation against paper...")
    paper = eval_cost_model_predictions()
    report["paper_validation"] = paper
    write_csv(paper, output_dir / "paper_validation.csv")
    all_within_2x = all(r["within_2x"] for r in paper)
    print(f"  All agents within 2x of prediction: {all_within_2x}")

    # Eval 5: Scaling analysis
    print("[5/5] Scaling analysis...")
    scaling = eval_scaling()
    report["scaling"] = scaling
    write_csv(scaling, output_dir / "scaling.csv")
    print(f"  {len(scaling)} frequency points")

    elapsed = time.time() - t0

    # Summary statistics
    summary = {
        "n_skills": len(skills),
        "n_frequencies": len(freqs),
        "n_engine_configs": len(ENGINE_CONFIGS),
        "total_evaluations": len(sweep) + len(configs) + len(reasoning) + len(paper) + len(scaling),
        "elapsed_s": round(elapsed, 2),
        "avg_token_savings_pct": round(avg_savings, 1),
        "avg_H_bits": round(sum(r["H"] for r in sweep) / len(sweep), 1),
        "avg_residual_bits": round(sum(r["residual"] for r in sweep) / len(sweep), 1),
        "paper_all_within_2x": all_within_2x,
    }
    report["summary"] = summary

    # Write full report
    report_path = output_dir / "efficiency_eval_report.yaml"
    yaml_io.write_yaml(report_path, {"schema":"metaclaw.efficiency-evaluation/2", **report})

    print(f"\n{'='*60}")
    print(f"Evaluation complete in {elapsed:.1f}s")
    print(f"Results written to: {output_dir}")
    print(f"  skill_freq_sweep.csv      ({len(sweep)} rows)")
    print(f"  engine_configs.csv         ({len(configs)} rows)")
    print(f"  reasoning_budget.csv       ({len(reasoning)} rows)")
    print(f"  paper_validation.csv       ({len(paper)} rows)")
    print(f"  scaling.csv                ({len(scaling)} rows)")
    print(f"  efficiency_eval_report.yaml (full report)")
    print(f"\nSummary:")
    for k, v in summary.items():
        print(f"  {k}: {v}")

    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Efficiency advisor evaluation")
    parser.add_argument("--quick", action="store_true", help="Quick smoke test (3 freqs)")
    parser.add_argument("--output", type=Path, help="New output directory; existing results are never overwritten")
    args = parser.parse_args()
    run_evaluation(quick=args.quick, output_dir=args.output)
