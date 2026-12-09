"""Efficiency advisor for MetaClaw.

Implements the cost model from the efficiency paper:

    B* >= (H - V) / (eta * C)

Given a task (skill key + overrides), estimates design complexity H,
prior value V, and recommends an engine allocation strategy that
minimizes total token cost or wall-clock time.
"""

from __future__ import annotations

import json
from metaclaw_core import yaml_io
import logging
import math
from pathlib import Path
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Engine cost / fidelity table (from paper Section 3 + platform measurements)
# ---------------------------------------------------------------------------

ENGINE_PROFILES: Dict[str, Dict[str, float]] = {
    "tmm": {
        "token_cost": 10,        # tokens per query
        "info_bits": 4.5,        # bits per query (early exploration)
        "bias_db": 3.0,          # systematic error vs ground truth
        "wall_s": 0.1,           # wall-clock seconds per query
        "parallel": 100,         # parallel slots (CPU cores)
        "phase": "explore",      # default allocation phase
    },
    "witwin": {
        "token_cost": 200,
        "info_bits": 5.5,
        "bias_db": 2.0,
        "wall_s": 2.0,
        "parallel": 10,
        "phase": "explore",
    },
    "openems": {
        "token_cost": 50_000,
        "info_bits": 8.2,
        "bias_db": 0.5,
        "wall_s": 600,
        "parallel": 8,
        "phase": "refine",
    },
    "sionna": {
        "token_cost": 3_000,
        "info_bits": 3.0,
        "bias_db": 5.0,
        "wall_s": 30,
        "parallel": 4,
        "phase": "explore",
    },
    "hfss": {
        "token_cost": 500_000,
        "info_bits": 9.8,
        "bias_db": 0.1,
        "wall_s": 7_200,
        "parallel": 1,
        "phase": "verify",
    },
}

# Number of topology candidates in the MetaClaw skill library
TOTAL_TOPOLOGIES = 15

# ---------------------------------------------------------------------------
# Reasoning model profiles (from finetuning.tex + general LLM costs)
# ---------------------------------------------------------------------------
# Each profile: tokens per inference call, eta_read boost, training cost (tokens),
# accuracy on structured extraction, and recommended use case.

REASONING_PROFILES: Dict[str, Dict[str, Any]] = {
    # --- Fine-tuned local models (from finetuning.tex) ---
    "qwen2.5-0.5b-ft": {
        "tokens_per_call": 50,       # single forward pass, 954 MB model
        "eta_read": 0.999,           # 99.95% exact-match accuracy
        "eta_diag": 0.50,            # no physics reasoning — pattern matcher
        "training_tokens": 1.5e6,    # 149 min on RTX PRO 6000 ≈ 1.5M token-equiv
        "training_tasks_amortized": 10000,  # amortized over all future tasks
        "latency_s": 0.05,           # ~50ms local inference
        "label": "Qwen2.5-0.5B LoRA (494M)",
    },
    "qwen2.5-1.5b-ft": {
        "tokens_per_call": 100,
        "eta_read": 0.9999,          # 99.996% exact-match on 100K
        "eta_diag": 0.55,
        "training_tokens": 3.3e6,    # 326 min
        "training_tasks_amortized": 10000,
        "latency_s": 0.1,
        "label": "Qwen2.5-1.5B LoRA (1.5B)",
    },
    "llama3.2-3b-ft": {
        "tokens_per_call": 150,
        "eta_read": 1.0,             # 100% on 2K sample
        "eta_diag": 0.60,
        "training_tokens": 0.85e6,   # 85 min — most compute-efficient
        "training_tasks_amortized": 10000,
        "latency_s": 0.15,
        "label": "Llama-3.2-3B LoRA (3.2B)",
    },
    # --- Prompted cloud models ---
    "gemma3-1b-prompted": {
        "tokens_per_call": 1000,     # 16 separate LLM calls × ~60 tokens each
        "eta_read": 0.756,           # 75.6% from finetuning.tex baseline
        "eta_diag": 0.65,            # some physics reasoning via prompts
        "training_tokens": 0,
        "training_tasks_amortized": 1,
        "latency_s": 10.0,           # 16 sequential calls
        "label": "Gemma3-1B prompted (16-call pipeline)",
    },
    "gemma3-27b": {
        "tokens_per_call": 8000,
        "eta_read": 0.90,
        "eta_diag": 0.75,
        "training_tokens": 0,
        "training_tasks_amortized": 1,
        "latency_s": 5.0,
        "label": "Gemma3-27B (Ollama)",
    },
    "o3": {
        "tokens_per_call": 4_000_000,  # 4K tokens × 1000x cost multiplier
        "eta_read": 0.95,
        "eta_diag": 0.90,
        "training_tokens": 0,
        "training_tasks_amortized": 1,
        "latency_s": 60.0,
        "label": "OpenAI o3 (frontier reasoning)",
    },
    "o3-mini": {
        "tokens_per_call": 2000,
        "eta_read": 0.95,
        "eta_diag": 0.65,
        "training_tokens": 0,
        "training_tasks_amortized": 1,
        "latency_s": 5.0,
        "label": "OpenAI o3-mini",
    },
}

# ---------------------------------------------------------------------------
# Skill catalog loader (reuse from engine_registry)
# ---------------------------------------------------------------------------
SKILLS_DIR = Path(__file__).resolve().parent / "skills"


def _load_skill(skill_key: str) -> Dict[str, Any]:
    path = SKILLS_DIR / f"{skill_key}.yaml"
    if not path.is_file():
        return {}
    return yaml_io.read_yaml(path, max_bytes=1024 * 1024)


# ---------------------------------------------------------------------------
# H estimation: design complexity in bits
# ---------------------------------------------------------------------------

# Typical parameter ranges for sensitivity-weighted complexity
_PARAM_RANGE_BITS: Dict[str, float] = {
    "frequency_ghz": 3.0,       # frequency selection within band
    "cell_width": 2.5,          # unit cell dimension
    "cell_height": 2.5,         # unit cell dimension
    "substrate_er": 1.5,        # material selection
    "substrate_thickness": 2.0, # thickness tuning
    "metal_material": 0.5,      # discrete metal choice
    "substrate_material": 0.5,  # discrete substrate choice
}

# Higher frequency → tighter tolerances → more bits per parameter
_FREQ_SCALING_THRESHOLDS = [
    (100.0, 1.5),  # above 100 GHz: 1.5x complexity
    (30.0, 1.2),   # 30-100 GHz: 1.2x
    (10.0, 1.0),   # 10-30 GHz: baseline
    (0.0, 0.8),    # below 10 GHz: 0.8x
]


def _freq_scale(freq_ghz: float) -> float:
    for threshold, scale in _FREQ_SCALING_THRESHOLDS:
        if freq_ghz >= threshold:
            return scale
    return 0.8


def _estimate_H(skill: Dict[str, Any], overrides: Dict[str, Any]) -> Dict[str, float]:
    """Estimate design complexity H = H_top + H_param."""
    defaults = skill.get("defaults", {})
    canonical = skill.get("canonical", {})
    params = {**defaults, **overrides}

    # H_top: topology complexity
    # If the skill has a known pattern, fewer topologies are feasible
    pattern = canonical.get("pattern", "none")
    layers = canonical.get("layers", [])
    n_layers = max(len(layers), 1)

    # Heuristic: more specialized pattern → fewer feasible topologies
    if pattern == "none":
        feasible_topos = max(TOTAL_TOPOLOGIES // 3, 2)
    else:
        feasible_topos = max(TOTAL_TOPOLOGIES // 6, 1)

    h_top = math.log2(TOTAL_TOPOLOGIES / feasible_topos)

    # H_param: parameter complexity
    h_param = 0.0
    for pname, base_bits in _PARAM_RANGE_BITS.items():
        if pname in defaults or pname in overrides:
            h_param += base_bits

    # Scale by frequency
    freq = float(params.get("frequency_ghz", params.get("center_ghz", 10.0)))
    freq_scale = _freq_scale(freq)
    h_param *= freq_scale

    # Scale by layer count (more layers → more coupling → harder)
    h_param *= 1.0 + 0.15 * (n_layers - 1)

    h_total = h_top + h_param
    return {
        "H": round(h_total, 1),
        "H_top": round(h_top, 1),
        "H_param": round(h_param, 1),
        "freq_ghz": freq,
        "n_params": sum(1 for p in _PARAM_RANGE_BITS if p in defaults or p in overrides),
        "n_layers": n_layers,
    }


# ---------------------------------------------------------------------------
# V estimation: prior information value in bits
# ---------------------------------------------------------------------------

def _estimate_V(skill: Dict[str, Any], H: float) -> Dict[str, float]:
    """Estimate prior value V from available knowledge sources.

    Conservative: a template gives a starting point but NOT a solution.
    The prior reduces search volume but still leaves substantial residual
    for simulation to resolve (coupling effects, fabrication tolerances,
    frequency-dependent behavior not captured by simple scaling).
    """
    v_template = 0.0
    v_paper = 0.0
    v_llm = 2.0  # baseline: LLM knows frequency scaling, impedance matching

    canonical = skill.get("canonical", {})
    defaults = skill.get("defaults", {})

    # Template prior: skill has structured canonical block
    # Templates give topology + rough parameter starting point (~20% uncertainty)
    # Each known parameter saves log2(range / 0.2*range) ≈ 2.3 bits
    # But coupling effects, edge effects, tolerances still need simulation
    if canonical:
        layers = canonical.get("layers", [])
        # Topology knowledge: knowing the right layer stack
        v_template = min(1.5 * len(layers), 4.0)
        # Parametric ranges narrow the search somewhat
        for layer in layers:
            if isinstance(layer.get("parametric"), dict):
                v_template += 0.5
        v_template = min(v_template, 0.25 * H)

    # Paper extraction prior: additional context from published results
    if skill.get("paper_file"):
        v_paper = 1.5

    # Defaults prior: each known default parameter saves ~0.8 bits
    # (20% uncertainty → log2(1/0.2) ≈ 2.3, but defaults are approximate)
    n_defaults = len(defaults)
    v_defaults = min(n_defaults * 0.8, 0.2 * H)

    v_total = v_template + v_paper + v_llm + v_defaults

    # V cannot exceed 60% of H: you always need simulation to close the gap
    v_total = min(v_total, 0.60 * H)

    return {
        "V": round(v_total, 1),
        "V_template": round(v_template, 1),
        "V_paper": round(v_paper, 1),
        "V_llm": round(v_llm, 1),
        "V_defaults": round(v_defaults, 1),
    }


# ---------------------------------------------------------------------------
# Engine allocation: water-filling strategy
# ---------------------------------------------------------------------------

def _allocate_engines(
    residual_bits: float,
    h_top: float,
    available: List[str],
) -> List[Dict[str, Any]]:
    """Allocate engines using water-filling on information rate R_k = I_k / T_k."""
    if residual_bits <= 0:
        return []

    strategy: List[Dict[str, Any]] = []
    remaining = residual_bits

    # Sort available engines by information rate (bits per token), descending
    ranked = []
    for name in available:
        prof = ENGINE_PROFILES.get(name)
        if not prof:
            continue
        rate = prof["info_bits"] / prof["token_cost"]
        ranked.append((name, prof, rate))
    ranked.sort(key=lambda x: -x[2])

    # Phase 1: Topology screening with cheapest engine
    if h_top > 0.5 and remaining > 0:
        for name, prof, rate in ranked:
            if prof["token_cost"] <= 1000:  # cheap engine
                topo_queries = max(1, math.ceil(h_top / prof["info_bits"]))
                bits_resolved = min(topo_queries * prof["info_bits"], remaining)
                strategy.append({
                    "engine": name,
                    "phase": "explore",
                    "queries": topo_queries,
                    "bits_resolved": round(bits_resolved, 1),
                    "token_cost": topo_queries * int(prof["token_cost"]),
                    "time_s": round(
                        prof["wall_s"] * math.ceil(topo_queries / prof["parallel"]),
                        1,
                    ),
                    "info_rate_bits_per_Mtoken": round(rate * 1e6, 0),
                })
                remaining -= bits_resolved
                break

    # Phase 2: Parameter refinement with mid-fidelity engine
    if remaining > 1.5:
        for name, prof, rate in ranked:
            if 1000 < prof["token_cost"] < 200_000:
                # Allocate enough queries to leave only ~2 bits for verification
                target_bits = max(remaining - 2.0, remaining * 0.5)
                refine_queries = max(1, math.ceil(target_bits / prof["info_bits"]))
                bits_resolved = min(refine_queries * prof["info_bits"], remaining - 1.0)
                strategy.append({
                    "engine": name,
                    "phase": "refine",
                    "queries": refine_queries,
                    "bits_resolved": round(bits_resolved, 1),
                    "token_cost": refine_queries * int(prof["token_cost"]),
                    "time_s": round(
                        prof["wall_s"] * math.ceil(refine_queries / prof["parallel"]),
                        1,
                    ),
                    "info_rate_bits_per_Mtoken": round(rate * 1e6, 0),
                })
                remaining -= bits_resolved
                break

    # Phase 3: Final verification with highest-fidelity engine
    # Only escalate to expensive engine if remaining bits justify the cost.
    # Use the cheapest engine whose bias is low enough to resolve the residual.
    if remaining > 0:
        verifiers = [(n, p, r) for n, p, r in ranked if p["bias_db"] <= 1.0]
        verifiers.sort(key=lambda x: x[1]["bias_db"])  # lowest bias first

        # Pick the cheapest verifier that can resolve the remaining bits
        # Only use HFSS if remaining > 2 bits (fine-tuning regime)
        chosen = None
        for name, prof, rate in verifiers:
            if prof["token_cost"] >= 100_000 and remaining < 2.0:
                continue  # skip expensive engine for small residuals
            chosen = (name, prof, rate)
            break
        if chosen is None and verifiers:
            chosen = verifiers[0]  # fall back to best available

        if chosen:
            name, prof, rate = chosen
            verify_queries = max(1, math.ceil(remaining / prof["info_bits"]))
            bits_resolved = remaining
            strategy.append({
                "engine": name,
                "phase": "verify",
                "queries": verify_queries,
                "bits_resolved": round(bits_resolved, 1),
                "token_cost": verify_queries * int(prof["token_cost"]),
                "time_s": round(
                    prof["wall_s"] * math.ceil(verify_queries / prof["parallel"]),
                    1,
                ),
                "info_rate_bits_per_Mtoken": round(rate * 1e6, 0),
            })
            remaining = 0

    # Fallback: if nothing allocated, use best available engine
    if not strategy and ranked:
        name, prof, rate = ranked[0]
        queries = max(1, math.ceil(residual_bits / prof["info_bits"]))
        strategy.append({
            "engine": name,
            "phase": "solve",
            "queries": queries,
            "bits_resolved": round(residual_bits, 1),
            "token_cost": queries * int(prof["token_cost"]),
            "time_s": round(
                prof["wall_s"] * math.ceil(queries / prof["parallel"]),
                1,
            ),
            "info_rate_bits_per_Mtoken": round(rate * 1e6, 0),
        })

    return strategy


# ---------------------------------------------------------------------------
# Reasoning budget recommendation
# ---------------------------------------------------------------------------

def _recommend_reasoning(strategy: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Recommend reasoning model per phase using the cost model.

    From Corollary 1: L* = argmin_L (T_k + L) / eta(L).
    For each engine cost tier, we evaluate all reasoning profiles and
    pick the one that maximizes the effective rate eta * I_k / (T_k + L).

    Fine-tuned models (from finetuning.tex) dominate the parsing step
    (eta_read ≈ 1.0 at 50-150 tokens) but lack physics reasoning.
    Cloud models provide better diagnosis (eta_diag) at higher token cost.
    The optimal split: fine-tuned parser + physics-aware reasoner.
    """
    phases = []
    for step in strategy:
        eng = ENGINE_PROFILES.get(step["engine"], {})
        t_k = eng.get("token_cost", 10000)
        i_k = eng.get("info_bits", 5.0)

        # Evaluate each reasoning profile for this engine
        best_rate = 0.0
        best_profile = None
        profile_analysis = []

        for rname, rprof in REASONING_PROFILES.items():
            L = rprof["tokens_per_call"]
            # Composite eta from read + diag (other factors held constant)
            eta = rprof["eta_read"] * rprof["eta_diag"]
            # Amortized training cost per task
            train_per_task = rprof["training_tokens"] / rprof["training_tasks_amortized"]
            # Effective rate: eta * I_k / (T_k + L + train_amortized)
            effective_rate = eta * i_k / (t_k + L + train_per_task)
            # Time rate: eta * I_k / (s_k + latency)
            s_k = eng.get("wall_s", 100)
            time_rate = eta * i_k / (s_k + rprof["latency_s"])

            profile_analysis.append({
                "model": rname,
                "label": rprof["label"],
                "L_tokens": L,
                "eta_read": rprof["eta_read"],
                "eta_diag": rprof["eta_diag"],
                "eta_composite": round(eta, 4),
                "effective_rate": effective_rate,
                "time_rate": round(time_rate, 4),
                "train_amortized": round(train_per_task, 1),
            })

            if effective_rate > best_rate:
                best_rate = effective_rate
                best_profile = rname

        # Sort by effective rate for reporting
        profile_analysis.sort(key=lambda x: -x["effective_rate"])

        # Also find best time-optimal model
        best_time_profile = max(profile_analysis, key=lambda x: x["time_rate"])

        bp = REASONING_PROFILES[best_profile]
        phases.append({
            "phase": step["phase"],
            "engine": step["engine"],
            "token_optimal": {
                "model": best_profile,
                "label": bp["label"],
                "tokens_per_iter": bp["tokens_per_call"],
                "eta_read": bp["eta_read"],
                "eta_diag": bp["eta_diag"],
                "effective_rate": round(best_rate, 6),
            },
            "time_optimal": {
                "model": best_time_profile["model"],
                "label": best_time_profile["label"],
                "time_rate": best_time_profile["time_rate"],
            },
            "all_profiles": profile_analysis[:4],  # top 4 for brevity
            "rationale": (
                f"T_k={t_k:,} tok/query. "
                f"Token-optimal: {bp['label']} "
                f"(L={bp['tokens_per_call']}, η_read={bp['eta_read']:.3f}). "
                + (f"Time-optimal: {best_time_profile['label']}."
                   if best_time_profile["model"] != best_profile
                   else "Same model is time-optimal.")
            ),
        })
    return {"phases": phases}


# ---------------------------------------------------------------------------
# Time vs token comparison
# ---------------------------------------------------------------------------

def _dual_analysis(strategy: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compare token-optimal vs time-optimal perspectives."""
    total_tokens = sum(s["token_cost"] for s in strategy)
    total_time = sum(s["time_s"] for s in strategy)

    # Token rate: bits per million tokens
    total_bits = sum(s["bits_resolved"] for s in strategy)
    token_rate = (total_bits / total_tokens * 1e6) if total_tokens > 0 else 0

    # Time rate: bits per second (accounting for parallelism, already in strategy)
    time_rate = (total_bits / total_time) if total_time > 0 else 0

    return {
        "total_tokens": total_tokens,
        "total_time_s": round(total_time, 1),
        "total_time_human": _fmt_time(total_time),
        "bits_per_Mtoken": round(token_rate, 1),
        "bits_per_second": round(time_rate, 4),
        "bottleneck": (
            strategy[-1]["engine"] if strategy else "none"
        ),
    }


def _fmt_time(seconds: float) -> str:
    if seconds < 60:
        return f"{seconds:.1f}s"
    if seconds < 3600:
        return f"{seconds / 60:.1f}min"
    return f"{seconds / 3600:.1f}hr"


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------

def recommend(
    skill_key: str,
    overrides: Optional[Dict[str, Any]] = None,
    available_engines: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Recommend an efficiency-aware engine strategy for a task.

    Parameters
    ----------
    skill_key : str
        Skill identifier (e.g. "millimirror", "rflens").
    overrides : dict, optional
        Parameter overrides from user (e.g. {"frequency_ghz": 77}).
    available_engines : list[str], optional
        Engines currently registered. If None, uses all from ENGINE_PROFILES.

    Returns
    -------
    dict with keys: strategy, complexity, prior, reasoning, dual_analysis,
    summary (human-readable recommendation).
    """
    overrides = overrides or {}
    if available_engines is None:
        available_engines = list(ENGINE_PROFILES.keys())

    # Filter to engines we have profiles for
    available = [e for e in available_engines if e in ENGINE_PROFILES]
    if not available:
        available = ["hfss"]

    skill = _load_skill(skill_key)

    # 1. Estimate complexity
    complexity = _estimate_H(skill, overrides)
    H = complexity["H"]

    # 2. Estimate prior value
    prior = _estimate_V(skill, H)
    V = prior["V"]

    # 3. Residual information gap
    residual = max(H - V, 0.5)

    # 4. Allocate engines (water-filling)
    strategy = _allocate_engines(residual, complexity["H_top"], available)

    # 5. Reasoning budget per phase
    reasoning = _recommend_reasoning(strategy)

    # 6. Dual token/time analysis
    dual = _dual_analysis(strategy)

    # 7. Build human-readable summary
    lines = [
        f"Task: {skill_key} @ {complexity['freq_ghz']:.0f} GHz",
        f"Complexity: H = {H:.1f} bits "
        f"(topology {complexity['H_top']:.1f} + params {complexity['H_param']:.1f})",
        f"Prior value: V = {V:.1f} bits → residual = {residual:.1f} bits",
        f"Strategy: {' → '.join(s['engine'] + '(' + s['phase'] + ')' for s in strategy)}",
        f"Estimated cost: {dual['total_tokens']:,} tokens / {dual['total_time_human']}",
    ]

    return {
        "skill_key": skill_key,
        "complexity": complexity,
        "prior": prior,
        "residual_bits": round(residual, 1),
        "strategy": strategy,
        "reasoning": reasoning,
        "dual_analysis": dual,
        "summary": "\n".join(lines),
    }
