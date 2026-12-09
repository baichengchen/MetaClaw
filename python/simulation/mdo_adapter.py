"""Multidisciplinary Optimization (MDO) Adapter — INT-4 from the MetaClaw research plan.

Provides a parameter-sweep and objective-based optimization framework that
unifies RF, scene, and fabrication cost metrics in one task definition.

This is the repo-native scaffolding that can later connect to OpenMDAO or
other MDO frameworks.  For now it provides:

  - DesignVariable: named parameter with bounds
  - Objective: metric to minimize/maximize
  - Constraint: inequality/equality bounds on metrics
  - MDOProblem: ties variables, objectives, constraints to an evaluator function
  - sweep(): exhaustive grid sweep
  - optimize_random(): random-search optimizer for quick prototyping

Usage::

    from mdo_adapter import DesignVariable, Objective, Constraint, MDOProblem

    problem = MDOProblem(
        variables=[
            DesignVariable("ris_rows", 4, 32, step=4),
            DesignVariable("ris_cols", 4, 32, step=4),
            DesignVariable("freq_ghz", 5.0, 60.0, step=5.0),
        ],
        objectives=[
            Objective("coverage_pct", maximize=True),
        ],
        constraints=[
            Constraint("fab_cost_usd", upper=50.0),
        ],
        evaluator=my_evaluator_fn,
    )
    results = problem.sweep()
"""

from __future__ import annotations

import copy
import itertools
from metaclaw_core import yaml_io
import math
import random
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Core data structures
# ---------------------------------------------------------------------------

@dataclass
class DesignVariable:
    """A named design variable with bounds and optional discrete step."""
    name: str
    lower: float
    upper: float
    step: Optional[float] = None
    default: Optional[float] = None

    def grid_values(self) -> List[float]:
        """Generate discrete grid values within bounds."""
        if self.step is None or self.step <= 0:
            return [self.lower, (self.lower + self.upper) / 2, self.upper]
        vals = []
        v = self.lower
        while v <= self.upper + 1e-9:
            vals.append(round(v, 6))
            v += self.step
        return vals

    def random_value(self, rng: Optional[random.Random] = None) -> float:
        """Sample a random value within bounds (snapped to step if set)."""
        r = rng or random.Random()
        if self.step is not None and self.step > 0:
            vals = self.grid_values()
            return r.choice(vals)
        return r.uniform(self.lower, self.upper)


@dataclass
class Objective:
    """Metric to optimize."""
    metric: str
    maximize: bool = False
    weight: float = 1.0


@dataclass
class Constraint:
    """Inequality or equality constraint on a metric."""
    metric: str
    lower: Optional[float] = None
    upper: Optional[float] = None
    equal: Optional[float] = None
    tolerance: float = 1e-6

    def satisfied(self, value: float) -> bool:
        if self.equal is not None:
            return abs(value - self.equal) <= self.tolerance
        ok = True
        if self.lower is not None:
            ok = ok and (value >= self.lower - self.tolerance)
        if self.upper is not None:
            ok = ok and (value <= self.upper + self.tolerance)
        return ok


@dataclass
class EvalResult:
    """Result of evaluating one design point."""
    variables: Dict[str, float]
    metrics: Dict[str, float]
    feasible: bool = True
    meta: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Evaluator protocol
# ---------------------------------------------------------------------------
# An evaluator is a callable:
#   def evaluator(variables: Dict[str, float]) -> Dict[str, float]
# It receives variable name→value and returns metric name→value.

EvaluatorFn = Callable[[Dict[str, float]], Dict[str, float]]


# ---------------------------------------------------------------------------
# Built-in evaluators for MetaClaw domains
# ---------------------------------------------------------------------------

def rf_link_evaluator(variables: Dict[str, float]) -> Dict[str, float]:
    """Evaluate an RF link budget from design variables.

    Expected variables: freq_ghz, distance_m, tx_power_dbm, gt_dbi, gr_dbi,
                        ris_rows, ris_cols (optional)
    """
    from rf_calc import free_space_path_loss, friis_transmission, ris_element_gain

    freq = variables.get("freq_ghz", 5.8)
    dist = variables.get("distance_m", 100)
    tx_pwr = variables.get("tx_power_dbm", 20)
    gt = variables.get("gt_dbi", 6)
    gr = variables.get("gr_dbi", 6)

    # RIS gain if RIS present
    ris_rows = int(variables.get("ris_rows", 0))
    ris_cols = int(variables.get("ris_cols", 0))
    ris_gain = 0.0
    if ris_rows > 0 and ris_cols > 0:
        rg = ris_element_gain(ris_rows, ris_cols)
        ris_gain = rg["gain_db"]

    link = friis_transmission(tx_pwr, gt, gr, freq, dist, ris_gain)

    # Fabrication cost estimate (proportional to element count)
    n_elements = ris_rows * ris_cols if ris_rows > 0 else 0
    # Rough cost model: $0.10 per element + $5 base PCB cost
    fab_cost_usd = 5.0 + 0.10 * n_elements if n_elements > 0 else 0.0

    return {
        "rx_power_dbm": link["rx_power_dbm"],
        "fspl_db": link["fspl_db"],
        "ris_gain_db": ris_gain,
        "margin_wifi_db": link["margin_over_wifi_sensitivity_db"],
        "margin_cellular_db": link["margin_over_cellular_sensitivity_db"],
        "n_ris_elements": n_elements,
        "fab_cost_usd": round(fab_cost_usd, 2),
    }


def scene_coverage_evaluator(variables: Dict[str, float]) -> Dict[str, float]:
    """Evaluate scene coverage from design variables.

    Expected variables: room_width_m, room_length_m, ris_rows, ris_cols,
                        ris_x, ris_y, ris_z, freq_ghz, tx_x, tx_y, tx_z
    """
    from scene_ir import compute_coverage_map, extract_scene_params

    ops = [
        {
            "op": "room",
            "width_m": variables.get("room_width_m", 10),
            "length_m": variables.get("room_length_m", 8),
            "height_m": variables.get("room_height_m", 3),
        },
        {
            "op": "tx",
            "pos": [
                variables.get("tx_x", 5),
                variables.get("tx_y", 4),
                variables.get("tx_z", 2.8),
            ],
            "power_dbm": variables.get("tx_power_dbm", 20),
        },
        {
            "op": "rx",
            "pos": [
                variables.get("rx_x", 8),
                variables.get("rx_y", 6),
                variables.get("rx_z", 1),
            ],
        },
        {
            "op": "frequency",
            "center_ghz": variables.get("freq_ghz", 5.8),
        },
    ]

    # Add RIS if rows/cols > 0
    ris_rows = int(variables.get("ris_rows", 0))
    ris_cols = int(variables.get("ris_cols", 0))
    if ris_rows > 0 and ris_cols > 0:
        ops.append({
            "op": "ris",
            "pos": [
                variables.get("ris_x", 5),
                variables.get("ris_y", 0.05),
                variables.get("ris_z", 2),
            ],
            "rows": ris_rows,
            "cols": ris_cols,
        })

    params = extract_scene_params(ops)
    coverage = compute_coverage_map(params, grid_step_m=variables.get("grid_step_m", 0.5))

    n_elements = ris_rows * ris_cols if ris_rows > 0 else 0
    fab_cost_usd = 5.0 + 0.10 * n_elements if n_elements > 0 else 0.0

    return {
        "coverage_pct": coverage.get("coverage_above_minus70_pct", 0),
        "mean_power_dbm": coverage.get("mean_power_dbm", -100),
        "min_power_dbm": coverage.get("min_power_dbm", -100),
        "max_power_dbm": coverage.get("max_power_dbm", -100),
        "n_ris_elements": n_elements,
        "fab_cost_usd": round(fab_cost_usd, 2),
    }


# ---------------------------------------------------------------------------
# MDO Problem
# ---------------------------------------------------------------------------

class MDOProblem:
    """Multidisciplinary optimization problem definition."""

    def __init__(
        self,
        variables: List[DesignVariable],
        objectives: List[Objective],
        evaluator: EvaluatorFn,
        constraints: Optional[List[Constraint]] = None,
        label: str = "",
    ):
        self.variables = variables
        self.objectives = objectives
        self.constraints = constraints or []
        self.evaluator = evaluator
        self.label = label

    def _evaluate_point(self, var_values: Dict[str, float]) -> EvalResult:
        """Evaluate one design point."""
        metrics = self.evaluator(var_values)
        feasible = all(
            c.satisfied(metrics.get(c.metric, float("nan")))
            for c in self.constraints
        )
        return EvalResult(
            variables=dict(var_values),
            metrics=metrics,
            feasible=feasible,
        )

    def _objective_score(self, metrics: Dict[str, float]) -> float:
        """Compute weighted objective score (lower is better)."""
        score = 0.0
        for obj in self.objectives:
            val = metrics.get(obj.metric, 0.0)
            # Negate if maximizing (so lower score = better)
            sign = -1.0 if obj.maximize else 1.0
            score += sign * val * obj.weight
        return score

    def sweep(self, *, max_evals: int = 10000) -> Dict[str, Any]:
        """Exhaustive grid sweep over all variable combinations.

        Returns:
            Dict with best result, all results, and Pareto front.
        """
        grids = [v.grid_values() for v in self.variables]
        names = [v.name for v in self.variables]

        # Limit total evals
        total = 1
        for g in grids:
            total *= len(g)
        if total > max_evals:
            # Subsample: reduce each grid proportionally
            factor = (max_evals / total) ** (1.0 / len(grids))
            grids = [g[::max(1, int(1/factor))] for g in grids]

        results: List[EvalResult] = []
        for combo in itertools.product(*grids):
            var_dict = dict(zip(names, combo))
            result = self._evaluate_point(var_dict)
            results.append(result)

        # Find best feasible
        feasible = [r for r in results if r.feasible]
        if feasible:
            best = min(feasible, key=lambda r: self._objective_score(r.metrics))
        elif results:
            best = min(results, key=lambda r: self._objective_score(r.metrics))
        else:
            best = None

        return {
            "method": "grid_sweep",
            "n_evaluated": len(results),
            "n_feasible": len(feasible),
            "best": _result_to_dict(best) if best else None,
            "all_results": [_result_to_dict(r) for r in results],
        }

    def optimize_random(
        self,
        n_samples: int = 500,
        seed: int = 42,
    ) -> Dict[str, Any]:
        """Random search optimization.

        Args:
            n_samples: Number of random samples
            seed: Random seed for reproducibility

        Returns:
            Dict with best result and sample history.
        """
        rng = random.Random(seed)
        results: List[EvalResult] = []

        for _ in range(n_samples):
            var_dict = {v.name: v.random_value(rng) for v in self.variables}
            result = self._evaluate_point(var_dict)
            results.append(result)

        feasible = [r for r in results if r.feasible]
        if feasible:
            best = min(feasible, key=lambda r: self._objective_score(r.metrics))
        elif results:
            best = min(results, key=lambda r: self._objective_score(r.metrics))
        else:
            best = None

        return {
            "method": "random_search",
            "n_evaluated": len(results),
            "n_feasible": len(feasible),
            "seed": seed,
            "best": _result_to_dict(best) if best else None,
            "top_5": [
                _result_to_dict(r)
                for r in sorted(
                    feasible or results,
                    key=lambda r: self._objective_score(r.metrics),
                )[:5]
            ],
        }

    def to_dict(self) -> Dict[str, Any]:
        """Serialize problem definition."""
        return {
            "label": self.label,
            "variables": [
                {
                    "name": v.name,
                    "lower": v.lower,
                    "upper": v.upper,
                    "step": v.step,
                }
                for v in self.variables
            ],
            "objectives": [
                {"metric": o.metric, "maximize": o.maximize, "weight": o.weight}
                for o in self.objectives
            ],
            "constraints": [
                {
                    "metric": c.metric,
                    "lower": c.lower,
                    "upper": c.upper,
                    "equal": c.equal,
                }
                for c in self.constraints
            ],
        }


def _result_to_dict(r: EvalResult) -> Dict[str, Any]:
    """Convert EvalResult to serializable dict."""
    return {
        "variables": r.variables,
        "metrics": r.metrics,
        "feasible": r.feasible,
    }


# ---------------------------------------------------------------------------
# CLI demo
# ---------------------------------------------------------------------------

def main():
    """Demo: optimize RIS size for coverage under cost constraint."""
    problem = MDOProblem(
        label="RIS Size vs Coverage vs Cost",
        variables=[
            DesignVariable("ris_rows", 4, 32, step=4),
            DesignVariable("ris_cols", 4, 32, step=4),
            DesignVariable("freq_ghz", 5.0, 28.0, step=1.0),
        ],
        objectives=[
            Objective("coverage_pct", maximize=True, weight=1.0),
        ],
        constraints=[
            Constraint("fab_cost_usd", upper=50.0),
        ],
        evaluator=scene_coverage_evaluator,
    )

    print("Problem definition:")
    print(yaml_io.dumps(problem.to_dict()))
    print()

    print("Running random search (200 samples)...")
    result = problem.optimize_random(n_samples=200, seed=42)
    print(f"Evaluated: {result['n_evaluated']}, Feasible: {result['n_feasible']}")
    if result["best"]:
        print(f"Best: {yaml_io.dumps(result['best'])}")
    print()

    print("Running grid sweep...")
    sweep = problem.sweep(max_evals=500)
    print(f"Evaluated: {sweep['n_evaluated']}, Feasible: {sweep['n_feasible']}")
    if sweep["best"]:
        print(f"Best: {yaml_io.dumps(sweep['best'])}")


if __name__ == "__main__":
    main()
