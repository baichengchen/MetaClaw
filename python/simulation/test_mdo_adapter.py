"""Tests for the MDO adapter module."""

import pytest

from mdo_adapter import (
    Constraint,
    DesignVariable,
    EvalResult,
    MDOProblem,
    Objective,
    rf_link_evaluator,
    scene_coverage_evaluator,
)


class TestDesignVariable:
    def test_grid_values(self):
        v = DesignVariable("x", 0, 10, step=2)
        grid = v.grid_values()
        assert grid == [0, 2, 4, 6, 8, 10]

    def test_grid_no_step(self):
        v = DesignVariable("x", 0, 10)
        grid = v.grid_values()
        assert len(grid) == 3
        assert grid[0] == 0
        assert grid[-1] == 10

    def test_random_value(self):
        import random
        v = DesignVariable("x", 0, 10, step=2)
        rng = random.Random(42)
        val = v.random_value(rng)
        assert val in v.grid_values()

    def test_random_continuous(self):
        import random
        v = DesignVariable("x", 0, 10)
        rng = random.Random(42)
        val = v.random_value(rng)
        assert 0 <= val <= 10


class TestConstraint:
    def test_upper(self):
        c = Constraint("cost", upper=50)
        assert c.satisfied(40) is True
        assert c.satisfied(50) is True
        assert c.satisfied(51) is False

    def test_lower(self):
        c = Constraint("gain", lower=10)
        assert c.satisfied(15) is True
        assert c.satisfied(5) is False

    def test_equal(self):
        c = Constraint("target", equal=42.0, tolerance=0.1)
        assert c.satisfied(42.05) is True
        assert c.satisfied(43.0) is False

    def test_range(self):
        c = Constraint("freq", lower=5.0, upper=28.0)
        assert c.satisfied(10) is True
        assert c.satisfied(3) is False
        assert c.satisfied(30) is False


class TestRFLinkEvaluator:
    def test_basic(self):
        result = rf_link_evaluator({
            "freq_ghz": 5.8,
            "distance_m": 100,
            "tx_power_dbm": 20,
            "gt_dbi": 6,
            "gr_dbi": 6,
            "ris_rows": 0,
            "ris_cols": 0,
        })
        assert "rx_power_dbm" in result
        assert "fspl_db" in result
        assert result["ris_gain_db"] == 0.0
        assert result["fab_cost_usd"] == 0.0

    def test_with_ris(self):
        result = rf_link_evaluator({
            "freq_ghz": 5.8,
            "distance_m": 100,
            "ris_rows": 16,
            "ris_cols": 16,
        })
        assert result["ris_gain_db"] > 40  # 16x16 = 256 elements -> ~47 dB
        assert result["fab_cost_usd"] > 0
        assert result["n_ris_elements"] == 256


class TestSceneCoverageEvaluator:
    def test_basic(self):
        result = scene_coverage_evaluator({
            "room_width_m": 10,
            "room_length_m": 8,
            "freq_ghz": 5.8,
            "ris_rows": 8,
            "ris_cols": 8,
        })
        assert "coverage_pct" in result
        assert "mean_power_dbm" in result
        assert result["n_ris_elements"] == 64


class TestMDOProblem:
    def _simple_problem(self):
        """Create a simple test problem."""
        return MDOProblem(
            variables=[
                DesignVariable("ris_rows", 4, 16, step=4),
                DesignVariable("ris_cols", 4, 16, step=4),
            ],
            objectives=[Objective("rx_power_dbm", maximize=True)],
            constraints=[Constraint("fab_cost_usd", upper=30.0)],
            evaluator=rf_link_evaluator,
            label="Test",
        )

    def test_sweep(self):
        problem = self._simple_problem()
        result = problem.sweep()
        assert result["n_evaluated"] > 0
        assert result["best"] is not None
        assert result["best"]["feasible"] is True

    def test_random_search(self):
        problem = self._simple_problem()
        result = problem.optimize_random(n_samples=50, seed=42)
        assert result["n_evaluated"] == 50
        assert result["best"] is not None
        assert len(result["top_5"]) <= 5

    def test_to_dict(self):
        problem = self._simple_problem()
        d = problem.to_dict()
        assert d["label"] == "Test"
        assert len(d["variables"]) == 2
        assert len(d["objectives"]) == 1
        assert len(d["constraints"]) == 1

    def test_all_infeasible(self):
        """Problem where all points are infeasible should still return best."""
        # Use ris_rows 8..16 so cost is always > $0.01
        problem = MDOProblem(
            variables=[
                DesignVariable("ris_rows", 8, 16, step=4),
                DesignVariable("ris_cols", 8, 16, step=4),
            ],
            objectives=[Objective("rx_power_dbm", maximize=True)],
            constraints=[Constraint("fab_cost_usd", upper=0.01)],  # Impossibly tight
            evaluator=rf_link_evaluator,
        )
        result = problem.sweep()
        assert result["n_feasible"] == 0
        assert result["best"] is not None  # Still returns best infeasible

    def test_objective_score_maximize(self):
        problem = self._simple_problem()
        # Higher value should get lower score (better) when maximizing
        score_high = problem._objective_score({"rx_power_dbm": 10})
        score_low = problem._objective_score({"rx_power_dbm": -20})
        assert score_high < score_low  # Lower score = better

    def test_objective_score_minimize(self):
        problem = MDOProblem(
            variables=[DesignVariable("x", 0, 10)],
            objectives=[Objective("cost", maximize=False)],
            evaluator=lambda v: {"cost": v.get("x", 0)},
        )
        score_high = problem._objective_score({"cost": 100})
        score_low = problem._objective_score({"cost": 10})
        assert score_low < score_high
