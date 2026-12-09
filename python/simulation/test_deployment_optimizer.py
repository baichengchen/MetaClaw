"""Tests for RIS deployment optimization."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from deployment_optimizer import optimize_ris_placement


OFFICE_OPS = [
    {"op": "room", "width_m": 10, "length_m": 8, "height_m": 3, "wall_material": "drywall"},
    {"op": "tx", "pos": [5, 4, 2.8], "power_dbm": 20, "antenna_type": "patch"},
    {"op": "rx", "pos": [8, 6, 1.0], "antenna_type": "omni"},
    {"op": "frequency", "center_ghz": 60},
]


class DeploymentOptimizerTests(unittest.TestCase):
    def test_optimizer_evaluates_candidates_and_returns_best(self) -> None:
        result = optimize_ris_placement(
            OFFICE_OPS,
            rows=16,
            cols=16,
            candidate_surfaces=["south", "north"],
            candidate_spacing_m=4.0,
            grid_step_m=1.0,
        )

        self.assertEqual(result["validation_errors"], [])
        self.assertGreater(result["evaluated_count"], 0)
        self.assertIsNotNone(result["best_candidate"])
        self.assertGreaterEqual(
            result["best_candidate"]["mean_pg_total_db"],
            result["baseline"]["mean_pg_total_db"],
        )
        self.assertGreaterEqual(
            result["candidates"][0]["score"],
            result["candidates"][-1]["score"],
        )


if __name__ == "__main__":
    unittest.main()
