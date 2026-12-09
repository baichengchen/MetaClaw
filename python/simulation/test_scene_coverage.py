"""Tests for scene coverage map computation."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from scene_ir import extract_scene_params, compute_coverage_map

OFFICE_OPS = [
    {"op": "room", "width_m": 10, "length_m": 8, "height_m": 3},
    {"op": "tx", "pos": [5, 4, 2.8], "power_dbm": 20},
    {"op": "rx", "pos": [8, 6, 1.0]},
    {"op": "frequency", "center_ghz": 60},
]


def test_coverage_map_shape():
    params = extract_scene_params(OFFICE_OPS)
    cmap = compute_coverage_map(params, grid_step_m=1.0)
    assert "power_los_dbm" in cmap
    assert "power_total_dbm" in cmap
    assert cmap["n_grid_x"] > 0 and cmap["n_grid_y"] > 0
    assert len(cmap["power_los_dbm"]) == cmap["n_grid_y"]
    assert len(cmap["power_los_dbm"][0]) == cmap["n_grid_x"]


def test_coverage_map_values():
    params = extract_scene_params(OFFICE_OPS)
    cmap = compute_coverage_map(params, grid_step_m=1.0)
    # TX is at center, should be strong signal nearby
    # All values should be finite (no NaN or inf)
    for row in cmap["power_los_dbm"]:
        for val in row:
            assert val == val  # not NaN
            assert val > -300  # not -inf


def test_coverage_map_units():
    params = extract_scene_params(OFFICE_OPS)
    cmap = compute_coverage_map(params, grid_step_m=0.5)
    assert cmap["grid_step_m"] == 0.5
    assert 0 < cmap["coverage_above_minus70_pct"] <= 100


def test_coverage_with_ris():
    ops_with_ris = OFFICE_OPS + [
        {"op": "ris", "pos": [5, 0.05, 2.0], "rows": 16, "cols": 16},
    ]
    params = extract_scene_params(ops_with_ris)
    cmap = compute_coverage_map(params, grid_step_m=1.0)
    assert "power_ris_dbm" in cmap
    # RIS-assisted total should be >= LOS alone for at least some cells
    has_ris_benefit = False
    for i, row in enumerate(cmap["power_total_dbm"]):
        for j, val in enumerate(row):
            if val > cmap["power_los_dbm"][i][j] + 0.1:
                has_ris_benefit = True
    assert has_ris_benefit


if __name__ == "__main__":
    fns = [v for k, v in list(globals().items()) if k.startswith("test_")]
    passed = failed = 0
    for fn in fns:
        try:
            fn()
            print(f"  PASS  {fn.__name__}")
            passed += 1
        except Exception as e:
            print(f"  FAIL  {fn.__name__}: {e}")
            failed += 1
    print(f"\n{passed} passed, {failed} failed")
