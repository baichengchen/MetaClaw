"""Tests for the digital twin export module."""

from metaclaw_core.yaml_io import loads
import tempfile
from pathlib import Path

import pytest

from twin_export import (
    TWIN_SCHEMA_VERSION,
    build_twin_record,
    compare_twin_states,
    export_twin_yaml,
    export_twin_summary,
    merge_twin_snapshots,
    _build_surface_instance,
    _build_device,
    _build_environment,
    _infer_mounting_surface,
)


BASIC_OPS = [
    {"op": "room", "width_m": 10, "length_m": 8, "height_m": 3},
    {"op": "tx", "pos": [5, 4, 2.8], "power_dbm": 20},
    {"op": "ris", "pos": [5, 0.05, 2], "rows": 16, "cols": 16},
    {"op": "rx", "pos": [8, 6, 1]},
    {"op": "frequency", "center_ghz": 5.8},
]


class TestInferMountingSurface:
    def test_south_wall(self):
        assert _infer_mounting_surface([5, 0.05, 2], [0, 1, 0]) == "south"

    def test_north_wall(self):
        assert _infer_mounting_surface([5, 7.95, 2], [0, -1, 0]) == "north"

    def test_east_wall(self):
        assert _infer_mounting_surface([9.95, 4, 2], [-1, 0, 0]) == "east"

    def test_west_wall(self):
        assert _infer_mounting_surface([0.05, 4, 2], [1, 0, 0]) == "west"

    def test_ceiling(self):
        assert _infer_mounting_surface([5, 4, 2.95], [0, 0, -1]) == "ceiling"

    def test_floor(self):
        assert _infer_mounting_surface([5, 4, 0.05], [0, 0, 1]) == "floor"


class TestBuildSurfaceInstance:
    def test_basic_ris(self):
        ris_op = {"op": "ris", "pos": [5, 0.05, 2], "rows": 8, "cols": 8, "normal": [0, 1, 0]}
        si = _build_surface_instance(ris_op)
        assert si["type"] == "ris"
        assert si["n_elements"] == 64
        assert si["mounting_surface"] == "south"
        assert "instance_id" in si

    def test_with_skill(self):
        ris_op = {"op": "ris", "pos": [5, 0.05, 2], "rows": 16, "cols": 16, "normal": [0, 1, 0]}
        skill = {
            "key": "rflens_5ghz",
            "canonical": {
                "unit_cell": {"width_mm": 10, "height_mm": 10},
                "pattern": "patch",
                "frequency": {"center_ghz": 5.0},
            },
        }
        si = _build_surface_instance(ris_op, skill)
        assert si["skill_ref"] == "rflens_5ghz"
        assert si["unit_cell"]["width_mm"] == 10
        assert si["frequency"]["center_ghz"] == 5.0


class TestBuildDevice:
    def test_tx(self):
        dev = _build_device({"op": "tx", "pos": [5, 4, 2.8], "power_dbm": 20})
        assert dev["role"] == "tx"
        assert dev["power_dbm"] == 20
        assert dev["position_m"] == [5, 4, 2.8]

    def test_rx(self):
        dev = _build_device({"op": "rx", "pos": [8, 6, 1]})
        assert dev["role"] == "rx"
        assert dev["power_dbm"] is None


class TestBuildEnvironment:
    def test_basic(self):
        env = _build_environment(BASIC_OPS)
        assert env["type"] == "indoor"
        assert env["room"]["width_m"] == 10
        assert env["room"]["floor_area_m2"] == 80
        assert env["frequency"]["center_ghz"] == 5.8


class TestBuildTwinRecord:
    def test_valid_twin(self):
        twin = build_twin_record(BASIC_OPS, label="Test Office")
        assert twin["valid"] is True
        assert twin["schema_version"] == TWIN_SCHEMA_VERSION
        assert twin["label"] == "Test Office"
        assert len(twin["devices"]) == 2
        assert len(twin["surface_instances"]) == 1
        assert twin["deployment"]["total_ris_elements"] == 256
        assert "propagation_snapshot" in twin
        assert "provenance" in twin

    def test_invalid_scene(self):
        twin = build_twin_record([{"op": "unknown"}])
        assert twin["valid"] is False
        assert "errors" in twin

    def test_no_propagation(self):
        twin = build_twin_record(BASIC_OPS, include_propagation=False)
        assert twin["valid"] is True
        assert "propagation_snapshot" not in twin

    def test_with_skills(self):
        skill = {
            "key": "rflens_5ghz",
            "canonical": {
                "unit_cell": {"width_mm": 10, "height_mm": 10},
                "pattern": "patch",
                "layers": [{"role": "ground"}],
                "frequency": {"center_ghz": 5.0},
            },
        }
        twin = build_twin_record(BASIC_OPS, skill_records=[skill])
        si = twin["surface_instances"][0]
        assert si.get("skill_ref") == "rflens_5ghz"


class TestExportAndSummary:
    def test_export_yaml(self):
        twin = build_twin_record(BASIC_OPS, include_propagation=False)
        with tempfile.TemporaryDirectory() as tmpdir:
            out = export_twin_yaml(twin, Path(tmpdir) / "test_twin.yaml")
            assert out.exists()
            loaded = loads(out.read_text())
            assert loaded["twin_id"] == twin["twin_id"]

    def test_summary(self):
        twin = build_twin_record(BASIC_OPS)
        s = export_twin_summary(twin)
        assert s["n_devices"] == 2
        assert s["n_surfaces"] == 1
        assert s["total_ris_elements"] == 256
        assert s["room_area_m2"] == 80


class TestMergeSnapshots:
    def test_merge(self):
        twin = build_twin_record(BASIC_OPS)
        new_snap = {"timestamp": "2026-04-01T00:00:00Z", "coverage": {"coverage_above_minus70_pct": 95}}
        merged = merge_twin_snapshots(twin, new_snap, label="after_move")
        assert merged["propagation_snapshot"]["coverage"]["coverage_above_minus70_pct"] == 95
        assert "propagation_history" in merged
        assert len(merged["propagation_history"]) == 1


class TestCompareTwinStates:
    def test_compare(self):
        twin_a = build_twin_record(BASIC_OPS, include_propagation=False)
        ops_b = list(BASIC_OPS)
        ops_b[2] = {"op": "ris", "pos": [5, 0.05, 2], "rows": 32, "cols": 32}
        twin_b = build_twin_record(ops_b, include_propagation=False)
        diff = compare_twin_states(twin_a, twin_b)
        assert diff["surface_count"]["a"] == 1
        assert diff["surface_count"]["b"] == 1
        assert diff["deployment_delta"]["total_ris_elements"]["delta"] == 1024 - 256
