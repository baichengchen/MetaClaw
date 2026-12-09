"""STEP publication checks with a stand-in for the native converter."""

import sys
from types import SimpleNamespace

import pytest

from metaclaw_core.geometry import step


@pytest.fixture
def step_export(tmp_path, monkeypatch):
    brep = SimpleNamespace(copy=lambda: None)
    part = {"id": "pin", "role": "conductor", "material": "pec", "faces": 6, "volume_mm3": 2.0}
    summary = {"valid": True, "faces": 6, "solids": 1, "volume_mm3": 2.0}
    output = tmp_path / "pin.step"

    monkeypatch.setitem(sys.modules, "usd_brep", SimpleNamespace(usd=SimpleNamespace(
        export_brep=lambda _brep, _path: None,
    )))
    monkeypatch.setattr(step, "_run_tool", lambda *_: None)
    monkeypatch.setattr(step, "_read_brep", lambda _path: None)
    monkeypatch.setattr(step, "_write_step", lambda _, path: path.write_bytes(b"new STEP"))
    monkeypatch.setattr(step, "read_step_shape", lambda path: path.read_bytes())
    monkeypatch.setattr(step, "_occ_summary", lambda _shape: summary)

    def export(tolerance=step.DEFAULT_VOLUME_TOLERANCE):
        return step.export_part_step(brep, part, tmp_path, tmp_path, tolerance)

    return export, part, summary, output


@pytest.mark.parametrize("volume", [float("nan"), float("inf"), 0.0, -1.0])
def test_refuses_invalid_readback_without_publishing(step_export, volume):
    export, _, summary, output = step_export
    summary["volume_mm3"] = volume

    with pytest.raises(step.StepError, match="OpenCASCADE volume"):
        export()

    assert list(output.parent.iterdir()) == []


@pytest.mark.parametrize("volume", [float("nan"), float("inf"), 0.0, -1.0])
def test_refuses_invalid_kernel_volume_without_publishing(step_export, volume):
    export, part, _, output = step_export
    part["volume_mm3"] = volume

    with pytest.raises(step.StepError, match="kernel volume"):
        export()

    assert list(output.parent.iterdir()) == []


@pytest.mark.parametrize("tolerance", [float("nan"), float("inf"), -1.0])
def test_refuses_invalid_tolerance_without_publishing(step_export, tolerance):
    export, _, _, output = step_export

    with pytest.raises(step.StepError, match="volume tolerance"):
        export(tolerance)

    assert list(output.parent.iterdir()) == []


def test_failed_readback_preserves_existing_step(step_export):
    export, _, summary, output = step_export
    output.write_bytes(b"existing STEP")
    summary["volume_mm3"] = 2.01

    with pytest.raises(step.StepError, match="volume deviates"):
        export()

    assert output.read_bytes() == b"existing STEP"
    assert list(output.parent.iterdir()) == [output]


def test_passing_readback_replaces_existing_step(step_export):
    export, _, _, output = step_export
    output.write_bytes(b"existing STEP")

    record = export(tolerance=0.0)

    assert record["step"] == output.name
    assert record["volume_relative_deviation"] == 0.0
    assert output.read_bytes() == b"new STEP"
    assert list(output.parent.iterdir()) == [output]
