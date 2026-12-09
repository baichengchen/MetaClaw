"""FIL-027: the openEMS worker's per-excitation timeout is a validated setting.

No openEMS executable or native binding is loaded; the native launch is
intercepted with fakes and every temporary tree is removed by its fixture.
"""
from __future__ import annotations

import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import pytest

from simulation.filterlib.designer import openems_adapter, openems_worker
from simulation.filterlib.designer.contracts import (
    ContractError,
    FilterPhysicalDesign,
    Layer,
    Polygon,
    Port,
)

INVALID = [0, 0.0, -1, -1200.0, float("nan"), float("inf"), float("-inf"),
           28800.5, 1e9, 0.5, True, False, "1200", b"1200", [1200], object()]


@pytest.fixture
def tmp_path(tmp_path_factory):
    with tempfile.TemporaryDirectory(dir=tmp_path_factory.getbasetemp()) as directory:
        yield Path(directory)


def _design() -> FilterPhysicalDesign:
    length, width, h = .02, 1.6257e-3, .762e-3
    return FilterPhysicalDesign(
        topology="uniform_line",
        parameters={"length_m": length, "width_m": width, "z0_ohm": 50.0},
        parameter_bounds={"length_m": (0.01, 0.05), "width_m": (0.5e-3, 5e-3)},
        board_outline=((0., -.008), (length, -.008), (length, .008), (0., .008)),
        stackup=(
            Layer(id="substrate", z_bottom_m=0., z_top_m=h, eps_r=3.66, tan_delta=.0037, kind="dielectric"),
            Layer(id="air", z_bottom_m=h, z_top_m=h+.008, eps_r=1., tan_delta=0., kind="air"),
        ),
        conductors=(Polygon(id="trace", net="signal", role="feed", points=(
            (0., -width/2), (length, -width/2), (length, width/2), (0., width/2))),),
        ports=(
            Port(id="P1", z0_ohm=50., reference_plane_xy_m=(0., 0.), normal=(1., 0.), trace_width_m=width),
            Port(id="P2", z0_ohm=50., reference_plane_xy_m=(length, 0.), normal=(-1., 0.), trace_width_m=width),
        ),
        copper_thickness_m=35e-6,
        conductivity_s_per_m=5.8e7,
        substrate_id="ro4350b_0762",
    ).finalize()


# -- shared validator -------------------------------------------------------

def test_default_is_1200_seconds():
    assert openems_worker.DEFAULT_EXCITATION_TIMEOUT_S == 1200.0
    assert openems_worker.validate_excitation_timeout() == 1200.0
    assert openems_worker.validate_excitation_timeout(None) == 1200.0


@pytest.mark.parametrize("value", [3600, 3600.0, np.float64(3600.0), 1, 28800])
def test_custom_timeout_within_bounds_is_admitted(value):
    seconds = openems_worker.validate_excitation_timeout(value)
    assert isinstance(seconds, float) and seconds == float(value)


@pytest.mark.parametrize("value", INVALID, ids=repr)
def test_invalid_timeout_is_refused(value):
    with pytest.raises(ValueError, match="excitation_timeout_s"):
        openems_worker.validate_excitation_timeout(value)


def test_bounds_are_explicit_and_finite():
    lo, hi = openems_worker.MIN_EXCITATION_TIMEOUT_S, openems_worker.MAX_EXCITATION_TIMEOUT_S
    assert 0 < lo <= 1200. <= hi and math.isfinite(hi)


# -- adapter admission ------------------------------------------------------

def test_build_job_records_default_timeout(tmp_path):
    job = openems_adapter.build_job(_design(), {"frequencies_hz": [1e9, 5e9]}, tmp_path)
    assert job["settings"]["excitation_timeout_s"] == 1200.0


def test_build_job_records_custom_timeout(tmp_path):
    job = openems_adapter.build_job(
        _design(), {"frequencies_hz": [1e9, 5e9], "excitation_timeout_s": 3600}, tmp_path)
    assert job["settings"]["excitation_timeout_s"] == 3600.0


@pytest.mark.parametrize("value", INVALID, ids=repr)
def test_build_job_refuses_invalid_timeout(tmp_path, value):
    with pytest.raises(ContractError, match="excitation_timeout_s"):
        openems_adapter.build_job(
            _design(), {"frequencies_hz": [1e9], "excitation_timeout_s": value}, tmp_path)


# -- worker threading -------------------------------------------------------

def _install_fake_bindings(monkeypatch):
    class Mesh:
        def __init__(self): self.lines = {axis: [] for axis in "xyz"}
        def SetDeltaUnit(self, value): pass
        def AddLine(self, axis, value):
            values = np.atleast_1d(value).tolist()
            self.lines[axis].extend(values)
        def GetLines(self, axis, *args, **kwargs): return np.asarray(sorted(self.lines[axis]))
        def SetLines(self, axis, values): self.lines[axis] = list(np.atleast_1d(values))
        def SmoothMeshLines(self, *args, **kwargs): pass
    class Prop:
        def __getattr__(self, name): return lambda *a, **k: self
    class Structure:
        def __init__(self): self.mesh = Mesh()
        def GetGrid(self): return self.mesh
        def AddBox(self, *args, **kwargs): return self
        def AddPolygon(self, *args, **kwargs): return self
        def AddMaterial(self, *args, **kwargs): return Prop()
        def AddMetal(self, *args, **kwargs): return Prop()
        def AddConductingSheet(self, *args, **kwargs): return Prop()
        def __getattr__(self, name): return lambda *a, **k: Prop()
    class Solver:
        def __init__(self, **kwargs): pass
        def SetGaussExcite(self, *args): pass
        def SetBoundaryCond(self, *args): pass
        def SetCSX(self, csx): self.csx = csx
        def AddMSLPort(self, number, copper, start, stop, *args, **kwargs):
            return SimpleNamespace(start=np.asarray(start), stop=np.asarray(stop),
                                   measplane_shift=kwargs.get("MeasPlaneShift"),
                                   U_delta=np.asarray([1., 1.]), port_props=[],
                                   ReadUIData=lambda *a, **k: None)
        def Write2XML(self, path): pass
    monkeypatch.setitem(sys.modules, "CSXCAD", SimpleNamespace(ContinuousStructure=Structure))
    monkeypatch.setitem(sys.modules, "CSXCAD.SmoothMeshLines",
                        SimpleNamespace(SmoothRange=lambda start, stop, *a, **k: np.asarray([start, stop])))
    monkeypatch.setitem(sys.modules, "openEMS", SimpleNamespace(openEMS=Solver))
    monkeypatch.setattr(openems_worker, "_setup_runtime_env", lambda value: Path(value))


class _StopBeforeNative(Exception):
    pass


@pytest.mark.parametrize("requested, expected", [(None, 1200.0), (3600, 3600.0)])
def test_worker_threads_timeout_to_every_excitation(monkeypatch, tmp_path, requested, expected):
    _install_fake_bindings(monkeypatch)
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(kwargs["timeout"])
        raise _StopBeforeNative

    monkeypatch.setattr(openems_worker.subprocess, "run", fake_run)
    settings = {"frequencies_hz": [1e9, 5e9], "cell_size_m": .6e-3, "use_pec": True}
    if requested is not None:
        settings["excitation_timeout_s"] = requested
    job = openems_adapter.build_job(_design(), settings, tmp_path / "run")
    if requested is None:
        # A job written before FIL-027 carries no key; the worker defaults.
        del job["settings"]["excitation_timeout_s"]
    (tmp_path / "openEMS.exe").touch()
    job["runtime_path"] = str(tmp_path)
    with pytest.raises(_StopBeforeNative):
        openems_worker.run_solve(job)
    assert calls == [expected]

    # The second excitation uses the same admitted value.
    calls.clear()
    def second_only(cmd, **kwargs):
        calls.append(kwargs["timeout"])
        if len(calls) == 2:
            raise _StopBeforeNative
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(openems_worker.subprocess, "run", second_only)
    monkeypatch.setattr(openems_worker, "parse_openems_log", lambda text: {})
    with pytest.raises(_StopBeforeNative):
        openems_worker.run_solve(job)
    assert calls == [expected, expected]


@pytest.mark.parametrize("value", [0, -5, float("nan"), float("inf"), 1e9], ids=repr)
def test_worker_refuses_invalid_timeout_before_runtime(monkeypatch, value):
    def never(*args, **kwargs):
        raise AssertionError("runtime touched before timeout validation")
    monkeypatch.setattr(openems_worker, "_setup_runtime_env", never)
    monkeypatch.setattr(openems_worker.subprocess, "run", never)
    job = {"settings": {"frequencies_hz": [1e9], "excitation_timeout_s": value},
           "design": {}, "run_dir": "unused", "runtime_path": "unused"}
    with pytest.raises(ValueError, match="excitation_timeout_s"):
        openems_worker.run_solve(job)


def test_serial_mutex_wait_refuses_invalid_timeout():
    with pytest.raises(ValueError, match="excitation_timeout_s"):
        with openems_worker._serial_native_run(0):
            pass


def test_main_reports_invalid_timeout_without_native_run(monkeypatch, tmp_path):
    import json
    def never(*args, **kwargs):
        raise AssertionError("native run attempted")
    monkeypatch.setattr(openems_worker, "run_solve", never)
    job_path, out_path = tmp_path / "job.json", tmp_path / "out.json"
    job_path.write_text(json.dumps({"settings": {"excitation_timeout_s": -1}}), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["openems_worker.py", "--job", str(job_path), "--output", str(out_path)])
    assert openems_worker.main() == 1
    result = json.loads(out_path.read_text(encoding="utf-8"))
    assert result["status"] == "failed" and "excitation_timeout_s" in result["error"]
