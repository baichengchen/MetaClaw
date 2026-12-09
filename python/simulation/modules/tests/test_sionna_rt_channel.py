"""No-launch contract tests for the optional FlowForm Sionna RT adapter."""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import math
from pathlib import Path
import sys
import threading
import time
from types import ModuleType, SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np
import pytest

from modules.flowform import ChannelModel, Map3D
from modules import sionna_rt_channel as sut


class _Device:
    def __init__(self, *, kind: str, name: str, position):
        self.kind = kind
        self.name = name
        self.position = position


class _Scene:
    def __init__(self):
        self.transmitters = {}
        self.receivers = {}
        self.frequency = None
        self.tx_array = None
        self.rx_array = None

    def add(self, device):
        target = self.transmitters if device.kind == "tx" else self.receivers
        target[device.name] = device

    def remove(self, name):
        self.transmitters.pop(name, None)
        self.receivers.pop(name, None)


class _Paths:
    def __init__(self, coefficients):
        self.coefficients = np.asarray(coefficients)
        self.calls = []

    def cir(self, **kwargs):
        self.calls.append(dict(kwargs))
        delays = np.zeros(self.coefficients.shape[:-1], dtype=float)
        return self.coefficients, delays


class _Solver:
    def __init__(self, paths=None, *, failure: Exception | None = None):
        self.paths = paths
        self.failure = failure
        self.calls = 0
        self.call_kwargs = []

    def __call__(self, _scene, **kwargs):
        self.calls += 1
        self.call_kwargs.append(dict(kwargs))
        if self.failure is not None:
            raise self.failure
        return self.paths


def _fake_rt(*, scene=None, load_scene=None, solver_factory=None):
    scene = scene or _Scene()
    load_scene = load_scene or (lambda _path, **_kwargs: scene)
    solver_factory = solver_factory or (lambda: _Solver())
    return SimpleNamespace(
        load_scene=load_scene,
        PlanarArray=lambda **kwargs: dict(kwargs),
        PathSolver=solver_factory,
        Transmitter=lambda **kwargs: _Device(kind="tx", **kwargs),
        Receiver=lambda **kwargs: _Device(kind="rx", **kwargs),
    )


def _install_fake_sionna(monkeypatch, rt):
    package = ModuleType("sionna")
    package.rt = rt
    monkeypatch.setitem(sys.modules, "sionna", package)


def _bare_model(scene, solver, *, cache_limit=8):
    model = object.__new__(sut.RaytraceChannelModel)
    model.sionna_rt_version = sut.SUPPORTED_SIONNA_RT_VERSION
    model.variant = "llvm"
    model.max_depth = 2
    model.num_samples = 100
    model._cache_q = 0.01
    model._max_cache_entries = cache_limit
    model._gain_cache = OrderedDict()
    model._state_lock = threading.RLock()
    model._scene = scene
    model._solver = solver
    model._evidence = model._evidence_payload(
        evidence_label="sionna_rt_scene_loaded_no_result",
        solver_call_attempted=False,
        solver_execution_verified=False,
        result_semantics_verified=False,
        scientific_success=False,
        cache_hit=False,
    )
    return model


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        (None, "concrete"),
        (" ITU_GLASS ", "glass"),
        ("mat-itu-metal", "metal"),
        ("Dry Wall", "plasterboard"),
        ("gypsum-board", "plasterboard"),
        ("window", "glass"),
    ],
)
def test_material_normalization_is_canonical(source, expected):
    assert sut._normalise_material(source) == expected


@pytest.mark.parametrize("source", ["", "unknown", "concrete\"/><shape", 42])
def test_material_normalization_rejects_unknown_or_untrusted_values(source):
    with pytest.raises((TypeError, ValueError)):
        sut._normalise_material(source)


def test_scene_xml_is_parseable_explicit_and_material_aware():
    scene = Map3D(
        boxes=[
            {
                "min": np.asarray([0, 0, 0]),
                "max": np.asarray([2, 4, 0.2]),
                "material": "brick",
            },
            {"min": [-1, 2, 3], "max": [1, 4, 5]},
        ]
    )
    xml_text = sut._scene_xml_from_map3d(scene, default_material="glass")
    root = ET.fromstring(xml_text)

    materials = root.findall("bsdf")
    assert [node.attrib["type"] for node in materials] == [
        "itu-radio-material",
        "itu-radio-material",
    ]
    assert [node.find("string").attrib["value"] for node in materials] == [
        "brick",
        "glass",
    ]
    assert [float(node.find("float").attrib["value"]) for node in materials] == [
        pytest.approx(0.2),
        pytest.approx(2.0),
    ]
    assert [node.attrib["id"] for node in root.findall("shape")] == ["box-0", "box-1"]
    assert "diffuse" not in xml_text


@pytest.mark.parametrize(
    "box",
    [
        {"min": [0, 0, math.nan], "max": [1, 1, 1]},
        {"min": [0, 0, 0], "max": [1, math.inf, 1]},
        {"min": [0, 0, 0], "max": [0, 1, 1]},
        {"min": [1, 0, 0], "max": [0, 1, 1]},
        {"min": [0, 0], "max": [1, 1, 1]},
        {"min": [0, 0, 0]},
        "not-an-object",
    ],
)
def test_scene_xml_rejects_nonfinite_or_invalid_geometry(box):
    with pytest.raises((TypeError, ValueError)):
        sut._scene_xml_from_map3d(Map3D(boxes=[box]))


def test_scene_validation_happens_before_native_dependency_probe(monkeypatch):
    monkeypatch.setattr(
        sut,
        "_initialise_sionna_rt",
        lambda **_kwargs: pytest.fail("native dependency probe must stay lazy"),
    )
    with pytest.raises(ValueError, match="finite"):
        sut.RaytraceChannelModel(
            map3d=Map3D(boxes=[{"min": [0, 0, 0], "max": [1, 1, math.nan]}])
        )


def test_reviewed_runtime_mismatch_fails_before_import(monkeypatch):
    versions = {"sionna-rt": "1.0.2", "mitsuba": "3.6.2", "drjit": "1.0.3"}
    monkeypatch.setattr(sut, "_distribution_version", versions.get)
    monkeypatch.setattr(sut, "_INITIALISED_RUNTIME", None)

    with pytest.raises(sut.SionnaRTUnavailableError) as error:
        sut._initialise_sionna_rt()
    assert error.value.evidence_label == "sionna_rt_dependency_unavailable"
    assert "expected 2.0.1" in str(error.value)


def test_build_scene_removes_temporary_xml_after_success(monkeypatch):
    observed_path = None
    scene = _Scene()

    def load_scene(path, **kwargs):
        nonlocal observed_path
        observed_path = Path(path)
        assert observed_path.is_file()
        assert kwargs == {"merge_shapes": False}
        ET.parse(observed_path)
        return scene

    rt = _fake_rt(scene=scene, load_scene=load_scene)
    _install_fake_sionna(monkeypatch, rt)
    model = object.__new__(sut.RaytraceChannelModel)
    model._scene_xml = sut._scene_xml_from_map3d(Map3D(boxes=[]))
    model.f = 60e9

    model._build_scene()

    assert observed_path is not None
    assert not observed_path.exists()
    assert model._scene is scene
    assert scene.frequency == 60e9


def test_build_scene_removes_temporary_xml_after_failure(monkeypatch):
    observed_path = None

    def load_scene(path, **_kwargs):
        nonlocal observed_path
        observed_path = Path(path)
        assert observed_path.is_file()
        raise ValueError("invalid native scene")

    _install_fake_sionna(monkeypatch, _fake_rt(load_scene=load_scene))
    model = object.__new__(sut.RaytraceChannelModel)
    model._scene_xml = sut._scene_xml_from_map3d(Map3D(boxes=[]))
    model.f = 60e9

    with pytest.raises(sut.SionnaRTExecutionError, match="construct"):
        model._build_scene()
    assert observed_path is not None
    assert not observed_path.exists()


def test_segment_gain_uses_coherent_native_cir_and_labels_evidence(monkeypatch):
    # Equal opposite-phase paths cancel coherently. An incoherent sum would be 2.
    coefficients = np.asarray([1.0 + 0.0j, -1.0 + 0.0j]).reshape(1, 1, 1, 1, 2, 1)
    paths = _Paths(coefficients)
    solver = _Solver(paths)
    scene = _Scene()
    _install_fake_sionna(monkeypatch, _fake_rt(scene=scene))
    model = _bare_model(scene, solver)

    assert model._segment_gain((0, 0, 0), (1, 0, 0)) == pytest.approx(0.0)
    assert solver.calls == 1
    assert paths.calls == [
        {
            "normalize_delays": False,
            "num_time_steps": 1,
            "out_type": "numpy",
        }
    ]
    assert model.evidence == {
        "engine": "sionna-rt",
        "engine_version": "2.0.1",
        "backend": "llvm",
        "evidence_label": "sionna_rt_native_coherent_cir",
        "analytical_fallback_used": False,
        "research_estimate": True,
        "calibration_verified": False,
        "convergence_verified": False,
        "path_solver_seed": 42,
        "cache_resolution_m": 0.01,
        "solver_call_attempted": True,
        "solver_execution_verified": True,
        "result_semantics_verified": True,
        "scientific_success": False,
        "cache_hit": False,
        "gain_linear": 0.0,
    }
    assert solver.call_kwargs == [
        {
            "max_depth": 2,
            "samples_per_src": 100,
            "seed": 42,
            "los": True,
            "specular_reflection": True,
            "diffuse_reflection": False,
            "refraction": True,
            "diffraction": False,
        }
    ]

    assert model._segment_gain((0, 0, 0), (1, 0, 0)) == pytest.approx(0.0)
    assert solver.calls == 1
    assert model.evidence["evidence_label"] == "sionna_rt_native_coherent_cir_cache"
    assert model.evidence["cache_hit"] is True
    assert model.evidence["scientific_success"] is False


def test_solver_failure_never_calls_analytical_fallback(monkeypatch):
    solver = _Solver(failure=RuntimeError("native failure"))
    scene = _Scene()
    _install_fake_sionna(monkeypatch, _fake_rt(scene=scene))
    model = _bare_model(scene, solver)
    monkeypatch.setattr(
        ChannelModel,
        "_segment_gain",
        lambda *_args, **_kwargs: pytest.fail("analytical fallback must not run"),
    )

    with pytest.raises(sut.SionnaRTExecutionError, match="path solve"):
        model._segment_gain((0, 0, 0), (1, 0, 0))
    assert model.evidence["scientific_success"] is False
    assert model.evidence["analytical_fallback_used"] is False
    assert model.evidence["solver_execution_verified"] is False


@pytest.mark.parametrize(
    "coefficients",
    [
        np.ones((1, 1, 1, 1, 1, 1), dtype=float),
        np.asarray([complex(math.nan, 0)]).reshape(1, 1, 1, 1, 1, 1),
    ],
)
def test_unverifiable_result_semantics_fail_closed(monkeypatch, coefficients):
    scene = _Scene()
    solver = _Solver(_Paths(coefficients))
    _install_fake_sionna(monkeypatch, _fake_rt(scene=scene))
    model = _bare_model(scene, solver)

    with pytest.raises(sut.SionnaRTExecutionError):
        model._segment_gain((0, 0, 0), (1, 0, 0))
    assert model.evidence["solver_execution_verified"] is True
    assert model.evidence["result_semantics_verified"] is False
    assert model.evidence["scientific_success"] is False


def test_segment_solver_and_cache_are_thread_safe(monkeypatch):
    coefficients = np.asarray([0.5 + 0.25j]).reshape(1, 1, 1, 1, 1, 1)
    paths = _Paths(coefficients)

    class ContentionDetectingSolver(_Solver):
        def __init__(self):
            super().__init__(paths)
            self.active = 0
            self.guard = threading.Lock()

        def __call__(self, scene, **kwargs):
            with self.guard:
                self.active += 1
                assert self.active == 1
            try:
                time.sleep(0.01)
                return super().__call__(scene, **kwargs)
            finally:
                with self.guard:
                    self.active -= 1

    solver = ContentionDetectingSolver()
    scene = _Scene()
    _install_fake_sionna(monkeypatch, _fake_rt(scene=scene))
    model = _bare_model(scene, solver)

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(
            pool.map(lambda _index: model._segment_gain((0, 0, 0), (1, 0, 0)), range(16))
        )

    assert results == pytest.approx([0.3125] * 16)
    assert solver.calls == 1


def test_cache_has_a_hard_lru_bound(monkeypatch):
    coefficients = np.asarray([1.0 + 0.0j]).reshape(1, 1, 1, 1, 1, 1)
    scene = _Scene()
    solver = _Solver(_Paths(coefficients))
    _install_fake_sionna(monkeypatch, _fake_rt(scene=scene))
    model = _bare_model(scene, solver, cache_limit=2)

    for endpoint in ((1, 0, 0), (2, 0, 0), (3, 0, 0)):
        model._segment_gain((0, 0, 0), endpoint)

    assert len(model._gain_cache) == 2
    assert solver.calls == 3


@pytest.mark.parametrize("point", [(math.nan, 0, 0), (math.inf, 0, 0), (True, 0, 0)])
def test_segment_endpoints_must_be_finite_numeric_xyz(monkeypatch, point):
    scene = _Scene()
    _install_fake_sionna(monkeypatch, _fake_rt(scene=scene))
    model = _bare_model(scene, _Solver(_Paths(np.ones((1, 1, 1, 1, 1, 1), complex))))
    with pytest.raises((TypeError, ValueError)):
        model._segment_gain(point, (1, 0, 0))


def test_optional_profile_pins_only_reviewed_standalone_runtime():
    profile = Path(__file__).resolve().parents[2] / "requirements-flowform-sionna-rt.txt"
    requirements = [
        line.strip()
        for line in profile.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    assert requirements == ["sionna-rt==2.0.1"]
