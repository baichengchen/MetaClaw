"""Planar admission, exact compilation and opt-in genuine native diagnostics.

Run this file as a script with --benchmark <new-run-directory> to retain a
lossless RO4350B-like through-line diagnostic and an independent scikit-rf
Hammerstad/Jensen + Kirschning/Jansen comparison. It is not physical loss or
calibrated microstrip evidence. All coordinates are SI; no external install.
"""
from copy import deepcopy
from dataclasses import replace
from importlib import import_module, util
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from simulation.filterlib.designer import harp_adapter as adapter
from simulation.filterlib.designer.contracts import Evaluation, FilterPhysicalDesign, Layer, Polygon, Port, pack_s_matrix, unpack_s_matrix


def _through_design(*, length_m: float = .003, board_width_m: float = .006,
                    width_m: float = .001668319188035641,
                    copper_thickness_m: float = 0.) -> FilterPhysicalDesign:
    """Zero-thickness PEC line; width gives 50 ohms in the quasi-static model.

    Width independently bracketed with installed scikit-rf 2.0.1 MLine,
    Hammerstad/Jensen (1980), h=.762 mm, eps_r=3.66, t=0, dispersion off.
    Finite 6 mm ground width differs from that infinite-ground circuit model.
    """
    w, h, length, board_width = width_m, .000762, length_m, board_width_m
    return FilterPhysicalDesign(
        topology="stepped_impedance_lowpass", parameters={"width_m": w, "length_m": length},
        parameter_bounds={}, board_outline=((0., -board_width / 2), (length, -board_width / 2),
                                           (length, board_width / 2), (0., board_width / 2)),
        stackup=(Layer("substrate", 0., h, 3.66, 0.),),
        conductors=(Polygon("through", "signal", ((0., -w / 2), (length, -w / 2),
                                                   (length, w / 2), (0., w / 2))),),
        ports=(Port("P1", 50., (0., 0.), (1., 0.), w),
               Port("P2", 50., (length, 0.), (-1., 0.), w)),
        copper_thickness_m=copper_thickness_m, conductivity_s_per_m=None,
        substrate_id="ro4350b-like-lossless",
        annotations=(f"Idealised PEC, t={copper_thickness_m:g} m, tan_delta=0; not a commercial RO4350B loss prediction",)).finalize()


def _settings(**changes):
    return {"frequencies_hz": [1e9, 2e9, 3e9, 4e9, 5e9, 6e9],
            "cell_size_m": [.0004, .0004, .000254], "padding_m": .0015,
            "pml_cells": 4, "time_window_s": 4e-9, "loaded_q": 0.,
            "center_frequency_hz": 3.5e9, "memory_limit_bytes": 1024**3,
            "max_wall_s": 600., "max_cell_updates": 4_000_000_000,
            "experimental_lumped_ports": True, **changes}


@pytest.fixture
def available(monkeypatch):
    monkeypatch.setattr(adapter, "capabilities", lambda: {"available": True, "native": {"reasons": []}})


def test_environment_root_contains_output_and_calibration_paths():
    """A fresh process reads the explicit experiment root before importing the adapter."""
    scratch = adapter.EXPERIMENT_ROOT / "l16"
    scratch.mkdir(parents=True, exist_ok=True)
    code = """
import json
from pathlib import Path
import sys
from simulation.filterlib.designer import harp_adapter

root = Path(sys.argv[1]).resolve()
settings = json.loads(sys.argv[2])
assert harp_adapter.EXPERIMENT_ROOT.resolve() == root
child = root / 'valid-child'
assert harp_adapter._settings(dict(settings, output_dir=str(child)))['output_dir'] == str(child)
for path in (root, root.parent / 'escape', root / '..' / 'escape', Path(str(root) + '-sibling')):
    try:
        harp_adapter._settings(dict(settings, output_dir=str(path)))
    except ValueError:
        pass
    else:
        raise AssertionError('Output path escaped experiment-root containment: ' + str(path))
inside = root / 'calibration.json'
assert harp_adapter._settings(dict(settings, calibration_path=str(inside)))['calibration_path'] == str(inside)
try:
    harp_adapter._settings(dict(settings, calibration_path=str(root / '..' / 'calibration.json')))
except ValueError:
    pass
else:
    raise AssertionError('Calibration path escaped experiment-root containment')
print('explicit experiment root and containment verified')
"""
    with TemporaryDirectory(prefix="t-root-", dir=scratch) as temp:
        root = Path(temp) / "root"
        root.mkdir()
        environment = dict(os.environ, METACLAW_FILTER_HARP_EXPERIMENT_ROOT=str(root),
                           PYTHONPATH=str(Path(__file__).resolve().parents[4]),
                           OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        child = subprocess.run([sys.executable, "-B", "-c", code, str(root), json.dumps(_settings())],
                               env=environment, capture_output=True, text=True, timeout=60)
        assert child.returncode == 0, child.stdout + child.stderr
        assert child.stdout.strip() == "explicit experiment root and containment verified"
    assert not Path(temp).exists()


def test_forged_physical_calibration_refused(available):
    adapter.EXPERIMENT_ROOT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="t-cal-refuse-", dir=adapter.EXPERIMENT_ROOT) as temp:
        path = Path(temp) / "calibration.json"
        path.write_text(json.dumps({"calibrated_microstrip_ports": True}), encoding="utf-8")
        result = adapter.preflight(_through_design(), _settings(experimental_lumped_ports=False,
                                                               calibration_path=str(path)))
    assert result["status"] == "UNSUPPORTED" and not result["admitted"]
    assert any("Physical port calibration rejected" in reason for reason in result["reasons"])


def test_calibration_path_outside_experiment_root_refused(available):
    result = adapter.preflight(_through_design(), _settings(calibration_path="D:/outside-calibration.json"))
    assert result["status"] == "UNSUPPORTED"
    assert any("calibration_path must remain" in reason for reason in result["reasons"])


def test_physical_calibration_cannot_move_declared_board_edge_planes(available, monkeypatch):
    from simulation.filterlib.designer import harp_calibration
    monkeypatch.setattr(harp_calibration, "_admit_physical_reference", lambda calibration: None)
    adapter.EXPERIMENT_ROOT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="t-cal-plane-", dir=adapter.EXPERIMENT_ROOT) as temp:
        path = Path(temp) / "calibration.json"
        path.write_text(json.dumps({"calibrated_microstrip_ports": True,
                                    "reference_plane_shift_m": .002}), encoding="utf-8")
        result = adapter.preflight(_through_design(), _settings(experimental_lumped_ports=False,
                                                               calibration_path=str(path)))
    assert result["status"] == "UNSUPPORTED"
    assert any("moves the declared board-edge reference planes" in reason for reason in result["reasons"])


def test_verified_calibration_admission_preserves_unqualified_mesh_status(available, monkeypatch):
    monkeypatch.setattr(adapter, "_calibration_admission", lambda *args: {"calibration_id": "verified-test-reference"})
    result = adapter.preflight(_through_design(), _settings(experimental_lumped_ports=False,
        calibration_path=str(adapter.EXPERIMENT_ROOT / "verified-test-reference.json")))
    assert result["admitted"] and result["calibrated_microstrip_ports"]
    assert result["calibration_id"] == "verified-test-reference"
    assert any("Mesh/window/padding accuracy is unqualified" in warning for warning in result["warnings"])


@pytest.mark.parametrize("count", [0, 1])
def test_missing_or_single_port_refused(available, count):
    design = _through_design()
    result = adapter.preflight(replace(design, ports=design.ports[:count]), _settings())
    assert not result["admitted"] and result["status"] == "UNSUPPORTED"
    assert any("Exactly two ports" in reason for reason in result["reasons"])


def test_default_microstrip_request_fails_with_precise_calibration_blocker(available):
    result = adapter.preflight(_through_design(), _settings(experimental_lumped_ports=False))
    assert result["status"] == "UNSUPPORTED" and adapter.PORT_BLOCKER in result["reasons"]


def test_pec_admitted_only_as_explicit_idealised_diagnostic(available):
    result = adapter.preflight(_through_design(), _settings())
    assert result["status"] == "ADMITTED" and result["admitted"]
    assert any("PEC is idealised" in warning for warning in result["warnings"])
    assert result["estimates"]["estimated_wall_s"] is None


def test_actual_gap_under_resolution_refused(available):
    design = _through_design()
    w = design.ports[0].trace_width_m
    gap = .00005
    stub = Polygon("isolated", "resonator", ((.001, w / 2 + gap), (.0025, w / 2 + gap),
                                            (.0025, .0025), (.001, .0025)))
    result = adapter.preflight(replace(design, conductors=design.conductors + (stub,)).finalize(), _settings())
    assert result["status"] == "UNQUALIFIED"
    assert any("Under-resolved gap" in reason for reason in result["reasons"])


def test_high_q_window_against_independent_envelope(available):
    frequency, q, db = 3.5e9, 100., 60.
    s = _settings(loaded_q=q, dynamic_range_db=db)
    result = adapter.preflight(_through_design(), s)
    tau = 2 * q / (2 * math.pi * frequency)
    expected_decay = -tau * math.log(10 ** (-db / 20))
    assert result["estimates"]["amplitude_decay_tau_s"] == pytest.approx(tau)
    assert result["estimates"]["required_window_s"] == pytest.approx(
        result["estimates"]["pulse_end_s"] + expected_decay)
    assert result["status"] == "UNQUALIFIED"
    assert any("Time window too short" in reason for reason in result["reasons"])


@pytest.mark.parametrize(("change", "message"), [
    ({"memory_limit_bytes": 1}, "host peak"),
    ({"max_cell_updates": 1}, "cell-update"),
    ({"measured_cell_updates_per_s": 1}, "time estimate"),
    ({"cell_size_m": .001}, "Under-resolved"),
])
def test_resource_and_mesh_refusals(available, change, message):
    result = adapter.preflight(_through_design(), _settings(**change))
    assert result["status"] == "UNQUALIFIED"
    assert any(message in reason for reason in result["reasons"])


@pytest.mark.parametrize(("change", "message"), [
    ({"device": "tpu"}, "CPU/CUDA Direct"), ({"mode": "adaptive"}, "CPU/CUDA Direct"),
    ({"frequencies_hz": [2e9, 1e9]}, "strictly increasing"),
    ({"cell_size_m": float("nan")}, "spacings"),
    ({"loaded_q": -1}, "loaded_q"), ({"pml_cells": 0}, "pml_cells"),
    ({"unknown_option": 1}, "Unknown HARP settings"),
    ({"output_dir": "D:/GitHub/MetaClaw/tmp/not-l3"}, "output_dir"),
    ({"cpu_threads": 57}, "cpu_threads"), ({"cpu_threads": True}, "cpu_threads"),
    ({"chunk_steps": 257}, "chunk_steps"), ({"execution": "unknown"}, "execution"),
    ({"device": "cuda", "execution": "scalar_reference"}, "CPU-only"),
    ({"gpu_busy_policy": "silent"}, "gpu_busy_policy"),
])
def test_unsupported_settings_never_fall_back(available, change, message):
    result = adapter.preflight(_through_design(), _settings(**change))
    assert result["status"] == "UNSUPPORTED"
    assert any(message in reason for reason in result["reasons"])


def test_native_unavailable_reason_is_exposed(monkeypatch):
    monkeypatch.setattr(adapter, "capabilities", lambda: {"available": False, "native": {"reasons": ["No native compiler"]}})
    result = adapter.preflight(_through_design(), _settings())
    assert not result["admitted"] and "No native compiler" in result["reasons"]


def test_broadband_loss_tangent_not_replaced_by_constant_conductivity(available):
    design = _through_design()
    design = replace(design, stackup=(replace(design.stackup[0], tan_delta=.0037),)).finalize()
    result = adapter.preflight(design, _settings())
    assert result["status"] == "UNSUPPORTED"
    assert any("separate per-frequency" in reason for reason in result["reasons"])
    compiled = adapter.compile_scene(design, _settings(frequencies_hz=[3.5e9]))
    assert compiled["admitted"]
    sigma = compiled["cases"][0]["scene"]["materials"][0]["loss"]["sigma_s_m"]
    assert sigma == pytest.approx(2 * math.pi * 3.5e9 * adapter.EPS0 * 3.66 * .0037)


def test_finite_copper_cannot_skip_skin_depth_resolution(available):
    design = replace(_through_design(), copper_thickness_m=35e-6, conductivity_s_per_m=5.8e7).finalize()
    result = adapter.preflight(design, _settings())
    assert result["status"] == "UNQUALIFIED"
    assert any("skin depth" in reason for reason in result["reasons"])
    assert result["estimates"]["skin_depth_m"] == pytest.approx(
        math.sqrt(2 / (2 * math.pi * 6e9 * adapter.MU0 * 5.8e7)))


def test_compile_deterministic_and_each_view_canonical(available):
    design, settings = _through_design(), _settings()
    before = deepcopy(design.to_dict()), deepcopy(settings)
    first, second = adapter.compile_scene(design, settings), adapter.compile_scene(design, settings)
    assert first == second and first["admitted"]
    assert first["design_revision"] == design.revision
    assert first["compiler_version"] == adapter.COMPILER_VERSION
    assert first["cases"][0]["scene"]["mesh"] == first["cases"][1]["scene"]["mesh"]
    validate = import_module("metaclaw_core.antenna_scene").validate_scene
    for index, case in enumerate(first["cases"]):
        validated = validate(case["scene"], enforce_worker_limits=False)
        assert validated["ports"][0]["id"] == f"P{index + 1}"
        assert case["scene"]["boundary"]["padding_m"] == settings["padding_m"]
    assert (design.to_dict(), settings) == before


@pytest.mark.parametrize("ports", [None, "P1", [], ["P2"], ["P1", "P1"],
                                    ["P2", "P1"], ["P1", "P2", "P3"], [1], [True]])
def test_invalid_excitation_selection_fails_closed(available, ports):
    result = adapter.preflight(_through_design(), _settings(excitation_ports=ports))
    assert not result["admitted"] and result["status"] == "UNSUPPORTED"
    assert any("excitation_ports" in reason for reason in result["reasons"])


def test_default_and_explicit_two_excitation_plans_match(available):
    default = adapter.compile_scene(_through_design(), _settings())
    explicit = adapter.compile_scene(_through_design(), _settings(excitation_ports=["P1", "P2"]))
    assert default == explicit and default["admitted"]
    assert default["settings"]["excitation_ports"] == ["P1", "P2"]
    assert default["estimates"]["excitation_count"] == 2


def test_single_column_resource_budget_counts_one_forward_but_preserves_both_views(available):
    design = _through_design()
    settings = _settings(measured_cell_updates_per_s=1e8, max_cell_updates=1e18, max_wall_s=1e9)
    full = adapter.preflight(design, settings)
    assert full["admitted"]
    budget = {**settings, "max_cell_updates": full["estimates"]["cell_updates"] * .75,
              "max_wall_s": full["estimates"]["estimated_wall_s"] * .75}
    refused = adapter.preflight(design, budget)
    assert not refused["admitted"]
    assert any("cell-update" in reason for reason in refused["reasons"])
    assert any("time estimate" in reason for reason in refused["reasons"])
    column_settings = {**budget, "excitation_ports": ["P1"]}
    before = deepcopy(column_settings)
    column = adapter.compile_scene(design, column_settings)
    assert column["admitted"], column.get("preflight")
    estimates = column["estimates"]
    assert estimates["excitation_count"] == 1
    assert estimates["cell_updates"] == full["estimates"]["cell_updates"] / 2
    assert estimates["estimated_wall_s"] == full["estimates"]["estimated_wall_s"] / 2
    for key in ("grid_shape", "grid_cells", "steps_per_excitation", "dt_s", "host_peak_bytes", "device_peak_bytes"):
        assert estimates[key] == full["estimates"][key]
    assert len(column["cases"]) == 2
    assert [case["scene"]["ports"][0]["id"] for case in column["cases"]] == ["P1", "P2"]
    assert column["cases"][0]["scene"]["mesh"] == column["cases"][1]["scene"]["mesh"]
    assert column_settings == before
    assert not column["preflight"]["complete_two_port"]


def test_public_evaluate_refuses_single_column_without_native_execution(available, monkeypatch):
    def forbidden_solver():
        raise AssertionError("P1-only Evaluation must reject before resolving a native execution route")
    monkeypatch.setattr(adapter, "_solver", forbidden_solver)
    result = adapter.evaluate(_through_design(), _settings(excitation_ports=["P1"]))
    assert result.status == "rejected" and result.badge == "unsupported"
    assert not result.s_matrix and not result.frequencies_hz and not result.artifacts
    assert result.reciprocity_observed is None and result.passivity_max_singular_value is None
    assert result.convergence["complete_two_port"] is False
    assert any("diagnostic S column" in error for error in result.errors)


def test_generated_square_hairpin_aperture_roundoff_and_mesh_are_admitted(available):
    from simulation.filterlib.designer.contracts import FilterRequirement, Substrate
    from simulation.filterlib.designer.layout import generate
    from simulation.filterlib.designer.synthesis import synthesize

    requirement = FilterRequirement("bandpass", 5.7e9, 5.9e9, ripple_db=.5,
                                    substrate=Substrate("ro4350b-lossless", 3.66, 0., .000762))
    seed = synthesize(requirement, "hairpin_bandpass", "chebyshev", 3)
    design = replace(generate(requirement, seed, corner_style="square"),
                     conductivity_s_per_m=None).finalize()
    settings = _settings(frequencies_hz=[5.4e9, 5.8e9, 6.2e9], center_frequency_hz=5.8e9,
                         cell_size_m=[.00005] * 3, loaded_q=150., time_window_s=100e-9,
                         memory_limit_bytes=1024**4, max_cell_updates=1e18)
    admission = adapter.preflight(design, settings)
    assert admission["admitted"], admission["reasons"]
    compiled = adapter.compile_scene(design, settings)
    assert compiled["admitted"], compiled.get("preflight")
    scene = compiled["cases"][0]["scene"]
    assert scene["provenance"]["coordinate_roundoff_tolerance_m"] == adapter.GEOMETRY_SNAP_M * 1e-6
    # The reproduced 1e-19 m aperture-edge roundoff must not become a CFL cell.
    assert min(min(np.diff(axis)) for axis in scene["mesh"]["axes_m"].values()) > 1e-6
    assert compiled["estimates"]["dt_s"] > 1e-14


def test_real_one_nm_aperture_mismatch_is_not_hidden_by_roundoff_tolerance(available):
    design = _through_design()
    port = replace(design.ports[0], trace_width_m=design.ports[0].trace_width_m + adapter.GEOMETRY_SNAP_M)
    design = replace(design, ports=(port, design.ports[1])).finalize()
    result = adapter.preflight(design, _settings())
    assert result["status"] == "UNSUPPORTED"
    assert any("P1 aperture" in reason for reason in result["reasons"])


def test_mesh_merges_arithmetic_coincidence_but_preserves_one_nm_features():
    axis = adapter._axis([0., .001, .001 + 1e-19, .001 + adapter.GEOMETRY_SNAP_M], .001, .001, 1)
    assert min(np.diff(axis)) == pytest.approx(adapter.GEOMETRY_SNAP_M, rel=1e-9, abs=1e-18)


def test_explicit_layout_air_layer_is_preserved_as_vacuum_domain(available):
    design = _through_design()
    top = design.stackup[0].z_top_m + .005
    air = Layer("air", design.stackup[0].z_top_m, top, kind="air")
    design = replace(design, stackup=design.stackup + (air,)).finalize()
    compiled = adapter.compile_scene(design, _settings())
    assert compiled["admitted"]
    scene = compiled["cases"][0]["scene"]
    import_module("metaclaw_core.antenna_scene").validate_scene(scene, enforce_worker_limits=False)
    assert top in scene["mesh"]["axes_m"]["z"]
    assert scene["mesh"]["axes_m"]["z"][-1] > top + _settings()["padding_m"]
    assert scene["provenance"]["declared_air_interfaces_m"] == [[air.z_bottom_m, air.z_top_m]]
    bad = replace(design, stackup=(design.stackup[0], replace(air, eps_r=1.1))).finalize()
    assert adapter.preflight(bad, _settings())["status"] == "UNSUPPORTED"


def test_cpu_thread_settings_and_device_memory_admission(available, monkeypatch):
    settings = _settings(cpu_threads=24, chunk_steps=128)
    compiled = adapter.compile_scene(_through_design(), settings)
    assert compiled["settings"]["cpu_threads"] == 24 and compiled["settings"]["chunk_steps"] == 128
    monkeypatch.setattr(adapter, "capabilities", lambda: {
        "available": True, "native": {"reasons": []}, "support": {"devices": ["cpu", "cuda"]}})
    result = adapter.preflight(_through_design(), _settings(device="cuda", device_memory_limit_bytes=1))
    assert result["status"] == "UNQUALIFIED"
    assert any("device allocation" in reason for reason in result["reasons"])


def test_orthogonal_polygon_partition_preserves_area():
    points = ((0., 0.), (4., 0.), (4., 1.), (2., 1.), (2., 3.), (0., 3.))
    rectangles = adapter._rectangles(adapter._polygon(points))
    assert sum((x1 - x0) * (y1 - y0) for x0, x1, y0, y1 in rectangles) == 8.
    assert rectangles == [[0., 2., 0., 3.], [2., 4., 0., 1.]]


@pytest.mark.parametrize("points", [((0., 0.), (1., 0.), (1., 1.), (.5, 2.)),
                                    ((0., 0.), (0., 1.), (1., 1.), (1., 0.))])
def test_diagonal_or_clockwise_copper_not_staircased(points):
    with pytest.raises(ValueError):
        adapter._polygon(points)


def test_unsupported_geometry_and_ports_are_rejected(available):
    design = _through_design()
    for changed in (replace(design, vias=({"id": "v0"},)),
                    replace(design, revision=""),
                    replace(design, ports=(replace(design.ports[0], normal=(-1., 0.)), design.ports[1])),
                    replace(design, stackup=(replace(design.stackup[0], z_bottom_m=-.001),))):
        assert adapter.preflight(changed, _settings())["status"] == "UNSUPPORTED"


def test_rejected_evaluation_has_no_synthetic_response(available):
    evaluation = adapter.evaluate(_through_design(), _settings(experimental_lumped_ports=False))
    assert evaluation.status == "rejected" and evaluation.badge == "unsupported"
    assert evaluation.fidelity == "full_wave_harp" and not evaluation.s_matrix
    assert not evaluation.qualifications


def test_cancel_before_admission_does_not_import_or_launch(monkeypatch):
    monkeypatch.setattr(adapter, "_solver", lambda: pytest.fail("Cancelled request imported a solver"))
    result = adapter.evaluate(_through_design(), _settings(), cancel=lambda: True)
    assert result.status == "cancelled" and not result.s_matrix


def test_compile_refusal_contains_no_partial_scene(available):
    result = adapter.compile_scene(_through_design(), _settings(time_window_s=1e-12))
    assert not result["admitted"] and "cases" not in result


def test_benchmark_never_overwrites_retained_run():
    root = adapter.EXPERIMENT_ROOT
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="t-retained-", dir=root) as temp:
        marker = Path(temp) / "evaluation.json"
        marker.write_text("retained evidence", encoding="utf-8")
        with pytest.raises(FileExistsError):
            _benchmark(temp)
        assert marker.read_text(encoding="utf-8") == "retained evidence"


def test_capability_query_reports_installed_source_separately_from_qualification():
    report = adapter.capabilities()
    assert report["backend_id"] == "harp_v1"
    assert report["calibrated_microstrip_ports"] is False
    assert report["qualification_available"] is False
    assert "cpu" in report["support"]["devices"]


def test_stale_design_revision_and_malformed_children_fail_closed(available):
    stale = replace(_through_design(), substrate_id="changed-stack")
    assert any("revision does not match" in reason for reason in adapter.preflight(stale, _settings())["reasons"])
    malformed = replace(_through_design(), stackup=(None,))
    assert adapter.preflight(malformed, _settings())["status"] == "UNSUPPORTED"
    assert adapter.evaluate(_through_design(), _settings(), cancel=True).status == "rejected"


@pytest.mark.parametrize("invalid", ["revision", "source_mask"])
def test_native_evidence_mismatch_cannot_become_an_em_result(available, monkeypatch, invalid):
    """Synthetic refusal inputs only; no synthetic response is returned."""
    design = _through_design()
    payload = {"design_revision": design.revision, "compiler_version": adapter.COMPILER_VERSION,
               "S": np.zeros((6, 2, 2), complex), "source_valid": np.ones((6, 2), bool)}
    payload["design_revision" if invalid == "revision" else "source_valid"] = (
        "different-design" if invalid == "revision" else np.ones((6, 1), bool))
    monkeypatch.setattr(adapter, "_solver", lambda: SimpleNamespace(run=lambda *args, **kwargs: payload))
    result = adapter.evaluate(design, _settings(output_dir=str(adapter.EXPERIMENT_ROOT / "synthetic-no-files")))
    assert result.status == "failed" and result.badge == "unsupported" and not result.s_matrix


@pytest.mark.parametrize("policy, expected_devices", [("reject", ["cuda"]), ("cpu", ["cuda", "cpu"])])
def test_gpu_busy_fallback_requires_explicit_policy(monkeypatch, policy, expected_devices):
    """Selection-only doubles; no fabricated RF response is returned."""
    class GpuBusyError(ValueError):
        pass
    seen = []
    def run(compiled, **kwargs):
        seen.append(compiled["settings"]["device"])
        if seen[-1] == "cuda":
            raise GpuBusyError("GPU allocation exceeds8GiB")
        assert compiled["device_admission"]["requested"] == "cuda"
        raise RuntimeError("CPU selected; stop before any synthetic RF response")
    monkeypatch.setattr(adapter, "capabilities", lambda: {
        "available": True, "native": {"reasons": []}, "support": {"devices": ["cpu", "cuda"]}})
    monkeypatch.setattr(adapter, "_solver", lambda: SimpleNamespace(run=run, GpuBusyError=GpuBusyError))
    result = adapter.evaluate(_through_design(), _settings(device="cuda", gpu_busy_policy=policy,
                              output_dir=str(adapter.EXPERIMENT_ROOT / "synthetic-no-files")))
    assert seen == expected_devices and result.status == "failed" and not result.s_matrix


def test_stable_sensitivity_cannot_grant_uncalibrated_port_qualification(available, monkeypatch):
    """Synthetic state-transition check only; no numbers are physical evidence."""
    design = _through_design()
    seen = []
    def synthetic(current, settings):
        seen.append((current.revision, deepcopy(settings)))
        return Evaluation(engine="unit-test", engine_version="synthetic", fidelity="full_wave_harp",
                          design_revision=current.revision, status="unqualified", badge="em_run",
                          runtime_s={"total": 0.}, memory_bytes={"host_peak": 0, "device_peak": 0},
                          s_matrix=pack_s_matrix(np.zeros((6, 2, 2), complex)),
                          frequencies_hz=tuple(_settings()["frequencies_hz"]),
                          reciprocity_observed=0., passivity_max_singular_value=0.)
    monkeypatch.setattr(adapter, "evaluate", synthetic)
    report = adapter.qualify(design, _settings(output_dir=str(adapter.EXPERIMENT_ROOT / "synthetic-no-files")))
    assert len(seen) == 4 and {revision for revision, _ in seen} == {design.revision}
    assert seen[1][1]["cell_size_m"] != seen[0][1]["cell_size_m"]
    assert seen[2][1]["padding_m"] > seen[0][1]["padding_m"]
    assert seen[3][1]["time_window_s"] > seen[0][1]["time_window_s"]
    assert report.convergence["refinement_passed"] is True
    assert report.status == "unqualified" and report.badge == "em_run"
    assert "HARP_QUALIFIED" not in report.qualifications


def _benchmark(output, changes=None, *, design=None) -> dict:
    """Run and retain an actual unqualified PEC through-line + circuit check."""
    directory = Path(output).resolve()
    if not directory.is_relative_to(adapter.EXPERIMENT_ROOT.resolve()):
        raise ValueError("Benchmark output must remain below the lane HARP experiment root")
    directory.mkdir(parents=True, exist_ok=False)
    design = _through_design() if design is None else design
    settings = _settings(output_dir=str(directory / "native-run"), **(changes or {}))
    evaluation = adapter.evaluate(design, settings)
    payload = evaluation.to_dict()
    (directory / "design.json").write_text(json.dumps(design.to_dict(), indent=2), encoding="utf-8")
    (directory / "evaluation.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    if evaluation.s_matrix:
        # Independent optional circuit reference; it never enters adapter.run.
        import numpy.typing  # scikit-rf 2.0.1 references this optional namespace
        import skrf
        from skrf.media import MLine
        f = skrf.Frequency.from_f(evaluation.frequencies_hz, unit="hz")
        line = MLine(frequency=f, z0_port=50., w=design.ports[0].trace_width_m, h=design.stackup[0].z_top_m,
                     t=design.copper_thickness_m, ep_r=3.66, rho=0., tand=0., rough=0., diel="frequencyinvariant")
        beta = line.beta
        length = design.parameters["length_m"]
        expected = line.line(length, unit="m").s
        observed = unpack_s_matrix(evaluation.s_matrix)
        comparison = {"reference": "scikit-rf MLine Hammerstad/Jensen + Kirschning/Jansen; infinite ground",
                      "skrf_version": skrf.__version__, "frequencies_hz": list(evaluation.frequencies_hz),
                      "z0_ohm": line.z0.real.tolist(), "beta_rad_per_m": beta.tolist(),
                      "phase_beta_length_rad": (-beta * length).tolist(),
                      "observed_s21_magnitude": abs(observed[:, 1, 0]).tolist(),
                      "observed_s11_magnitude": abs(observed[:, 0, 0]).tolist(),
                      "s21_phase_error_rad": np.angle(observed[:, 1, 0] * np.exp(1j * beta * length)).tolist(),
                      "max_complex_s_error": float(abs(observed - expected).max()),
                      "claim_limit": "Finite ground and uncalibrated lumped launch differ; no physical loss qualification"}
        (directory / "comparison.json").write_text(json.dumps(comparison, indent=2), encoding="utf-8")
        np.savez(directory / "reference.npz", frequencies_hz=evaluation.frequencies_hz, S=expected, beta=beta)
        payload["comparison"] = comparison
    return payload


@pytest.mark.skipif(os.environ.get("METACLAW_FILTER_HARP_NATIVE") != "1",
                    reason="Set METACLAW_FILTER_HARP_NATIVE=1 for the real CPU through-line diagnostic; no calibrated microstrip build is available")
def test_small_native_through_design():
    report = adapter.capabilities()
    if not report["available"]:
        pytest.skip("Native HARP unavailable: " + "; ".join(report["native"].get("reasons", [])))
    if util.find_spec("skrf") is None:
        pytest.skip("Independent scikit-rf MLine reference is not installed; no packages are installed by this test")
    root = adapter.EXPERIMENT_ROOT
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="t-physical-", dir=root) as temp:
        output = Path(temp) / "run"
        environment = dict(os.environ, PYTHONPATH=str(Path(__file__).resolve().parents[4]),
                           OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        child = subprocess.run([sys.executable, "-B", str(Path(__file__).resolve()),
                                "--benchmark", str(output), "--single-frequency-hz", "3e9",
                                "--window-scale", "0.65"], env=environment,
                               capture_output=True, text=True, timeout=660)
        assert child.returncode == 0, child.stdout + child.stderr
        result = json.loads((output / "evaluation.json").read_text(encoding="utf-8"))
        assert result["status"] == "unqualified" and result["badge"] == "em_run"
        observed = unpack_s_matrix(result["s_matrix"])
        assert observed.shape == (1, 2, 2) and np.isfinite(observed).all()
        assert result["reciprocity_observed"] < .02
        assert result["passivity_max_singular_value"] < 1.02


def _small_settings(**changes):
    """Small lossless through-line settings for Rust worker tests."""
    return _settings(frequencies_hz=[6e9, 9e9, 12e9], center_frequency_hz=9e9,
                     time_window_s=.7e-9, **changes)


def _rust_worker_or_skip() -> Path:
    try:
        return adapter._worker_path()
    except FileNotFoundError as exc:
        pytest.skip(f"Build the worker first (cargo build -p metaclaw-harp --release "
                    f"--bin metaclaw-two-port-worker): {exc}")


def test_installed_suite_worker_lookup_and_explicit_override(monkeypatch, tmp_path):
    suite = tmp_path / "metaclaw-suite"
    module = suite / "designer/filter-python/filterlib/designer/harp_adapter.py"
    module.parent.mkdir(parents=True)
    module.touch()
    worker = suite / "bin" / adapter.WORKER_NAME
    worker.parent.mkdir()
    worker.touch()
    monkeypatch.setattr(adapter, "__file__", str(module))
    monkeypatch.delenv(adapter.WORKER_ENV, raising=False)
    assert adapter._worker_path() == worker
    # An explicit missing worker must reject even with an installed worker present.
    missing = tmp_path / "absent" / adapter.WORKER_NAME
    monkeypatch.setenv(adapter.WORKER_ENV, str(missing))
    with pytest.raises(FileNotFoundError, match="Rust two-port worker not found"):
        adapter._worker_path()


def test_source_worker_lookup_keeps_build_output_priority(monkeypatch, tmp_path):
    module = tmp_path / "python/simulation/filterlib/designer/harp_adapter.py"
    module.parent.mkdir(parents=True)
    module.touch()
    worker = tmp_path / "tmp/rust-target/release" / adapter.WORKER_NAME
    worker.parent.mkdir(parents=True)
    worker.touch()
    monkeypatch.setattr(adapter, "__file__", str(module))
    monkeypatch.delenv(adapter.WORKER_ENV, raising=False)
    assert adapter._worker_path() == worker


def test_missing_rust_worker_reports_unavailability_without_launch(monkeypatch):
    missing = adapter.EXPERIMENT_ROOT / "absent-two-port-worker" / adapter.WORKER_NAME
    monkeypatch.setenv(adapter.WORKER_ENV, str(missing))
    with pytest.raises(FileNotFoundError, match="Rust two-port worker not found"):
        adapter._worker_path()
    report = adapter.capabilities()
    assert report["available"] is False and report["experimental_lumped_available"] is False
    assert any("Rust two-port worker" in reason and str(missing) in reason
               for reason in report["native"]["reasons"])
    admission = adapter.preflight(_through_design(), _small_settings())
    assert admission["status"] == "UNSUPPORTED" and admission["native_available"] is False
    output = adapter.EXPERIMENT_ROOT / "synthetic-no-files"
    result = adapter.evaluate(_through_design(), _small_settings(output_dir=str(output)))
    assert result.status == "rejected" and result.badge == "unsupported" and not result.s_matrix
    assert any("Rust two-port worker" in error for error in result.errors)
    assert not output.exists() and not missing.parent.exists()


def test_rust_worker_capabilities_are_cpu_only():
    worker = _rust_worker_or_skip()
    report = adapter.capabilities()
    assert report["available"] is True
    assert report["support"]["devices"] == ["cpu"]
    assert report["native"]["executor"] == "metaclaw-harp-rust-two-terminal-direct/1"
    assert report["native"]["implementation_revision"] == "harp-planar-two-port-direct/4"
    assert report["native"]["worker"] == str(worker)
    cuda = adapter.preflight(_through_design(), _small_settings(device="cuda"))
    assert cuda["status"] == "UNSUPPORTED"
    assert any("Requested device cuda is unavailable" in reason for reason in cuda["reasons"])


@pytest.mark.parametrize("precision", ["float64", "float32"])
def test_rust_worker_evaluation_reports_complete_response(precision):
    # Numerical parity against the frozen Python fixtures is in the Rust
    # two_port_parity suite. This test covers the public adapter and artifacts.
    _rust_worker_or_skip()
    design = _through_design()
    adapter.EXPERIMENT_ROOT.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="t-rust-response-", dir=adapter.EXPERIMENT_ROOT) as temp:
        settings = _small_settings(precision=precision, output_dir=str(Path(temp) / "rust"))
        phases = []
        evaluation = adapter.evaluate(design, settings, progress=phases.append)
        assert evaluation.status == "unqualified" and evaluation.badge == "em_run", evaluation.errors
        assert evaluation.engine_version == ("harp-planar-two-port-direct/4; "
                                             "metaclaw-harp-rust-two-terminal-direct/1")
        assert Path(evaluation.artifacts["report"]).is_file()
        assert phases[0] == {"phase": "prepare", "progress": 0.}
        assert phases[-1] == {"phase": "completed", "progress": 1.}
        observed = unpack_s_matrix(evaluation.s_matrix)
        assert observed.shape == (3, 2, 2)
        assert np.isfinite(observed).all()
    assert not Path(temp).exists()


def test_rust_worker_cancellation_stops_between_chunks_and_keeps_failure_record():
    _rust_worker_or_skip()
    adapter.EXPERIMENT_ROOT.mkdir(parents=True, exist_ok=True)
    stop = threading.Event()

    def progress(event):
        if event["phase"] == "P1_solve" and event["progress"] > 0:
            stop.set()

    with TemporaryDirectory(prefix="t-rust-cancel-", dir=adapter.EXPERIMENT_ROOT) as temp:
        output = Path(temp) / "run"
        result = adapter.evaluate(_through_design(), _small_settings(output_dir=str(output), chunk_steps=1),
                                  progress=progress, cancel=stop)
        assert result.status == "cancelled" and result.badge == "unsupported" and not result.s_matrix
        assert result.errors[0].startswith("Cancelled: Cancelled between native time steps")
        assert json.loads((output / "failure.json").read_text(encoding="utf-8"))["status"] == "cancelled"
        assert result.artifacts["failure"] == str(output / "failure.json")
        assert not (output / "result.json").exists()
    assert not Path(temp).exists()


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", required=True)
    parser.add_argument("--spacing-scale", type=float, default=1.)
    parser.add_argument("--padding-scale", type=float, default=1.)
    parser.add_argument("--window-scale", type=float, default=1.)
    parser.add_argument("--max-wall-s", type=float, default=600.)
    parser.add_argument("--single-frequency-hz", type=float)
    parser.add_argument("--line-length-m", type=float, default=.003)
    parser.add_argument("--board-width-m", type=float, default=.006)
    parser.add_argument("--trace-width-m", type=float, default=.001668319188035641)
    parser.add_argument("--copper-thickness-m", type=float, default=0.)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--cpu-threads", type=int, default=1)
    args = parser.parse_args()
    changes = {"cell_size_m": [v * args.spacing_scale for v in _settings()["cell_size_m"]],
               "padding_m": _settings()["padding_m"] * args.padding_scale,
               "time_window_s": _settings()["time_window_s"] * args.window_scale,
               "max_wall_s": args.max_wall_s, "device": args.device, "cpu_threads": args.cpu_threads}
    if args.single_frequency_hz is not None:
        changes.update(frequencies_hz=[args.single_frequency_hz], center_frequency_hz=args.single_frequency_hz)
    design = _through_design(length_m=args.line_length_m, board_width_m=args.board_width_m,
                             width_m=args.trace_width_m, copper_thickness_m=args.copper_thickness_m)
    report = _benchmark(args.benchmark, changes, design=design)
    print(json.dumps({k: report[k] for k in ("status", "badge", "runtime_s", "memory_bytes", "errors")}))
    sys.exit(0 if report["status"] == "unqualified" else 1)
