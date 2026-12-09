"""Canonical design geometry and native evidence regressions; no solver launch."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import pytest
from flask import Flask
from metaclaw_core import yaml_io
from simulation.yaml_http import yamlify

from simir.design_builders import build_hollow_cube_unit_cell, digest
from filterlib.canonical_hfss import build_filter_simir, orthogonal_rectangles
from filterlib.spec import FilterSpec
from filterlib.synthesis import coupling_matrix
from filterlib.realization import design_open_loop_filter
from adapters.hfss_adapter import HfssPyaedtAdapter
from design_workflows import native_s11_evidence, register_design_workflow_routes
from functools import partial

build_hollow_cube_unit_cell = partial(build_hollow_cube_unit_cell, created_at="2026-09-08T00:00:00Z")
build_filter_simir = partial(build_filter_simir, created_at="2026-09-08T00:00:00Z")

UNIT = dict(frequency_ghz=77, edge_lambda=.5, void_lambda=.25, pitch_lambda=.6, material_name="PLA", eps_r=2.55, loss_tangent=.01)


def geometry(frequency=2.44e9, bandwidth=2e8, return_loss=20):
    spec = FilterSpec(frequency, bandwidth, 4, return_loss, [1.8, -1.8])
    return design_open_loop_filter(spec, coupling_matrix(spec)[1])


def test_lambda_half_cube_exact_partition_and_current_hfss_contract():
    item = build_hollow_cube_unit_cell(UNIT)
    d, doc = item["dimensions"], item["simir"]
    assert d["edge_mm"] == pytest.approx(299792458 / 77e9 * 1000 / 2, rel=1e-14)
    volume = sum(__import__("math").prod(n["geometry"]["parameters"]["size"]) for n in doc["nodes"] if n["id"].startswith("dielectric"))
    assert volume == pytest.approx(d["edge_mm"]**3 - d["void_mm"]**3)
    assessment = HfssPyaedtAdapter().assess(doc)
    assert assessment.compatible
    assert not [x for x in assessment.losses if x.severity.value in {"warning", "error"}]
    assert doc["boundaries"][0]["target"] == "ground"
    assert doc["boundaries"][0]["properties"] == {"assignment": "object"}
    assert "legacy_axis" not in json.dumps(doc)
    assert doc["studies"][0]["outputs"][1]["target"] == "S11"
    assert len(doc["materials"]) == 1
    assert item["solver_execution_verified"] is False
    assert item["request"]["sweep_points"] == 21
    assert doc["studies"][0]["sweeps"][0]["points"] == 21


@pytest.mark.parametrize("key,value", [("frequency_ghz", float('nan')), ("frequency_ghz", True), ("void_lambda", .5), ("pitch_lambda", .49), ("eps_r", None), ("material_name", "")])
def test_unit_cell_invalid_physics_rejected(key, value):
    with pytest.raises(ValueError):
        build_hollow_cube_unit_cell({**UNIT, key: value})


def test_unit_cell_requires_material_constants_not_just_label():
    cfg = dict(UNIT); del cfg["eps_r"]
    with pytest.raises(ValueError): build_hollow_cube_unit_cell(cfg)


def test_changed_filter_settings_change_physical_layout_and_simir():
    variants = [geometry(), geometry(frequency=3.5e9), geometry(bandwidth=3e8), geometry(return_loss=25)]
    assert len({digest(x["shapes"]) for x in variants}) == 4
    for value in variants:
        item = build_filter_simir(value, conductor_model="ideal_pec_sheet")
        assert item["partition"]["original_polygons"] == 6
        assert item["partition"]["rectangles"] >= 6
        result = HfssPyaedtAdapter().assess(item["simir"])
        assert result.compatible
        assert not [x for x in result.losses if x.severity.value in {"warning", "error"}]
        assert item["simir"]["excitations"][0]["waveform"]["impedance"]["value"] == 50


def test_port_must_span_actual_trace_and_remain_on_board_edge():
    value = geometry(); value["ports"][0]["width_mm"] *= 2
    with pytest.raises(ValueError, match="full-width"):
        build_filter_simir(value, conductor_model="ideal_pec_sheet")
    value = geometry(); value["ports"][0]["x_mm"] = .1
    with pytest.raises(ValueError, match="exact board edge"):
        build_filter_simir(value, conductor_model="ideal_pec_sheet")


def test_no_silent_metal_model_or_polygon_approximation():
    with pytest.raises(ValueError, match="conductor_model"):
        build_filter_simir(geometry(), conductor_model="copper")
    with pytest.raises(ValueError, match="orthogonal"):
        orthogonal_rectangles([[0,0], [1,0], [0,1]])
    assert orthogonal_rectangles([[0,0], [2,0], [2,1], [1,1], [1,2], [0,2]]) == [(0,0,1,2), (1,0,2,1)]


def test_routes_prepare_only_and_preserve_owned_job_denial():
    app = Flask(__name__)
    register_design_workflow_routes(app, read_owned_job=lambda _: (yamlify({"success": False, "error": "unknown"}), 404))
    client = app.test_client()
    response = client.post('/api/designs/unit-cell', data=yaml_io.dumps(UNIT), content_type='application/yaml')
    assert response.status_code == 200
    assert response.mimetype == 'application/yaml'
    payload = yaml_io.loads(response.get_data())
    assert payload['native_request']['engine'] == 'hfss_simir'
    assert payload['solver_execution_verified'] is False
    assert client.post('/api/designs/unit-cell', data=yaml_io.dumps({}), content_type='application/yaml').status_code == 422
    assert client.post('/api/designs/unit-cell', json=UNIT).status_code == 415
    assert client.get('/api/designs/native-s11/not-owned').status_code == 404


def retained_result(tmp_path, points=101):
    document = build_hollow_cube_unit_cell({**UNIT, "sweep_points": points})["simir"]
    raw = json.dumps(document).encode(); path = tmp_path/'simir.json'; path.write_bytes(raw)
    source = {"sha256": hashlib.sha256(raw).hexdigest(), "size_bytes": len(raw)}
    start, stop = 69.3, 84.7
    data = ('"Freq [GHz]","dB(S(1,1)) []"\n' + ''.join(f'{start+(stop-start)*i/(points-1):.12g},{-10-i/(points-1)}\n' for i in range(points))).encode()
    (tmp_path/'Design_S11.csv').write_bytes(data)
    return dict(engine='hfss_simir', artifact_integrity_observed=True, operational_completion_observed=True, run_dir=str(tmp_path),
        paths={'simir_input': str(path)}, hashes={'simir_input':source},
        artifact_evidence={'Design_S11.csv': {'sha256': hashlib.sha256(data).hexdigest(), 'size_bytes': len(data)}})


def test_native_csv_integrity_grid_and_convergence_are_separate(tmp_path):
    result = retained_result(tmp_path)
    evidence = native_s11_evidence(result)
    assert len(evidence['samples']) == 101
    assert evidence['nativeSweepObserved'] is True
    assert evidence['convergenceVerified'] is False
    assert evidence['scientificSpecificationValidated'] is False
    (tmp_path/'Design_S11.csv').write_text('forged')
    with pytest.raises(ValueError, match='changed'):
        native_s11_evidence(result)


def test_native_csv_wrong_grid_rejected_even_with_new_file_hash(tmp_path):
    result = retained_result(tmp_path)
    path = tmp_path/'Design_S11.csv'; raw = path.read_bytes().replace(b'69.3,',b'69.2,')
    path.write_bytes(raw)
    result['artifact_evidence']['Design_S11.csv'] = {'sha256':hashlib.sha256(raw).hexdigest(), 'size_bytes':len(raw)}
    with pytest.raises(ValueError, match='exact requested discrete grid'):
        native_s11_evidence(result)


def test_native_csv_requires_actual_completed_solver_job(tmp_path):
    result = retained_result(tmp_path); result['operational_completion_observed'] = False
    with pytest.raises(ValueError, match='No completed'):
        native_s11_evidence(result)


@pytest.mark.parametrize("points", [True, 1, 2, 4, 102, 103, 9.0, "9"])
def test_sweep_count_rejects_unbounded_or_ambiguous_values(points):
    with pytest.raises(ValueError, match="sweep_points"):
        build_hollow_cube_unit_cell({**UNIT, "sweep_points": points})
    with pytest.raises(ValueError, match="sweep_points"):
        build_filter_simir(geometry(), conductor_model="ideal_pec_sheet", sweep_points=points)


def test_sweep_points_are_request_bound_and_rebuilt_without_geometry_change():
    from simulation.adapters.hfss_construction.canonical_design import validate_design
    for make in (lambda n: build_hollow_cube_unit_cell({**UNIT, "sweep_points": n}),
                 lambda n: build_filter_simir(geometry(), conductor_model="ideal_pec_sheet", sweep_points=n)):
        nine, twenty_one = make(9), make(21)
        a, b = nine["simir"], twenty_one["simir"]
        assert a["nodes"] == b["nodes"] and a["excitations"] == b["excitations"]
        assert digest(a) != digest(b)
        assert a["metadata"]["canonical_design"]["request_sha256"] != b["metadata"]["canonical_design"]["request_sha256"]
        assert validate_design(a, rebuild=True)["request"]["sweep_points"] == 9
        altered = deepcopy(a); altered["studies"][0]["sweeps"][0]["points"] = 21
        with pytest.raises(ValueError, match="exact parameterized construction"):
            validate_design(altered, rebuild=True)


def test_routes_preserve_explicit_nine_point_request():
    app = Flask(__name__); register_design_workflow_routes(app)
    for route, request in (("/api/designs/unit-cell", {**UNIT, "sweep_points": 9}),
                           ("/api/filter/canonical-hfss", {"geometry": geometry(), "conductor_model": "ideal_pec_sheet", "sweep_points": 9})):
        response = app.test_client().post(route, data=yaml_io.dumps(request), content_type='application/yaml')
        assert response.status_code == 200
        assert response.mimetype == 'application/yaml'
        simir = yaml_io.loads(response.get_data())["native_request"]["overrides"]["simir"]
        assert simir["studies"][0]["sweeps"][0]["points"] == 9
        assert simir["metadata"]["canonical_design"]["request"]["sweep_points"] == 9


def test_actual_sample_count_is_bound_not_interpolated_to_ui_default(tmp_path):
    result = retained_result(tmp_path, points=9)
    evidence = native_s11_evidence(result)
    assert len(evidence["samples"]) == 9
    assert evidence["samples"][4]["frequencyHz"] == 77e9
