"""Real web-route and export checks for the bounded coupled-line example."""
from copy import deepcopy
import json
import math

import numpy as np
import pytest
from metaclaw_core.yaml_io import loads, dumps

import app
from filterlib import planar_web
from filterlib.planar_coupled import analyze_sections


def yaml_reply(response):
    assert response.mimetype == "application/yaml"
    return loads(response.get_data())


@pytest.fixture(scope="module")
def client():
    return app.app.test_client()


@pytest.fixture(scope="module")
def design(client):
    response=client.post("/api/filter/design",data=dumps({"spec":deepcopy(planar_web.DEFAULT_PLA_WEB_SPEC)}), content_type="application/yaml")
    assert response.status_code==200,response.get_data(as_text=True)
    return yaml_reply(response)


def test_real_route_returns_accepted_dimension_bound_pla_example(design):
    assert design["success"] is True
    assert design["planar"]["acceptance"]["accepted"] is True
    assert design["status"]=="nominal_model_mask_passed"
    assert design["spec"]["f1_hz"]==2.4e9
    assert design["spec"]["f2_hz"]==2.5e9
    assert design["spec"]["substrate"]["metal_thickness_um"]==60
    assert design["geometry"]["schema"]==planar_web.GEOMETRY_SCHEMA
    assert len(design["geometry"]["shapes"])==8
    assert len(design["geometry"]["resonators"])==3
    assert len(design["geometry"]["feedlines"])==2
    assert len(design["response"]["f_hz"])<=2001
    assert design["geometry"]["ports"][0]["x_mm"]==3.
    assert design["geometry"]["ports"][1]["x_mm"]<design["geometry"]["board"]["w_mm"]
    assert "<svg" in design["svg"]
    json.dumps(design,allow_nan=False)


@pytest.mark.parametrize("lossless",[False,True])
def test_web_curves_recompute_from_emitted_dimensions(design,lossless):
    payload=design["ideal_response" if lossless else "response"]
    frequencies=np.asarray(payload["f_hz"])
    assert 2.4e9 in frequencies and 2.5e9 in frequencies
    assert np.sum((frequencies>=2.4e9)&(frequencies<=2.5e9))>=1601
    actual=analyze_sections(design["geometry"]["sections"],frequencies,
        er=2.7,tan_delta=0. if lossless else .009,h_m=.001,t_m=60e-6,
        include_conductor_loss=not lossless,z0_ohm=50.)
    for name,i,j in (("s11",0,0),("s21",1,0),("s12",0,1),("s22",1,1)):
        emitted=np.array(payload[name+"_re"])+1j*np.array(payload[name+"_im"])
        np.testing.assert_allclose(emitted,actual["s"][:,i,j],atol=2e-12,rtol=2e-12)


def test_geometric_center_conversion_preserves_requested_band_edges():
    cfg=planar_web.validate_planar_web_spec(dict(technology=planar_web.TECHNOLOGY,
        f0_hz=math.sqrt(2.4e9*2.5e9),bw_hz=1e8))
    assert cfg["f1_hz"]==pytest.approx(2.4e9,abs=1e-6)
    assert cfg["f2_hz"]==pytest.approx(2.5e9,abs=1e-6)


@pytest.mark.parametrize("patch",[
    {"order":4},{"order":True},{"tx_zeros":[1.8]},
    {"topology":"folded"},{"cross_couplings":[]},{"temperature_c":25},
    {"f1_hz":float("nan")},{"f2_hz":2.3e9},{"z0":0},
    {"return_loss_db":20},
    {"substrate":{"name":"PLA","er":2.7,"h_mm":1.,"tand":.009,"metal_thickness_um":60.,"roughness_um":1}},
    {"substrate":{"er":2.7,"h_mm":1.,"tand":.009}},
])
def test_route_rejects_unimplemented_or_malformed_requirements(client,patch):
    spec={**deepcopy(planar_web.DEFAULT_PLA_WEB_SPEC),**patch}
    if not math.isfinite(spec["f1_hz"]):
        body=dumps({"spec":{**spec,"f1_hz":0}})
        assert body.count("f1_hz: 0") == 1
        response=client.post("/api/filter/design",data=body.replace("f1_hz: 0","f1_hz: .nan"),content_type="application/yaml")
        assert response.status_code==400,response.get_data(as_text=True)
        assert yaml_reply(response)["code"] == "invalid_yaml"
    else:
        response=client.post("/api/filter/design",data=dumps({"spec":spec}), content_type="application/yaml")
        assert response.status_code==422,response.get_data(as_text=True)
        assert yaml_reply(response)["success"] is False
    assert not app._FILTER_PLANAR_SYNTHESIS_LOCK.locked()


def test_route_bounds_concurrent_work_and_releases_lock_after_error(client,monkeypatch):
    app._FILTER_PLANAR_SYNTHESIS_LOCK.acquire()
    try:
        busy=client.post("/api/filter/design",data=dumps({"spec":planar_web.DEFAULT_PLA_WEB_SPEC}), content_type="application/yaml")
        assert busy.status_code==429
    finally:
        app._FILTER_PLANAR_SYNTHESIS_LOCK.release()
    def broken(*args,**kwargs):
        raise RuntimeError("controlled error for route cleanup test")
    monkeypatch.setattr(planar_web,"synthesize_planar_bandpass",broken)
    failed=client.post("/api/filter/design",data=dumps({"spec":planar_web.DEFAULT_PLA_WEB_SPEC}), content_type="application/yaml")
    assert failed.status_code==500
    assert not app._FILTER_PLANAR_SYNTHESIS_LOCK.locked()


@pytest.mark.parametrize("fmt",["yaml","dxf"])
def test_actual_export_route_preserves_internal_ports_and_bottom_ground(client,design,fmt):
    response=client.post("/api/filter/export",data=dumps({"format":fmt,"geometry":design["geometry"]}), content_type="application/yaml")
    assert response.status_code==200,response.get_data(as_text=True)
    exported=yaml_reply(response)
    assert exported["filename"].endswith("."+fmt)
    if fmt=="yaml":
        recovered=loads(exported["content"])
        assert recovered==design["geometry"]
        assert recovered["ports"][0]["x_mm"]==3.
    else:
        text=exported["content"]
        assert text.count("LWPOLYLINE")==10  # Eight top strips, ground, outline.
        assert "BOTTOM_GROUND" in text and "BOARD_OUTLINE" in text


def test_export_rejects_polygon_changed_without_corresponding_dimensions(client,design):
    geometry=deepcopy(design["geometry"])
    geometry["shapes"][0]["points_mm"][0][0]+=.1
    response=client.post("/api/filter/export",data=dumps({"format":"dxf","geometry":geometry}), content_type="application/yaml")
    assert response.status_code==422


def test_real_design_and_touchstone_export_bind_75_ohm_reference(client):
    response=client.post("/api/filter/design",data=dumps({"spec":{**deepcopy(planar_web.DEFAULT_PLA_WEB_SPEC),"z0":75.}}), content_type="application/yaml")
    assert response.status_code==200,response.get_data(as_text=True)
    design75=yaml_reply(response)
    assert design75["response"]["z0_ohm"]==75.
    assert design75["geometry"]["meta"]["z0"]==75.
    exported=client.post("/api/filter/export",data=dumps({"format":"s2p","response":design75["response"]}), content_type="application/yaml")
    assert exported.status_code==200,exported.get_data(as_text=True)
    content=yaml_reply(exported)["content"]
    assert "# HZ S RI R 75" in content
    rows=[line for line in content.splitlines() if line and line[0] not in "!#"]
    first=[float(value) for value in rows[0].split()]
    assert first[0]==pytest.approx(design75["response"]["f_hz"][0],rel=1e-15)
    np.testing.assert_allclose(first[3:5],[design75["response"]["s21_re"][0],design75["response"]["s21_im"][0]],atol=1e-12)
