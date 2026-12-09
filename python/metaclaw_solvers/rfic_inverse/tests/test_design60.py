from copy import deepcopy
from collections import defaultdict
from itertools import product

import pytest

from metaclaw_solvers.rfic_inverse.contract60 import validate_scene
from metaclaw_solvers.rfic_inverse.design60 import (
    SEARCH_SPACE, compile_candidate60, export_gds60, geometric_routing_check,
)


def test_new_layout_is_unqualified_and_contains_full_physical_matching():
    scene=compile_candidate60()
    validate_scene(scene)
    assert scene["cell_envelope_um"]==[0.,0.,240.,180.]
    assert scene["netlist"]["independent_lvs"] is False
    assert scene["partition"]["external_ideal_matching_elements"]==[]
    assert {d["id"] for d in scene["partition"]["devices"]}=={"Q1","CIN","CBYP","COUT","RSTAB","TAP"}
    assert scene["partition"]["bn"]["physical_aperture"] is None
    assert scene["construction_check"]["status"]=="passed"
    with pytest.raises(ValueError,match="unqualified"):validate_scene(scene,require_native=True)


@pytest.mark.parametrize("parameters",[{"gain":12.},{"input_meander_height_um":21.},
                                       {"input_line_width_um":True},{"output_line_width_um":float("inf")}])
def test_unadmitted_edits_fail_before_geometry(parameters):
    with pytest.raises(ValueError):compile_candidate60(parameters)


def test_physical_edit_changes_conductors_with_fixed_devices_ports_and_bias():
    base=compile_candidate60()
    edit=compile_candidate60({"input_meander_height_um":35.},candidate_id="changed60",parent_candidate_id="seed60")
    assert base["numerical_geometry"]["conductors"]!=edit["numerical_geometry"]["conductors"]
    assert base["partition"]["devices"]==edit["partition"]["devices"]
    assert base["ports"]==edit["ports"]
    assert base["bias"]==edit["bias"]
    assert edit["qualification"]["status"]=="unqualified"
    assert "results" not in edit


def test_geometric_connectivity_rejects_an_actual_open_and_short():
    scene=compile_candidate60()
    broken=deepcopy(scene)
    broken["numerical_geometry"]["conductors"]=[b for b in broken["numerical_geometry"]["conductors"] if b["object_id"]!="BASE_R_1"]
    with pytest.raises(ValueError,match="open"):geometric_routing_check(broken)
    short=deepcopy(scene)
    other=deepcopy(short["numerical_geometry"]["conductors"][0]);other.update(object_id="SHORT",net_id="COLLECTOR")
    short["numerical_geometry"]["conductors"].append(other)
    with pytest.raises(ValueError,match="short"):geometric_routing_check(short)


def test_contact_refs_are_local_and_no_semiconductor_bulk_is_replaced_with_metal():
    scene=compile_candidate60()
    assert len(scene["ports"])==19
    assert all(1<=len(port["positive_object_ids"])<=3 for port in scene["ports"])
    assert all(port["negative_object_ids"]==["RETURN_PAD_0"] for port in scene["ports"])
    assert all(port["aperture_um"] is None for port in scene["ports"])
    assert "BN" not in {p["positive_node"] for p in scene["ports"]}
    assert sum(bool(s["holes_um"]) for s in scene["layout"]["flattened_shapes"])==5


def test_bounded_catalogue_extremes_remain_connected_without_moving_interfaces():
    base=compile_candidate60()
    for values in product(*[(b["minimum"],b["maximum"]) for b in SEARCH_SPACE]):
        scene=compile_candidate60(dict(zip([b["id"] for b in SEARCH_SPACE],values)))
        assert scene["construction_check"]["status"]=="passed"
        assert scene["ports"]==base["ports"]
        assert scene["layout"]["bounds_um"][2]<=240.


def test_gds_export_retains_area_per_layer_and_never_overwrites(tmp_path):
    gdstk=pytest.importorskip("gdstk")
    scene=compile_candidate60(); path=tmp_path/"layout.gds"
    export_gds60(scene,path)
    expected=defaultdict(float)
    for shape in scene["layout"]["flattened_shapes"]:
        _,ln,dt=shape["layer_id"].split(":")
        expected[int(ln),int(dt)]+=gdstk.Polygon(shape["outer_um"]).area()-sum(gdstk.Polygon(r).area() for r in shape["holes_um"])
    actual=defaultdict(float)
    for p in gdstk.read_gds(path).top_level()[0].get_polygons():actual[p.layer,p.datatype]+=p.area()
    assert actual==pytest.approx(expected,abs=.002)
    with pytest.raises(FileExistsError):export_gds60(scene,path)
