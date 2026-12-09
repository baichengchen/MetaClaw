"""Pure mode/source and native API object checks: no extraction/database read."""
from copy import deepcopy
from pathlib import Path
import pytest
from metaclaw_core import yaml_io
from metaclaw_core.rfdesign import extraction_modes as modes
from metaclaw_solvers.rfic_array import extraction_profile as profiles,extraction_backend as backend

ROOT=Path(__file__).resolve().parents[4]
PROFILE=ROOT/'research/artifacts/rfic-engineering-v4-20261002/engine/profile-02/profile.yaml'

def test_requested_and_observed_are_independent_and_claims_fail_closed():
    requested=modes.build_requested({'strict_options':profiles.STRICT_OPTIONS})
    assert modes.evaluate_mode(requested,requested,claims=['geometry_recognition','net_inventory'])['eligible']
    assert not modes.evaluate_mode(requested,requested,claims=['comparison'])['eligible']
    observed=deepcopy(requested);observed['options']['disable_tap_extraction']=True
    assert modes.evaluate_mode(requested,observed,claims=['body_access'])['reasons']==['NATIVE_MODE_MISMATCH','TAP_RECOGNITION_DISABLED']
    observed=deepcopy(requested);observed['options']['layout_netlist']='supplied.cir';observed['mode']='diagnostic_script'
    assert 'LAYOUT_EXTRACTION_SKIPPED' in modes.evaluate_mode(requested,observed,claims=['geometry_recognition'])['reasons']
    assert not modes.evaluate_mode(requested,requested,claims=['invented'])['eligible']
    observed['options']['net_only']=False;observed['mode']='supplied_netlist_comparison'
    assert 'LAYOUT_EXTRACTION_SKIPPED' in modes.evaluate_mode(observed,observed,claims=['final_channel_comparison'])['reasons']

def test_mode_strict_types_and_implicit_ports_reductions():
    requested=modes.build_requested({'strict_options':profiles.STRICT_OPTIONS})
    bad=deepcopy(requested);bad['options']['net_only']=1
    with pytest.raises(ValueError):modes.validate_mode(bad)
    observed=deepcopy(requested);observed['options']['implicit_nets']='*';observed['options']['ignore_top_ports_mismatch']=True
    observed['options']['purge_devices']=True
    reasons=modes.evaluate_mode(requested,observed,claims=['hard_routing','final_channel_comparison'])['reasons']
    assert {'UNREVIEWED_IMPLICIT_NET_POLICY','TOP_PORT_MISMATCH_IGNORED','UNREVIEWED_REDUCTION'}<=set(reasons)

def test_actual_local_layer_provenance_and_generated_observation_boundary():
    profile=yaml_io.read_yaml(PROFILE);profile['schema']=profiles.SCHEMA
    profile['mode_policy']=modes.build_requested(profile)
    profile['layer_declarations']=profiles.layer_declarations(profile['source_root'])
    profiles.validate_profile(profile)
    rows={r['symbol']:r for r in profile['layer_declarations']}
    assert rows['npn_sub']['derived_expression']=='npn_mk.not(npn_exclude)'
    assert rows['rhigh_sub']['derived_expression']=='rhigh_res.sized(5.nm)'
    assert rows['cont_drw']['original_gds']=={'layer':6,'datatype':0}
    assert rows['ptap']['semantic_role']=='tap_region'
    request={k:'synthetic' for k in backend.IDENTITY_FIELDS};request['dbu_um']=.001
    request.update(native_policy=profile['mode_policy'],native_layer_declarations=profile['layer_declarations'],context={'parent_obligations':[]})
    hook=backend._export_hook(request,profile)
    assert 'metahz.rfic-native-device-extraction/2' in hook
    assert 'native_l2n.shapes_of_terminal(ref)' in hook
    assert 'IGNORE_TOP_PORTS_MISMATCH' in hook
    assert "'additional_transform'=>'IDENTITY'" in hook
    assert "'native_domain_id'=>nil" in hook
    assert "'database_stage'=>'in_memory_pre_rfmos_alias'" in hook
    assert "'saved_database_relation'=>'post_alias_identity_not_established'" in hook
    assert '.register(' not in hook and '.transformed(' not in hook
    assert 'reference.netlist' not in hook

def test_native_api_integer_polygon_preserves_hole_and_already_placed_coordinates():
    db=pytest.importorskip('klayout.db')
    polygon=db.Polygon(db.Box(100,200,160,260));polygon.insert_hole(db.Box(110,210,130,230))
    outer=[[p.x,p.y] for p in polygon.each_point_hull()]
    holes=[[[p.x,p.y] for p in polygon.each_point_hole(i)] for i in range(polygon.holes())]
    assert set(map(tuple,outer))=={(100,200),(160,200),(160,260),(100,260)}
    assert len(holes)==1 and set(map(tuple,holes[0]))=={(110,210),(130,210),(130,230),(110,230)}
    assert hasattr(db.LayoutToNetlist,'shapes_of_terminal')
    assert hasattr(db.LayoutToNetlist,'layer_info')
