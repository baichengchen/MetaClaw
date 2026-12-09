from copy import deepcopy

import pytest

from metaclaw_solvers.rfic_inverse import routing60 as r
from metaclaw_solvers.rfic_inverse import routing_interface60 as interface
from metaclaw_solvers.rfic_inverse.conditional_interface60 import compile_conditional_interface,validate_conditional_interface
from metaclaw_solvers.rfic_inverse.design60 import compile_local_access_candidate60


@pytest.fixture(scope='module')
def family():
    parent=compile_local_access_candidate60(r.PARAMETERS,candidate_id=r.PARENT_ID)
    protocol=r.frozen_protocol(created_at='2026-09-29T10:03:52.904+00:00')
    scene=r._compile(parent,protocol,'routing_interface_control',deepcopy(r._RULES))
    return parent,scene


@pytest.fixture
def rules(monkeypatch):
    monkeypatch.setattr(r,'_rules',lambda _:deepcopy(r._RULES))


def test_actual_new_contact_roster_reconstructs_and_old_member_stays_distinct(family,rules):
    parent,scene=family
    original=compile_conditional_interface(parent)
    record=interface.compile_routing_interface(scene)
    assert len(record['unique_caps'])==26 and len(record['ports'])==16 and record['graph_rank']==16
    assert len(record['external_conductors'])==875
    assert record['numerical_electrodes']==original['numerical_electrodes']
    assert record['unique_caps']['E']['object_id']=='ROUTING_EMITTER_ACCESS'
    assert record['unique_caps']['E']!=original['unique_caps']['E']
    assert record['unique_caps']['C']['object_id']=='ROUTING_COLLECTOR_ACCESS'
    for node,width in [('B',1.),('C',16.5),('E',16.5)]:
        cap=record['unique_caps'][node];ys=[q[1] for q in cap['corners_um']]
        assert cap['normal_axis']==0 and max(ys)-min(ys)==width
    assert record['routing_reference_policy']['chart_widths_um']['C__E']==16.5
    assert record['physical_qualification'] is False and record['native_execution_admitted'] is False
    assert validate_conditional_interface(record,scene) is record
    assert validate_conditional_interface(original,parent) is original
    with pytest.raises(ValueError):validate_conditional_interface(original,scene)


@pytest.mark.parametrize('mutation',['old_E_cap','new_chart_sign','physical_claim'])
def test_borrowed_caps_and_modified_charts_are_rejected(family,rules,mutation):
    parent,scene=family
    record=interface.compile_routing_interface(scene)
    if mutation=='old_E_cap':record['unique_caps']['E']=compile_conditional_interface(parent)['unique_caps']['E']
    elif mutation=='new_chart_sign':record['ports'][0]['integration_line_um'].reverse()
    else:record['physical_qualification']=True
    with pytest.raises(ValueError,match='source/face reconstruction'):
        validate_conditional_interface(record,scene)


def test_descriptor_cannot_grant_geometry_or_model_edits(family,rules):
    _,scene=family;bad=deepcopy(scene)
    bad['partition']['devices'][0]['parameters']['Nx']=11
    with pytest.raises(ValueError,match='closed reconstruction'):interface.compile_routing_interface(bad)


def test_v2_descriptor_explicit_PDK_root_reaches_nested_reconstruction(family,tmp_path):
    import json
    parent,_=family
    path=tmp_path/'ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib/sg13g2_tech.json'
    path.parent.mkdir(parents=True);path.write_text(json.dumps({'techParams':r._RULES}))
    protocol=r.frozen_protocol(created_at='2026-09-29T10:16:00.000+00:00',geometry_revision=r.REVISION_V2)
    scene=r.compile_routing_candidate(parent,protocol,candidate_id='routing_v2_interface_control',pdk_root=tmp_path)
    record=interface.compile_routing_interface(scene,pdk_root=tmp_path)
    assert record['member']==interface.MEMBER_V2
    assert validate_conditional_interface(record,scene,pdk_root=tmp_path) is record
    wrong=deepcopy(r._RULES);wrong['TV1_a']=.4;path.write_text(json.dumps({'techParams':wrong}))
    with pytest.raises(ValueError,match='Pinned PDK'):
        validate_conditional_interface(record,scene,pdk_root=tmp_path)


def test_canonical_bias_source_has_separate_closed_admission(family,rules):
    parent,scene=family
    trial=r.compile_bias_trial(scene,parent,scene['routing_protocol'],trial_id='routing_bias_interface',base_supply_V=.83)
    with pytest.raises(ValueError,match='Exact routing source family'):r.validate_routing_source(trial)
    assert r.validate_routing_bias_source(trial) is trial
    record=interface.compile_routing_interface(trial)
    assert record['bias_source_binding']['base_supply_V']==.83
    assert record['bias_source_binding']['static_solution_inherited'] is False
    assert record['bias_source_binding']['accepted_bias'] is False
    assert record['unique_caps']==interface.compile_routing_interface(scene)['unique_caps']
    assert validate_conditional_interface(record,trial) is record
    trial['bias']['collector_supply_V']=1.3
    with pytest.raises(ValueError,match='exact geometry/base-supply'):r.validate_routing_bias_source(trial)
