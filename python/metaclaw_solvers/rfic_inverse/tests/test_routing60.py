from copy import deepcopy
import json

import pytest

from metaclaw_solvers.rfic_inverse import routing60 as r
from metaclaw_solvers.rfic_inverse.conditional_interface60 import compile_conditional_interface
from metaclaw_solvers.rfic_inverse.contract60 import validate_scene
from metaclaw_solvers.rfic_inverse.design60 import compile_local_access_candidate60,geometric_routing_check
from metaclaw_solvers.rfic_inverse.family60 import validate_matching_member


@pytest.fixture(scope='module')
def parent():
    return compile_local_access_candidate60(r.PARAMETERS,candidate_id=r.PARENT_ID)


@pytest.fixture
def rules(monkeypatch):
    monkeypatch.setattr(r,'_rules',lambda _:deepcopy(r._RULES))


@pytest.fixture(scope='module')
def protocol():
    return r.frozen_protocol(created_at='2026-09-29T10:02:23.643+00:00')


@pytest.fixture(scope='module')
def candidate(parent,protocol):
    # Source geometry control uses the exact reviewed rule values, without
    # requiring the optional PDK checkout to be present on every test host.
    return r._compile(parent,protocol,'routing_control',deepcopy(r._RULES))


def test_complete_compact_preservation_and_pending_sources(parent,candidate,protocol):
    old=[s for s in parent['layout']['flattened_shapes'] if s['ownership']=='compact_device']
    new=[s for s in candidate['layout']['flattened_shapes'] if s['ownership']=='compact_device']
    assert old==new and len(new)==2605
    assert candidate['partition']['devices']==parent['partition']['devices']
    assert candidate['layout']['physical_pins']==parent['layout']['physical_pins']
    assert candidate['technology']==parent['technology']
    assert len(candidate['numerical_geometry']['conductors'])==875
    assert len(parent['numerical_geometry']['conductors'])==238
    assert candidate['routing_protocol']==protocol
    assert candidate['contact_rebinding']['source_ids']==['B__E','C__E','Q1_BN__E']
    assert candidate['contact_rebinding']['physical_interface_qualified'] is False
    assert parent['ports'][0]['aperture_um'] is not None
    assert candidate['ports'][0]['aperture_um'] is None


def test_distributed_arrays_have_continuous_full_height_entry(candidate):
    by={s['id']:s for s in candidate['layout']['flattened_shapes']}
    assert not any(x.startswith('ROUTING_EMITTER_STACK/via1/') for x in by)
    for name in ('ROUTING_COLLECTOR_STACK','ROUTING_EMITTER_STACK'):
        records=candidate['routing_arrays'][name]
        assert [x['cuts'] for x in records]==([80]*4+[40,4] if 'COLLECTOR' in name else [80]*3+[40,4])
        m5=r._rectangle_bounds(by[name+'/Metal5'])
        assert m5[3]-m5[1]>=16.58-1e-9
    m1=r._rectangle_bounds(by['ROUTING_COLLECTOR_STACK/Metal1'])
    assert m1[3]-m1[1]>=16.28-1e-9
    assert candidate['routing_structure']['all_new_same_layer_compact_metal_positive_area_overlap'] is False
    assert candidate['construction_check']['status']=='passed'


def test_historical_and_native_admission_remain_closed(candidate):
    with pytest.raises(ValueError,match='S1 source'):compile_conditional_interface(candidate)
    with pytest.raises(ValueError,match='matching family'):validate_matching_member(candidate)
    with pytest.raises(ValueError,match='unqualified'):validate_scene(candidate,require_native=True)


def test_closed_reconstruction(candidate,parent,protocol,rules):
    assert r.validate_routing_candidate(candidate,parent,protocol) is candidate


@pytest.mark.parametrize('kind',['compact','model','via','pin','bias','status','old_artifact'])
def test_mutations_cannot_enter_new_family(candidate,parent,protocol,rules,kind):
    bad=deepcopy(candidate)
    if kind=='compact':bad['layout']['flattened_shapes'][0]['outer_um'][0][0]+=.005
    elif kind=='model':bad['partition']['devices'][0]['parameters']['Nx']=9
    elif kind=='via':bad['numerical_geometry']['conductors'][-20]['conductivity_S_m']*=2
    elif kind=='pin':bad['layout']['physical_pins'][0]['bounds_um'][0]+=.005
    elif kind=='bias':bad['bias']['base_bias_supply_V']=1.0
    elif kind=='old_artifact':bad['native_receipts']={'old_candidate':'sft_replay60_local_access','passed':True}
    else:bad['contact_rebinding']['physical_interface_qualified']=True
    with pytest.raises(ValueError,match='closed reconstruction'):
        r.validate_routing_candidate(bad,parent,protocol)


def test_flare_pin_interval_is_not_inferred_from_a_label(candidate):
    bad=deepcopy(candidate)
    next(p for p in bad['layout']['physical_pins'] if p['id']=='Q1.E')['bounds_um'][1]=80.
    with pytest.raises(ValueError,match='original complete pin side'):r.check_access_structure(bad)


def test_new_actual_short_is_rejected(candidate):
    bad=deepcopy(candidate)
    next(b for b in bad['numerical_geometry']['conductors'] if b['object_id']=='ROUTING_COLLECTOR_TM2')['net_id']='RETURN'
    with pytest.raises(ValueError,match='Actual conductor short'):geometric_routing_check(bad)


@pytest.mark.parametrize('field,value',[('current_margin',1.0),('maximum_coupled_DC_evaluations',13),
    ('collector_max_A',.03),('native_execution_authorized_by_protocol',True),('Nx',11)])
def test_prospective_budget_cannot_change_silently(protocol,field,value):
    bad=deepcopy(protocol);bad[field]=value
    with pytest.raises(ValueError,match='frozen prospective'):r.validate_protocol(bad)


@pytest.mark.parametrize('stamp',['2026-09-29','2026-09-29T10:00:00','2026-09-29T10:00:00+00:00'])
def test_frozen_protocol_requires_complete_timestamp(stamp):
    with pytest.raises(ValueError):r.frozen_protocol(created_at=stamp)


def test_pinned_via_rules_are_semantically_rechecked(tmp_path):
    path=tmp_path/'ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib/sg13g2_tech.json'
    path.parent.mkdir(parents=True)
    values=deepcopy(r._RULES)
    path.write_text(json.dumps({'techParams':values}))
    assert r._rules(tmp_path)==values
    values['TV1_a']=.4
    path.write_text(json.dumps({'techParams':values}))
    with pytest.raises(ValueError,match='Pinned PDK'):r._rules(tmp_path)


def test_bias_trial_preserves_geometry_but_cannot_accept_itself(candidate,parent,protocol,rules):
    trial=r.compile_bias_trial(candidate,parent,protocol,trial_id='routing_bias_01',base_supply_V=.85)
    for key in ('layout','numerical_geometry','partition','ports','routing_arrays'):
        assert trial[key]==candidate[key]
    assert trial['bias']['base_bias_supply_V']==.85
    assert candidate['bias']['base_bias_supply_V']==1.05
    assert trial['bias_trial']['accepted_bias'] is False
    assert trial['bias_trial']['static_results_reopened'] is False
    assert trial['bias_trial']['AC_authorized'] is False
    assert r.validate_bias_trial(trial,candidate,parent,protocol) is trial
    trial['bias_trial']['accepted_bias']=True
    with pytest.raises(ValueError,match='exact geometry/base-supply'):
        r.validate_bias_trial(trial,candidate,parent,protocol)


@pytest.mark.parametrize('voltage',[.69,1.11,True,float('nan')])
def test_bias_trial_closed_supply_bracket(candidate,parent,protocol,rules,voltage):
    with pytest.raises(ValueError,match='base-supply bracket'):
        r.compile_bias_trial(candidate,parent,protocol,trial_id='bad_bias',base_supply_V=voltage)


def test_v2_changes_only_the_failed_collector_bridge(candidate,parent,rules):
    protocol=r.frozen_protocol(created_at='2026-09-29T10:16:00.000+00:00',geometry_revision=r.REVISION_V2)
    revised=r.compile_routing_candidate(parent,protocol,candidate_id='routing_control_002')
    old={x['id']:x for x in candidate['layout']['flattened_shapes']}
    new={x['id']:x for x in revised['layout']['flattened_shapes']}
    assert old.keys()==new.keys()
    assert [k for k in old if old[k]!=new[k]]==['ROUTING_COLLECTOR_TM2']
    assert old['ROUTING_COLLECTOR_TM2']['route_width_um']==3.
    assert new['ROUTING_COLLECTOR_TM2']['route_width_um']==4.
    assert revised['family_id']==r.FAMILY_V2
    assert revised['lineage']['failed_parent_DRC_retained'] is True
    assert revised['bias']==candidate['bias']
    assert revised['partition']==candidate['partition']
    assert r.validate_routing_source(revised) is revised
