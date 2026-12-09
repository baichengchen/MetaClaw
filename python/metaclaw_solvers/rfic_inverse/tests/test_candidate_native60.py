"""Prospective bias policy and raw/deck controls; no native execution."""
from copy import deepcopy
import numpy as np
import pytest

from metaclaw_solvers.rfic_inverse import candidate_native60 as c
from metaclaw_solvers.rfic_inverse import routing60 as r
from metaclaw_solvers.rfic_inverse import routing_interface60 as ri
from metaclaw_solvers.rfic_inverse import conditional_native_bias60 as dc
from metaclaw_solvers.rfic_inverse import native60, coupling60
from metaclaw_solvers.rfic_inverse.design60 import compile_local_access_candidate60
from metaclaw_solvers.rfic_inverse.tests.test_conditional_native_bias60 import write_raw


@pytest.fixture
def protocol():
    return r.frozen_protocol(created_at='2026-09-29T10:03:52.904+00:00',geometry_revision=r.REVISION_V2)


def observed(protocol,n,vb,ic,*,vbe=.8,vce=1.,temp=27.,numerical=True,ib=.00002):
    trial=dict(candidate_id=f'trial_{n}',bias_trial=dict(geometry_candidate_id='root_002'),
        routing_protocol=protocol,bias=dict(base_bias_supply_V=vb))
    point=dict(schema=dc.SCHEMA,candidate_id=trial['candidate_id'],bias=trial['bias'],raw_directory=f'/manufactured/{n}',
        metrics=dict(numerical_gates_passed=numerical),operating_point_violations=[],devices={'Q1':dict(
        terminal_voltages_V=dict(C=vce,B=vbe,E=0.,BN=0.),
        terminal_currents_into_A=dict(C=ic,B=ib,E=-ic-ib,BN=0.),temperature_C=temp)})
    return c.electrical_observation(trial,point)


def test_bounded_probes_then_exact_bisection_and_target_pending(protocol):
    history=[]
    for n,(v,ic) in enumerate([(.70,.001),(.74,.002),(.78,.004),(.82,.009),(.80,.008)]):
        suggestion=c.suggest_next_bias(protocol,history)
        assert suggestion['status']=='probe' and suggestion['next_base_supply_V']==v
        history.append(observed(protocol,n,v,ic))
    result=c.suggest_next_bias(protocol,history)
    assert result['status']=='target_pending_current_replay'
    assert not result['accepted_bias'] and not result['AC_admitted'] and not result['physical_qualification']


def test_actual_VBE_headroom_prevents_automatic_upper_endpoint(protocol):
    history=[observed(protocol,0,.70,.001,vbe=.945)]
    assert c.suggest_next_bias(protocol,history)['next_base_supply_V']==.705
    history.append(observed(protocol,1,.705,.0011,vbe=.95))
    assert c.suggest_next_bias(protocol,history)['status']=='stop'
    assert all(r['base_supply_V']<1.10 for r in history)


@pytest.mark.parametrize('kwargs',[dict(vbe=.961),dict(vce=.39),dict(temp=126),dict(numerical=False)])
def test_retains_failed_actual_point_and_stops(protocol,kwargs):
    history=[observed(protocol,0,.70,.001,**kwargs)];copy=deepcopy(history)
    result=c.suggest_next_bias(protocol,history)
    assert result['status']=='stop' and history==copy
    assert not result['AC_admitted']


@pytest.mark.parametrize('kwargs',[dict(temp=106),dict(ib=.00021),dict(vbe=.9,vce=.8)])
def test_source_caps_and_forward_active_are_independent(protocol,kwargs):
    history=[observed(protocol,0,.70,.008,**kwargs)]
    assert not history[0]['electrical_target_passed']
    assert c.suggest_next_bias(protocol,history)['status']=='stop'


def test_budget_and_immutable_prospective_sequence(protocol):
    history=[]
    for n in range(12):
        proposal=c.suggest_next_bias(protocol,history)
        # An intentionally flat manufactured response lets policy reach the
        # upper bracket once, then stop without another or duplicated probe.
        if proposal['status']!='probe':break
        history.append(observed(protocol,n,proposal['next_base_supply_V'],.001))
    result=c.suggest_next_bias(protocol,history)
    assert result['status']=='stop' and len(history)<=12
    assert max(x['base_supply_V'] for x in history)<=1.10
    with pytest.raises(ValueError,match='at-most-twelve'):c.suggest_next_bias(protocol,history*13)
    changed=deepcopy(history[:2]);changed[1]['base_supply_V']=1.1
    with pytest.raises(ValueError,match='departed'):c.suggest_next_bias(protocol,changed)
    changed=deepcopy(history[:1]);changed[0]['checks']['target']=True
    with pytest.raises(ValueError,match='Checks differ'):c.suggest_next_bias(protocol,changed)


def test_one_geometry_and_distinct_trial_ids(protocol):
    rows=[observed(protocol,0,.70,.001),observed(protocol,1,.74,.002)]
    rows[1]['geometry_candidate_id']='old_S1'
    with pytest.raises(ValueError,match='One frozen'):c.suggest_next_bias(protocol,rows)
    rows[1]['geometry_candidate_id']='root_002';rows[1]['trial_id']=rows[0]['trial_id']
    with pytest.raises(ValueError,match='Distinct'):c.suggest_next_bias(protocol,rows)


def test_explicit_pdk_root_reaches_trial_DC_AC_and_all18_basis(tmp_path,monkeypatch,protocol):
    """Actual closed source reconstruction + manufactured passive/raw point."""
    sentinel=tmp_path/'explicit_pdk_root';seen=[]
    def rules(path):
        assert path==sentinel
        seen.append(path)
        return deepcopy(r._RULES)
    monkeypatch.setattr(r,'_rules',rules)
    parent=compile_local_access_candidate60(r.PARAMETERS,candidate_id=r.PARENT_ID)
    root=r._compile(parent,protocol,'root_002',deepcopy(r._RULES))
    trial=r.compile_bias_trial(root,parent,protocol,trial_id='bias_001',base_supply_V=.85,pdk_root=sentinel)
    descriptor=ri.compile_routing_interface(trial,pdk_root=sentinel)
    names=list(descriptor['unique_caps']);index={k:i for i,k in enumerate(names)};g=np.zeros((26,26))
    def branch(a,b,value):
        x=np.zeros(26);x[index[a]]=1.;x[index[b]]=-1.;g[:]+=value*np.outer(x,x)
    branch('VCC','C',.001/.3);branch('E','LOCAL_RETURN_VCC',.00101/.01)
    branch('VBIAS','B',.00001/.04)
    reduction=dc.bind_reduction(trial,descriptor,names,g,g.copy(),pdk_root=sentinel)
    potential=dict.fromkeys(names,0.);potential.update(C=.9,E=.01,B=.81,VCC=1.2,VBIAS=.85)
    raw={f'v({n})'.lower():x for n,x in potential.items()}
    for d in trial['partition']['devices']:
        for t,node in d['terminals'].items():
            raw[f'v(I_{d["id"]}_{t})'.lower()]=potential[node]
            raw[f'i(VS_{d["id"]}_{t})'.lower()]=0.
    raw.update({'i(vs_q1_c)':.001,'i(vs_q1_b)':.00001,'i(vs_q1_e)':-.00101,
        'i(vvcc)':-.001,'i(vvbias)':-.00001,'i(vgauge)':0.,'v(xq1.t)':0.})
    # The distinct supply returns require a physical return branch too.
    # Tie by finite G, with the measured local return drop supplying base KCL.
    potential['LOCAL_RETURN_VBIAS']=-.0001
    potential['VBIAS']=.8499;potential['B']=.8099
    branch('LOCAL_RETURN_VBIAS','LOCAL_RETURN_VCC',.1)
    reduction=dc.bind_reduction(trial,descriptor,names,g,g.copy(),pdk_root=sentinel)
    raw['v(local_return_vbias)']=-.0001;raw['v(vbias)']=.8499;raw['v(b)']=.8099;raw['v(i_q1_b)']=.8099
    (tmp_path/'circuit.cir').write_text(dc.compile_dc_deck(trial,reduction,pdk_root=sentinel),encoding='ascii')
    write_raw(tmp_path/'op.raw',raw)
    result=c.read_trial_observation(trial,reduction,tmp_path,pdk_root=sentinel)
    assert result['point']['metrics']['numerical_gates_passed']
    assert not result['observation']['accepted_bias']
    deck,regular=native60.compile_deck(trial,reduction,result['point'],protocol['RF_frequencies_hz'],pdk_root=sentinel)
    assert regular and deck.count('\nac lin 5 ')==18 and deck.count('\nVC_')==18
    basis=coupling60.conditional_terminal_basis(trial,descriptor,pdk_root=sentinel)
    assert basis['native_terminal_count']==18 and basis['source_rank']==16
    assert coupling60.conditional_binding(trial,descriptor,pdk_root=sentinel)['candidate']['candidate_id']=='bias_001'
    assert len(seen)>8


def section_report(*,ratio=.5):
    from metaclaw_solvers.rfic_inverse.candidate_dc_fields60 import SCHEMA,FRACTIONS
    rows=[]
    for name,layer,axes in [('metal','Metal1',(0,1)),('cut','Via1',(2,))]:
        sections=[dict(axis=a,fraction=f,absolute_current_A=ratio*.001,PDK_reference_current_A=.001)
                  for a in axes for f in FRACTIONS]
        rows.append(dict(object_id=name,layer=layer,physical_scene_object=True,sections=sections,
            requested_sections=len(sections),complete_section_area_verified=True))
    fields=dict(schema=SCHEMA,candidate_id='root_002',objects=rows,terminal_voltages_V={'B':.8},
        all_physical_objects_observed=True,all_requested_section_areas_verified=True,
        fragment_loss_counted_once=True,complete_original_cell_Joule_W=.001)
    root=dict(candidate_id='root_002',numerical_geometry=dict(conductors=[dict(object_id='metal'),dict(object_id='cut')]))
    point=dict(node_voltages_V={'B':.8},metrics=dict(independent_basis_Joule_W=.001))
    return fields,point,root


@pytest.mark.parametrize('ratio,passed',[(.5,True),(2/3,True),(.667,False),(1.,False)])
def test_current_margin_is_frozen_and_not_physical_signoff(protocol,ratio,passed):
    fields,point,root=section_report(ratio=ratio)
    result=c._current_reference_gate(fields,point,root,protocol)
    assert result['passed'] is passed and result['maximum_allowed_ratio']==2/3
    assert not result['physical_qualification'] and not result['lifetime_signoff']


@pytest.mark.parametrize('mutation',['missing_cut','missing_axis','wrong_voltage','joule','missing_area'])
def test_current_report_cannot_drop_a_neck_or_substitute_a_point(protocol,mutation):
    fields,point,root=section_report()
    if mutation=='missing_cut':fields['objects'].pop()
    elif mutation=='missing_axis':fields['objects'][0]['sections']=fields['objects'][0]['sections'][:3]
    elif mutation=='wrong_voltage':fields['terminal_voltages_V']['B']=.81
    elif mutation=='joule':fields['complete_original_cell_Joule_W']*=1.01
    else:fields['objects'][0]['complete_section_area_verified']=False
    with pytest.raises(ValueError):c._current_reference_gate(fields,point,root,protocol)


@pytest.mark.parametrize('ratio,prepared',[(.5,True),(.8,False)])
@pytest.mark.parametrize('include_context',[False,True])
@pytest.mark.parametrize('reuse_basis',[False,True])
def test_final_freeze_calls_fixed_current_observer_after_native_replay(monkeypatch,protocol,ratio,prepared,include_context,reuse_basis):
    from metaclaw_solvers.rfic_inverse import candidate_dc_fields60 as fields_module
    from types import SimpleNamespace
    fields,point,root=section_report(ratio=ratio);root['routing_protocol']=protocol
    trial=dict(candidate_id='trial0',bias_trial=dict(geometry_candidate_id='root_002'),routing_protocol=protocol)
    observation=observed(protocol,0,.70,.008)
    calls=[];static=dict(bound=dict(system=SimpleNamespace(contact_ids=('B',))),numerical_reduction=dict(G_S='G',independent_joule_gram='J'))
    descriptor={'fresh':'descriptor'};context=object() if reuse_basis else None
    def replay(*args,**kwargs):
        assert kwargs.get('basis_context') is context
        calls.append('basis');return dict(basis_replay=static,reduction='bound-reduction',descriptor=descriptor)
    def read(*args,**kwargs):
        calls.append('native');return dict(point=point,observation=observation)
    def field(replayed,voltages,*args,**kwargs):
        assert replayed is static and voltages is point['node_voltages_V']
        calls.append('fields');return fields
    def ac(scene,reduction,actual,freq,**kwargs):
        assert actual is point and freq==[58e9,59e9,60e9,61e9,62e9]
        calls.append('AC');return 'all18-control-deck',True
    monkeypatch.setattr(c,'prepare_trial_reduction',replay)
    monkeypatch.setattr(r,'validate_routing_bias_source',lambda *a,**k:None)
    monkeypatch.setattr(c,'compile_routing_interface',lambda *a,**k:{})
    monkeypatch.setattr(dc,'bind_reduction',lambda *a,**k:'bound-reduction')
    monkeypatch.setattr(c,'read_trial_observation',read)
    monkeypatch.setattr(dc,'validate_native_point',lambda *a,**k:calls.append('strict-native'))
    monkeypatch.setattr(fields_module,'observe_current_fields',field)
    monkeypatch.setattr(native60,'compile_deck',ac)
    result=c.freeze_bias_for_ac(root,{},[dict(trial=trial,run_directory='/original',solver_receipt=None)],
        {},{}, {},'/fresh-basis',completion_path='/clean-completion',memory_budget_bytes=1024,checkpoint=lambda:None,
        include_context=include_context,basis_context=context)
    assert calls==['basis','native','strict-native','fields']+(['AC'] if prepared else [])
    assert result['accepted_bias'] is prepared and result['conditional_AC_deck_prepared'] is prepared
    assert (result['AC_deck'] is not None) is prepared
    assert result['source_columns']==18 and not result['physical_qualification']
    assert not result['native_evidence_verified'] and not result['aggregate_issued_run_budget_verified']
    assert ('prepared_context' in result) is include_context
    if include_context:
        assert result['prepared_context']['descriptor'] is descriptor
        assert result['prepared_context']['reduction']=='bound-reduction'
