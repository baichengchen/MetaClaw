"""Source roster and owned-session orchestration tests without native solving."""
from copy import deepcopy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from simulation.adapters.hfss_construction import antenna_transitions as transitions
from simulation.simir.antenna_scene import build_antenna_scene
from metaclaw_core.antenna_coupon_contract import coupon_scene


def document():
    candidate={'id':'coupon','conductor_ids':[]}
    scenes=[coupon_scene(arm_length_mm=value) for value in (.95,1.05)]
    request={'scene':coupon_scene(),'candidate':candidate,
        'hfss_numerics':{'conductor_model':'volume','execution_policy':'isolated_readonly_dso_v1'},
        'hfss_transitions':[{'id':'case-'+str(i),'scene':scene,'candidate':candidate} for i,scene in enumerate(scenes)]}
    return build_antenna_scene(request,created_at='2026-10-09T12:30:00.000-07:00')['simir']


def test_ordered_roster_is_source_bound_and_preserves_common_numerics():
    doc=document(); rows=transitions.cases(doc)
    assert [row['id'] for row in rows]==['case-0','case-1']
    assert all(row['simir']['metadata']['canonical_design']['request']['scene']['frequencies_hz']==[60e9] for row in rows)
    bad=deepcopy(doc);bad['metadata']['antenna_fixed_geometry_transitions']['cases'].reverse()
    with pytest.raises(ValueError):transitions.cases(bad)


@pytest.mark.parametrize('fault',['material','frequency','source','port','candidate','nested','duplicate'])
def test_physical_or_roster_drift_cannot_hide_inside_geometry_transition(fault):
    request=deepcopy(document()['metadata']['canonical_design']['request'])
    case=request['hfss_transitions'][0]
    if fault=='material':case['scene']['materials'][0]['epsilon_r']+=.1
    if fault=='frequency':case['scene']['frequencies_hz']=[59e9]
    if fault=='source':case['scene']['excitations'][0]['amplitude_v']=2
    if fault=='port':case['scene']['ports'][0]['representation']='uniform_current_profile_v1'
    if fault=='candidate':case['candidate']={'id':'different','conductor_ids':[]}
    if fault=='nested':case['hfss_transitions']=[]
    if fault=='duplicate':request['hfss_transitions'][1]['id']=case['id']
    with pytest.raises(ValueError):build_antenna_scene(request,created_at='2026-10-09T12:30:00.000-07:00')


def fake_lifecycle(tmp_path,monkeypatch,*,wrong_owner=False,solve_failure=False,doc=None):
    from simulation.adapters.hfss_construction import workflow,material_assignment,mesh_operations,canonical_design
    doc=document() if doc is None else doc;state={'projects':['Primary'],'closed':[],'solves':[]}
    def close(name):
        assert name in state['projects'];state['projects'].remove(name);state['closed'].append(name)
    def reopen(path):
        name=Path(path).stem;state['projects'].append(name);return SimpleNamespace(GetName=lambda:name)
    desktop=SimpleNamespace(aedt_process_id=111,odesktop=SimpleNamespace(GetProjectList=lambda:list(state['projects']),
        CloseProject=close,OpenProject=reopen))
    primary=SimpleNamespace(desktop_class=SimpleNamespace(aedt_process_id=111,port=222),
        oproject=SimpleNamespace(GetName=lambda:'Primary'),save_project=lambda:True)
    class Modeler(dict):
        @property
        def object_names(self):return list(self)
    apps={}
    def factory(**kwargs):
        assert kwargs['new_desktop'] is False and kwargs['close_on_exit'] is False
        name=kwargs['project']
        if name not in state['projects']:state['projects'].append(name)
        if name in apps:return apps[name]
        mod=SimpleNamespace(GetExcitations=lambda:['P1:1','Lumped Port'],GetBoundaries=lambda:['open','Radiation'],
            GetSetups=lambda:['study_design'],GetSweeps=lambda name:['DesignSweep'])
        app=SimpleNamespace(desktop_class=SimpleNamespace(aedt_process_id=999 if wrong_owner else 111,port=222),
            modeler=Modeler(),oproject=SimpleNamespace(GetName=lambda:name),
            odesign=SimpleNamespace(GetModule=lambda name:mod),get_setup=lambda name:SimpleNamespace(name=name),
            save_project=lambda:True)
        apps[name]=app;return app
    def build(app,target,input_dir,path,backend):
        Path(path).write_text('owned native test project')
        mapping={node['id']:[node['id']] for node in target['nodes']}
        app.modeler.update({name:name for name in mapping})
        return {'accepted':True,'node_object_map':mapping,'literal_material_assignments':[]}
    monkeypatch.setattr(workflow,'build_one',build)
    monkeypatch.setattr(material_assignment,'verify_reopened_assignments',lambda *a:{'assignments':[]})
    monkeypatch.setattr(mesh_operations,'verify_reopened_mesh',lambda *a:{'operations':[]})
    monkeypatch.setattr(canonical_design,'reopen_mesh_record',lambda built:{'operations':[]})
    monkeypatch.setattr(transitions.antenna_ports,'verify',lambda *a,**kw:{'native':'port'})
    monkeypatch.setattr(transitions.antenna_power,'verify',lambda *a,**kw:{'source':{'native':'unit source'}})
    monkeypatch.setattr(transitions.antenna_rf,'verify_saved_sweep',lambda *a:{'frequencies_hz':[60e9]})
    def solve(app,setup,folder,**kwargs):
        state['solves'].append(kwargs)
        if solve_failure:raise RuntimeError('native test solve failure')
        p=folder/'isolated-native.prof';p.write_text('fresh matrix solve')
        return {'native_matrix_sizes':[100], 'native_phase_times':[{'phase':'Initial Meshing'}], 'profile_path':str(p)}
    monkeypatch.setattr(transitions.antenna_isolation,'solve',solve)
    def no_batch(*args,**kwargs):raise AssertionError('owned batch must not run without declared resources')
    monkeypatch.setattr(transitions.antenna_batch_solve,'run',no_batch)
    def stats(app,setup,path):path.write_text('native stats');return {'path':str(path)}
    monkeypatch.setattr(transitions.antenna_isolation,'mesh_statistics',stats)
    def export(app,target,setup,source,path,backend,**kwargs):
        path.write_text('native RF test export');raw=path.with_name('raw.csv');raw.write_text('native raw')
        powers=[]
        for name in ('radiation','copper','dielectric'):
            p=path.with_name(name+'.fld');p.write_text('native power');powers.append({'raw_path':str(p)})
        return {'power':{'native_integrals':powers},'native_observation_path':str(raw)}
    monkeypatch.setattr(transitions.antenna_rf,'export',export)
    backend=SimpleNamespace(require_windows_result_path_budget=lambda *a,**kw:None,
        write_json_create_once=lambda path,value:Path(path).write_text(json.dumps(value)),
        verify_node_geometry_readback=lambda *a:{'native':'geometry'},
        setup_evidence_policy_spec=lambda *a:{'valid':True},solver_error_message_snapshot=lambda *a:[],
        solver_message_delta=lambda *a:[],strict_convergence_evidence=lambda *a:{'accepted':False})
    return doc,state,desktop,primary,backend,factory


def test_each_case_has_new_project_fresh_solve_all_exports_and_owned_closure(tmp_path,monkeypatch):
    doc,state,desktop,primary,backend,factory=fake_lifecycle(tmp_path,monkeypatch)
    result=transitions.run(desktop,primary,doc,tmp_path,tmp_path,backend=backend,hfss_factory=factory)
    assert state['closed']==['Primary','Transition001','Transition001','Transition002','Transition002']
    assert state['projects']==[] and len(state['solves'])==2
    assert all(call['require_fresh_profile'] is True for call in state['solves'])
    assert [row['completed_analyze_calls_after'] for row in result['results']]==[2,3]
    assert all(row['status']=='completed' and row['scientifically_qualified'] is False for row in result['results'])
    assert all(row['solve_route']=='resident_isolated_analyze' and 'batch_resources' not in row
               and 'batch_reopen' not in row for row in result['results'])
    assert result['solve_route']=='resident_isolated_analyze' and result['batch_resources'] is None
    assert all(Path(path).is_file() for path in result['files'])
    assert len([path for path in result['files'] if path.endswith('.fld')])==6
    assert all(Path(path).name!='antenna-complex-rf.yaml' for path in result['files'])
    assert not any('owned-batch' in path for path in result['files'])


@pytest.mark.parametrize('fault',['wrong_owner','solve_failure'])
def test_failure_retains_case_record_and_cannot_claim_completed_fresh_solve(tmp_path,monkeypatch,fault):
    doc,state,desktop,primary,backend,factory=fake_lifecycle(tmp_path,monkeypatch,**{fault:True})
    with pytest.raises((ValueError,RuntimeError)):
        transitions.run(desktop,primary,doc,tmp_path,tmp_path,backend=backend,hfss_factory=factory)
    row=json.loads((tmp_path/'fixed-transition-001/transition-result.yaml').read_text())
    assert row['status']=='failed' and row['completed_analyze_calls_after']==1
    assert 'total_seconds' in row and row['scientifically_qualified'] is False
    assert row['solve_route']=='resident_isolated_analyze' and row['timing_scope'].startswith('resident new-project construction, save/reopen/readback, full mesh/solve')


def test_ignored_runtime_binding_leaves_resident_route_unchanged(tmp_path,monkeypatch):
    doc,state,desktop,primary,backend,factory=fake_lifecycle(tmp_path,monkeypatch)
    result=transitions.run(desktop,primary,doc,tmp_path,tmp_path,backend=backend,hfss_factory=factory,
        bound_runtime={'manifest_sha256':'existing-product-binding'},ownership={'process':{'process_id':111},'owned_processes':[]},protected=[])
    assert len(state['solves'])==2 and result['solve_route']=='resident_isolated_analyze'
    assert all(row['status']=='completed' for row in result['results'])


def patch_request():
    from metaclaw_core.patch_eng_v2_contract import build_scene,field_contract
    return {'scene':build_scene('D0'),'candidate':{'id':'D0','conductor_ids':[]},
        'hfss_numerics':{'execution_policy':'isolated_readonly_dso_v1','conductor_model':'volume',
            'copper_union':'face_connected_v1','geometry_transition_policy':'patch_eng_v2_copper_tiles_v1',
            'field_samples':field_contract('T1')['hfss_request']},
        'hfss_transitions':[{'id':n,'scene':build_scene(n),'candidate':{'id':n,'conductor_ids':[]}} for n in ('C01','C07')]}


@pytest.mark.parametrize('model',['volume','surface_impedance'])
def test_actual_remove_add_reuse_only_desktop_with_identical_output_scope(model):
    request=patch_request();request['hfss_numerics']['conductor_model']=model;before=deepcopy(request)
    doc=build_antenna_scene(request,created_at='2026-10-11T05:00:00.000+00:00')['simir']
    rows=transitions.cases(doc)
    assert request==before and [r['id'] for r in rows]==['C01','C07']
    assert [len(r['simir']['metadata']['canonical_design']['request']['scene']['conductors']) for r in rows]==[39,41]
    for row in rows:
        target=row['simir']['metadata']['canonical_design']['request']
        assert target['hfss_numerics']['field_samples']==request['hfss_numerics']['field_samples']


@pytest.mark.parametrize('fault',['substrate','material','feed','ground','source','port','boundary','field_policy','candidate','implicit','undeclared_tile','field_roster'])
def test_explicit_tile_edits_cannot_mutate_frozen_physics(fault):
    request=patch_request();case=request['hfss_transitions'][0];scene=case['scene']
    if fault=='substrate':scene['dielectrics'][0]['bounds_m'][1]+=.0001
    elif fault=='material':scene['materials'][0]['epsilon_r']+=.1
    elif fault in ('feed','ground'):next(c for c in scene['conductors'] if c['id']==fault)['bounds_m'][1]-=1e-6
    elif fault=='source':scene['excitations'][0]['amplitude_v']*=2
    elif fault=='port':scene['ports'][0]['reference_ohm']=75
    elif fault=='boundary':scene['boundary']['padding_m']*=2
    elif fault=='field_policy':request['hfss_numerics']['geometry_transition_policy']='arbitrary'
    elif fault=='candidate':case['candidate']['id']='unbound'
    elif fault=='undeclared_tile':scene['conductors'][-1]['bounds_m'][1]-=1e-6
    elif fault=='field_roster':request['hfss_numerics']['field_samples']['points_m'][0][0]+=1e-6
    else:request['hfss_numerics'].pop('geometry_transition_policy')
    with pytest.raises(ValueError):build_antenna_scene(request,created_at='2026-10-11T05:00:00.000+00:00')


T21_RF=[57e9+i*300e6 for i in range(21)]
T21_ANCHORS=[57e9,60e9,63e9]
T21_BOX={'id':'production','bounds_m':[-.004,.004,-.004,.004,-.0012,.0022],'samples_per_axis':[8]}
STAMP='2026-10-11T05:00:00.000+00:00'


def patch_request_t21():
    from metaclaw_core.patch_eng_v2_contract import build_scene,field_contract
    fc=field_contract('T21')
    return {'scene':build_scene('D0',workload='T21'),'candidate':{'id':'D0','conductor_ids':[]},
        'hfss_numerics':{'execution_policy':'isolated_readonly_dso_v1','conductor_model':'volume',
            'copper_union':'face_connected_v1','geometry_transition_policy':'patch_eng_v2_copper_tiles_v1',
            'field_samples':fc['hfss_request'],'power_frequencies_hz':list(fc['power_frequencies_hz']),
            'radiation_flux_box':deepcopy(T21_BOX)},
        'hfss_transitions':[{'id':n,'scene':build_scene(n,workload='T21'),'candidate':{'id':n,'conductor_ids':[]}} for n in ('C01','C07')]}


def validate_directly(request):
    """The production validator both the host lowering and the native worker call."""
    return transitions.validate_requests(request['scene'],request['candidate'],request['hfss_transitions'],request['hfss_numerics'])


def test_explicit_t21_patch_transitions_compile_with_exact_sweep_and_anchors():
    request=patch_request_t21();before=deepcopy(request)
    assert transitions.patch_workload(request['hfss_numerics'])[0]=='T21'
    assert transitions.patch_workload(patch_request()['hfss_numerics'])[0]=='T1'
    assert [r['id'] for r in validate_directly(request)]==['C01','C07'] and request==before
    doc=build_antenna_scene(request,created_at=STAMP)['simir']
    rows=transitions.cases(doc)
    assert request==before and [r['id'] for r in rows]==['C01','C07']
    assert doc['metadata']['canonical_design']['request']['scene']['frequencies_hz']==T21_RF and len(T21_RF)==21
    assert [len(r['simir']['metadata']['canonical_design']['request']['scene']['conductors']) for r in rows]==[39,41]
    for row in rows:
        target=row['simir']['metadata']['canonical_design']['request']
        assert target['scene']['frequencies_hz']==T21_RF
        assert target['hfss_numerics']['power_frequencies_hz']==T21_ANCHORS
        assert target['hfss_numerics']['field_samples']==request['hfss_numerics']['field_samples']
        assert target['hfss_numerics']['field_samples']['frequencies_hz']==T21_ANCHORS
        assert target['hfss_numerics']['field_samples']['output_contract_id'].endswith(':T21:three-planes-v1')
        assert target['hfss_numerics']['radiation_flux_box']==T21_BOX and 'hfss_transitions' not in target
        sweep=row['simir']['studies'][0]['sweeps'][0]
        assert [f['value'] for f in sweep['frequencies']]==T21_RF and sweep['save_fields'] is True
        assert row['simir']['studies'][0]['frequency']=={'value':60.,'unit':'GHz'}
    # The T1 default family is unchanged by the T21 capability.
    plain=build_antenna_scene(patch_request(),created_at=STAMP)['simir']
    assert all(r['simir']['metadata']['canonical_design']['request']['scene']['frequencies_hz']==[60e9] for r in transitions.cases(plain))


@pytest.mark.parametrize('fault',['mixed_t1_case','mixed_t21_case_in_t1','base_band','case_band','extra_point','dropped_point',
    'anchors_missing','anchors_changed','anchors_reordered','anchors_on_t1','field_anchor_changed','field_contract_relabelled',
    'foreign_contract_id','field_roster','substrate','material','feed','ground','source','port','boundary','undeclared_tile','candidate'])
def test_t21_patch_transitions_refuse_mixed_band_anchor_or_physical_drift(fault):
    from metaclaw_core.patch_eng_v2_contract import build_scene,field_contract
    request=patch_request_t21();numerics=request['hfss_numerics'];case=request['hfss_transitions'][0];scene=case['scene']
    if fault=='mixed_t1_case':case['scene']=build_scene('C01')
    elif fault=='mixed_t21_case_in_t1':request=patch_request();request['hfss_transitions'][0]['scene']=build_scene('C01',workload='T21')
    elif fault=='base_band':request['scene']['frequencies_hz'][3]+=1e6
    elif fault=='case_band':scene['frequencies_hz'][3]+=1e6
    elif fault=='extra_point':scene['frequencies_hz'].append(63.3e9);scene['targets'][0]['stop_hz']=63.3e9
    elif fault=='dropped_point':scene['frequencies_hz'].pop(5)
    elif fault=='anchors_missing':numerics.pop('power_frequencies_hz')
    elif fault=='anchors_changed':numerics['power_frequencies_hz']=[57e9,59.1e9,63e9]
    elif fault=='anchors_reordered':numerics['power_frequencies_hz']=[57e9,63e9,60e9]
    elif fault=='anchors_on_t1':request=patch_request();request['hfss_numerics']['power_frequencies_hz']=[60e9]
    elif fault=='field_anchor_changed':numerics['field_samples']['frequencies_hz']=[57e9,60e9]
    elif fault=='field_contract_relabelled':numerics['field_samples']=field_contract('T1')['hfss_request']
    elif fault=='foreign_contract_id':
        numerics['field_samples']['output_contract_id']=numerics['field_samples']['output_contract_id'].replace(':T21:',':T41:')
    elif fault=='field_roster':numerics['field_samples']['points_m'][0][0]+=1e-6
    elif fault=='substrate':scene['dielectrics'][0]['bounds_m'][1]+=.0001
    elif fault=='material':scene['materials'][0]['epsilon_r']+=.1
    elif fault in ('feed','ground'):next(c for c in scene['conductors'] if c['id']==fault)['bounds_m'][1]-=1e-6
    elif fault=='source':scene['excitations'][0]['amplitude_v']*=2
    elif fault=='port':scene['ports'][0]['reference_ohm']=75
    elif fault=='boundary':scene['boundary']['padding_m']*=2
    elif fault=='undeclared_tile':scene['conductors'][-1]['bounds_m'][1]-=1e-6
    else:case['candidate']['id']='unbound'
    with pytest.raises(ValueError):validate_directly(request)
    with pytest.raises(ValueError):build_antenna_scene(request,created_at=STAMP)


def test_compiled_t21_roster_cannot_be_relabelled_after_lowering():
    from metaclaw_core.patch_eng_v2_contract import build_scene,field_contract
    doc=build_antenna_scene(patch_request_t21(),created_at=STAMP)['simir']
    assert [r['id'] for r in transitions.cases(doc)]==['C01','C07']
    narrowed=deepcopy(doc);narrowed['metadata']['canonical_design']['request']['hfss_numerics']['power_frequencies_hz']=[57e9,60e9]
    with pytest.raises(ValueError):transitions.cases(narrowed)
    relabelled=deepcopy(doc);request=relabelled['metadata']['canonical_design']['request']
    request['hfss_numerics']['field_samples']=field_contract('T1')['hfss_request'];request['hfss_numerics'].pop('power_frequencies_hz')
    with pytest.raises(ValueError):transitions.cases(relabelled)
    swapped=deepcopy(doc)
    swapped['metadata']['antenna_fixed_geometry_transitions']['cases'][0]['simir']['metadata']['canonical_design']['request']['scene']=build_scene('C01')
    with pytest.raises(ValueError):transitions.cases(swapped)
    reordered=deepcopy(doc);reordered['metadata']['antenna_fixed_geometry_transitions']['cases'].reverse()
    with pytest.raises(ValueError):transitions.cases(reordered)


def test_t21_patch_sequence_runs_each_case_fresh_with_the_21_point_sweep_and_canonical_ack(tmp_path,monkeypatch):
    doc=build_antenna_scene(patch_request_t21(),created_at=STAMP)['simir']
    _,state,desktop,primary,backend,factory=fake_lifecycle(tmp_path,monkeypatch,doc=doc)
    sweeps=[]
    def saved_sweep(path,expected):
        assert Path(path).is_file();sweeps.append(list(expected));return {'frequencies_hz':list(expected)}
    monkeypatch.setattr(transitions.antenna_rf,'verify_saved_sweep',saved_sweep)
    exports=[]
    original_export=transitions.antenna_rf.export
    def export(app,target,setup,source,path,backend,**kwargs):
        request=target['metadata']['canonical_design']['request']
        exports.append((request['candidate']['id'],request['scene']['frequencies_hz'],request['hfss_numerics']['power_frequencies_hz']))
        return original_export(app,target,setup,source,path,backend,**kwargs)
    monkeypatch.setattr(transitions.antenna_rf,'export',export)
    events=[]
    class Sequence:
        def begin(self,index,request):
            events.append(('begin',index,request['candidate']['id'],len(request['scene']['frequencies_hz']),len(state['solves'])))
        def finish(self,index,*,transition,files):
            events.append(('finish',index,transition['case_id'],transition['status'],len(state['solves'])))
    result=transitions.run(desktop,primary,doc,tmp_path,tmp_path,backend=backend,hfss_factory=factory,canonical_sequence=Sequence())
    assert sweeps==[T21_RF,T21_RF] and len(state['solves'])==2
    assert all(call['require_fresh_profile'] is True for call in state['solves'])
    assert exports==[('C01',T21_RF,T21_ANCHORS),('C07',T21_RF,T21_ANCHORS)]
    assert [row['completed_analyze_calls_after'] for row in result['results']]==[2,3]
    assert [row['scene']['frequencies_hz'] for row in result['results']]==[T21_RF,T21_RF]
    assert all(row['status']=='completed' and row['solve_route']=='resident_isolated_analyze' for row in result['results'])
    assert all(row['reuse']=={'desktop':True,'mesh':False,'factorization':False,'basis':False,'saved_answer':False} for row in result['results'])
    # READY precedes each case's own fresh solve; every ACK follows that case's completed record.
    assert events==[('begin',1,'C01',21,0),('finish',1,'C01','completed',1),('begin',2,'C07',21,1),('finish',2,'C07','completed',2)]
    assert state['closed']==['Primary','Transition001','Transition001','Transition002','Transition002'] and state['projects']==[]


def batch_spec():return {'cores':8,'gpus':0,'ram_percent':60,'timeout_seconds':7200}


def test_declared_patch_transitions_admit_identical_batch_resources():
    from simulation.adapters.hfss_construction import antenna_batch_solve as batch
    request=patch_request();request['hfss_numerics']['batch_resources']=batch_spec();before=deepcopy(request)
    doc=build_antenna_scene(request,created_at='2026-10-11T05:00:00.000+00:00')['simir']
    assert request==before and batch.selected(doc)==batch_spec()
    rows=transitions.cases(doc)
    assert [r['id'] for r in rows]==['C01','C07']
    assert [batch.selected(r['simir']) for r in rows]==[batch_spec(),batch_spec()]
    assert all('hfss_transitions' not in r['simir']['metadata']['canonical_design']['request'] for r in rows)
    binding={'manifest_sha256':'existing-product-binding'};ownership={'process':{'process_id':111},'owned_processes':[]}
    assert transitions.batch_binding(doc,rows,bound_runtime=binding,ownership=ownership,protected=[])==batch_spec()
    for missing in ('bound_runtime','ownership','protected'):
        arguments=dict(bound_runtime=binding,ownership=ownership,protected=[]);arguments[missing]=None
        with pytest.raises(ValueError,match='exact owned runtime binding'):transitions.batch_binding(doc,rows,**arguments)
    drifted=deepcopy(rows);drifted[1]['simir']['metadata']['canonical_design']['request']['hfss_numerics']['batch_resources']['cores']=4
    with pytest.raises(ValueError,match='differ from the primary'):
        transitions.batch_binding(doc,drifted,bound_runtime=binding,ownership=ownership,protected=[])
    plain=build_antenna_scene(patch_request(),created_at='2026-10-11T05:00:00.000+00:00')['simir']
    assert transitions.batch_binding(plain,transitions.cases(plain),bound_runtime=None,ownership=None,protected=None) is None
    with pytest.raises(ValueError,match='cannot add batch resources'):
        transitions.batch_binding(plain,rows,bound_runtime=binding,ownership=ownership,protected=[])


def test_arbitrary_bounds_transitions_cannot_use_batch_resources():
    from simulation.adapters.hfss_construction import antenna_batch_solve as batch
    candidate={'id':'coupon','conductor_ids':[]}
    request={'scene':coupon_scene(),'candidate':candidate,
        'hfss_numerics':{'conductor_model':'volume','execution_policy':'isolated_readonly_dso_v1','batch_resources':batch_spec()},
        'hfss_transitions':[{'id':'case-0','scene':coupon_scene(arm_length_mm=.95),'candidate':candidate}]}
    with pytest.raises(ValueError,match='patch copper-roster family'):
        build_antenna_scene(request,created_at='2026-10-09T12:30:00.000-07:00')
    doc=document();doc['metadata']['canonical_design']['request']['hfss_numerics']['batch_resources']=batch_spec()
    with pytest.raises(ValueError,match='patch copper-roster family'):batch.selected(doc)
    with pytest.raises(ValueError):transitions.cases(doc)


@pytest.mark.parametrize('fault',['substrate','material','feed','ground','source','port','boundary','undeclared_tile',
    'field_roster','candidate','iteration_channel','retained_export','resident_fresh_repeats','trace_rank_diagnostic',
    'mesh_only_diagnostic','gpu','bounds_policy'])
def test_batch_transitions_reject_altered_physics_and_unsupported_modes(fault):
    request=patch_request();request['hfss_numerics']['batch_resources']=batch_spec()
    case=request['hfss_transitions'][0];scene=case['scene'];numerics=request['hfss_numerics']
    if fault=='substrate':scene['dielectrics'][0]['bounds_m'][1]+=.0001
    elif fault=='material':scene['materials'][0]['epsilon_r']+=.1
    elif fault in ('feed','ground'):next(c for c in scene['conductors'] if c['id']==fault)['bounds_m'][1]-=1e-6
    elif fault=='source':scene['excitations'][0]['amplitude_v']*=2
    elif fault=='port':scene['ports'][0]['reference_ohm']=75
    elif fault=='boundary':scene['boundary']['padding_m']*=2
    elif fault=='undeclared_tile':scene['conductors'][-1]['bounds_m'][1]-=1e-6
    elif fault=='field_roster':numerics['field_samples']['points_m'][0][0]+=1e-6
    elif fault=='candidate':case['candidate']['id']='unbound'
    elif fault=='iteration_channel':numerics['iteration_channel']={'schema':'metaclaw.antenna-iteration-channel/1'}
    elif fault=='retained_export':numerics['retained_export']={'action':'reopen_existing_solution_only','source_run_root':'D:/runs/prior'}
    elif fault=='resident_fresh_repeats':numerics['resident_fresh_repeats']=1
    elif fault=='trace_rank_diagnostic':numerics['trace_rank_diagnostic']={}
    elif fault=='mesh_only_diagnostic':numerics['mesh_only_diagnostic']={}
    elif fault=='gpu':numerics['batch_resources']['gpus']=1
    else:
        numerics.pop('geometry_transition_policy');numerics.pop('copper_union')
    with pytest.raises(ValueError):build_antenna_scene(request,created_at='2026-10-11T05:00:00.000+00:00')
