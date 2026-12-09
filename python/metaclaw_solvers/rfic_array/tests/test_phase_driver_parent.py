"""Private placement and admission boundaries; no extraction or solver launch."""
from copy import deepcopy
from pathlib import Path
import json
import pytest
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_array import phase_driver_parent as subject


def test_source_west_strip_site_alignment_and_full_bounds():
    origin,bounds=subject.place_west(phase_bounds=[-35.,-12.,227.28,736.57],
        reservation=[-53.86,-37.715,246.14,762.285],driver_bounds=[-.24,-.22,4.56,4.17],
        site=[.48,3.78],clearance=.6,dbu=.001)
    assert origin==pytest.approx([-40.32,-34.02])
    assert bounds==pytest.approx([-40.56,-34.24,-35.76,-29.85])
    assert bounds[2]<-35.6 and bounds[0]>-53.86


@pytest.mark.parametrize('change',['no_space','invalid_site','offgrid'])
def test_no_fabricated_or_snapped_driver_placement(change):
    args=dict(phase_bounds=[-35.,-12.,227.28,736.57],reservation=[-53.86,-37.715,246.14,762.285],
        driver_bounds=[-.24,-.22,4.56,4.17],site=[.48,3.78],clearance=.6,dbu=.001)
    if change=='no_space':args['reservation'][0]=-36.
    if change=='invalid_site':args['site'][0]=0.
    if change=='offgrid':args['dbu']=.007
    with pytest.raises(ValueError):subject.place_west(**args)


def test_on_grid_origin_does_not_admit_off_grid_source_bounds_or_site():
    from decimal import Decimal
    # Retained284 failure: both proposed origin coordinates are multiples of
    # .007um, although the unchanged source and .48um placement site are not.
    assert all(Decimal(v)%Decimal('.007')==0 for v in ('-40.32','-34.02'))
    with pytest.raises(ValueError,match='Source bounds and placement site'):
        subject.place_west(phase_bounds=[-35.,-12.,227.28,736.57],
            reservation=[-53.86,-37.715,246.14,762.285],driver_bounds=[-.24,-.22,4.56,4.17],
            site=[.48,3.78],clearance=.6,dbu=.007)


@pytest.mark.parametrize('source_field',['phase_bounds','driver_bounds','site'])
def test_each_physical_placement_grid_input_is_exact(source_field):
    args=dict(phase_bounds=[-35.,-12.,227.28,736.57],reservation=[-53.86,-37.715,246.14,762.285],
        driver_bounds=[-.24,-.22,4.56,4.17],site=[.48,3.78],clearance=.6,dbu=.001)
    args[source_field][0]+=.0005
    with pytest.raises(ValueError,match='Source bounds and placement site'):subject.place_west(**args)


def test_parent_circuit_exposes_two_inputs_and_does_not_tie_body_or_return():
    phase='* Generated source\n.subckt pc_ch_00 RF_IN RF_OUT SEL SEL_N GND SUBSTRATE\n.ends\n'
    driver='.subckt METACLAW_DRIVER_CH00 SEL SEL_N VDD VSS OUT_SEL OUT_SEL_N\n.ends\n'
    result=subject.wrapper(phase,driver)
    assert 'XDRIVER CTRL_SEL CTRL_SEL_N VDD_DRIVER VSS_DRIVER SEL SEL_N METACLAW_DRIVER_CH00' in result
    assert 'XPHASE RF_IN RF_OUT SEL SEL_N GND SUBSTRATE pc_ch_00' in result
    assert 'VDD_DRIVER VSS_DRIVER GND SUBSTRATE' in result
    assert '\nR' not in result and '\nV' not in result and '.global' not in result
    with pytest.raises(ValueError):subject.wrapper(phase.replace('GND SUBSTRATE','GND GND'),driver)


def _rule_fixture(tmp_path,monkeypatch,observed):
    from metaclaw_solvers.rfic_array import process_rule_check
    layout=tmp_path/'driver.gds';layout.write_bytes(b'explicit synthetic source')
    binding=dict(observed['source_binding'],artifact_id=observed['artifact_id'],component_id='control_driver_ch_00')
    plan={'job_dir':str(tmp_path),'source_layout':str(layout),'top_cell':subject.driver.TOP,
          'source_binding':binding,'scope':'ch_00','rule_set':'main_core'}
    result={'source_binding':binding,'execution_status':'PROCESS_COMPLETED','rule_set':'main_core',
        'rule_status':'NO_VIOLATIONS_IN_SELECTED_SCOPE','violation_count':0}
    yaml_io.write_yaml(tmp_path/'process-rule-plan.yaml',plan)
    yaml_io.write_yaml(tmp_path/'process-rule-result.yaml',result)
    calls=[]
    def collect(actual):
        assert actual==plan;calls.append(deepcopy(actual));return deepcopy(result)
    monkeypatch.setattr(process_rule_check,'collect',collect)
    return layout,result,calls


@pytest.mark.parametrize('change',['artifact','revision','failed','violations','boolean_count','scope'])
def test_driver_main_core_admission_exact_source(tmp_path,monkeypatch,change):
    observed={'artifact_id':'driver03','source_binding':{'project_id':'p','design_id':'d','design_revision_id':'rev8','architecture':'monolithic_on_die'}}
    layout,native,calls=_rule_fixture(tmp_path,monkeypatch,observed)
    record=deepcopy(native);original=deepcopy(record);path=tmp_path/'process-rule-result.yaml'
    subject._driver_rule_gate(path,observed,source_layout=layout)
    assert len(calls)==1
    if change=='artifact':record['source_binding']['artifact_id']='other'
    if change=='revision':record['source_binding']['design_revision_id']='rev9'
    if change=='failed':record['execution_status']='FAILED'
    if change=='violations':record['violation_count']=1
    if change=='boolean_count':record['violation_count']=False
    if change=='scope':record['rule_set']='access_beol'
    yaml_io.write_yaml(path,record,overwrite=True)
    with pytest.raises(ValueError):subject._driver_rule_gate(path,observed,source_layout=layout)
    assert original['violation_count']==0


@pytest.mark.parametrize('change',['count','graph','issues','rail_assertion','negative','rail_connected','source_island','saved_island'])
def test_changed_native_driver_under_same_request_cannot_be_readmitted(tmp_path,monkeypatch,change):
    # Keep source/request identities unchanged while corrupting actual scope.
    observed={'artifact_id':'driver03','request_binding':{'request_id':'same_native_request'},
        'source_binding':{'project_id':'p','design_id':'d','design_revision_id':'rev8','architecture':'monolithic_on_die'},
        'assessment':{'observed_device_count':8,'occurrence_graphs_verified':True,'issues':[]},
        'rail_repair_assertion':{'assertion':'PASS','negative_control':False,'expected_connected':{'VDD':True,'VSS':True},
            'local_rail_conductivity_observed':True},
        'source_rail_geometry':[{'intended_net':n,'single_source_metal1_island_covers_both_pins':True} for n in ('VDD','VSS')],
        'saved_metal1_island_support':[{'intended_net':n,'single_island_covers_both_full_pins':True} for n in ('VDD','VSS')],
        'normalized_diagnostics':[{'code':'PARENT_CONTEXT_UNCLOSED'},{'code':'NATIVE_DOMAIN_IDENTITY_UNAVAILABLE'}],
        'physical_qualified':False}
    rule={'source_binding':dict(observed['source_binding'],artifact_id='driver03'),'execution_status':'PROCESS_COMPLETED',
        'rule_set':'main_core','rule_status':'NO_VIOLATIONS_IN_SELECTED_SCOPE','violation_count':0}
    path=tmp_path/'rules.yaml';yaml_io.write_yaml(path,rule)
    monkeypatch.setattr(subject.driver,'inspect_extraction',lambda _:deepcopy(observed))
    # This test isolates the native graph gates. Actual rule recollection and
    # exact plan/source binding have their own negative regressions below.
    monkeypatch.setattr(subject,'_driver_rule_gate',lambda *args,**kwargs:None)
    (tmp_path/'preparation.json').write_text(json.dumps({'driver_root':str(tmp_path)}))
    assert subject._admit_driver(tmp_path,path)['normalized_diagnostics']==observed['normalized_diagnostics']
    if change=='count':observed['assessment']['observed_device_count']=7
    if change=='graph':observed['assessment']['occurrence_graphs_verified']=False
    if change=='issues':observed['assessment']['issues']=[{'code':'NATIVE_PIN_SUPPORT_MISSING'}]
    if change=='rail_assertion':observed['rail_repair_assertion']['assertion']='FAIL'
    if change=='negative':observed['rail_repair_assertion']['negative_control']=True
    if change=='rail_connected':observed['rail_repair_assertion']['local_rail_conductivity_observed']=False
    if change=='source_island':observed['source_rail_geometry'][0]['single_source_metal1_island_covers_both_pins']=False
    if change=='saved_island':observed['saved_metal1_island_support'][0]['single_island_covers_both_full_pins']=False
    with pytest.raises(ValueError):subject._admit_driver(tmp_path,path)
    assert observed['request_binding']=={'request_id':'same_native_request'}


def test_actual_admitted_phase_and_driver_private_parent_roundtrip(tmp_path):
    pytest.importorskip('pya');repo=Path(__file__).resolve().parents[4]
    pointer=repo/'tmp/rfic-codesign08/current-root.txt'
    if not pointer.is_file():pytest.skip('Actual campaign source absent')
    root=Path(pointer.read_text().strip());read=root/'phase-sel-complement-readback-18c'
    rules=root/'process-phase-sel-complement-main_core-18c/process-rule-result.yaml'
    if not (read/'summary.yaml').is_file() or not rules.is_file():pytest.skip('Actual complete18c native/control/main_core admission pending')
    pdk=repo/'tmp/rfic-amplifier-20260921/sources/IHP-Open-PDK/ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib'
    report=subject.assemble(root/'phase-sel-complement-positive-18c',root/'control-driver-rails-native-positive-03',tmp_path/'parent',
        phase_readback=read,phase_rules=rules,driver_rules=root/'process-control-driver-rails-main_core-03/process-rule-result.yaml',
        pdk_source=pdk,artifact_id='private_parent_test')
    assert report['expected_native_device_count']==56 and report['added_routes']==[]
    assert report['body_relation']=='unobserved_in_shared_parent' and not report['parent_adopted']
    assert subject.verify(tmp_path/'parent',pdk_source=pdk)['artifact_id']=='private_parent_test'
    # Preserve the source and mutate only one new parent pixel: strict rejection.
    import pya
    kl=pya.Layout();kl.read(str(tmp_path/'parent/parent.gds'));kl.cell(subject.TOP).shapes(kl.layer(8,0)).insert(pya.Box(0,0,1,1))
    kl.write(str(tmp_path/'parent/parent.gds'))
    with pytest.raises(ValueError,match='polygons'):subject.verify(tmp_path/'parent',pdk_source=pdk)


def test_exact_parent_observation_polygon_conversion_preserves_hole_and_single_translation():
    shape={'outer_dbu':[[0,0],[20,0],[20,20],[0,20]],'holes_dbu':[[[4,4],[8,4],[8,8],[4,8]]]}
    before=deepcopy(shape)
    moved=subject._placed_polygon(shape,source_dbu=.005,parent_dbu=.001,translation=[-1.2,2.3])
    assert moved=={'outer_dbu':[[-1200,2300],[-1100,2300],[-1100,2400],[-1200,2400]],
                   'holes_dbu':[[[-1180,2320],[-1160,2320],[-1160,2340],[-1180,2340]]]}
    assert shape==before
    with pytest.raises(ValueError):subject._placed_polygon(shape,source_dbu=.0015,parent_dbu=.001,translation=[0,0])
    with pytest.raises(ValueError):subject._placed_polygon(shape,source_dbu=.005,parent_dbu=.001,translation=[0,.0005])


def test_full_conductor_correspondence_checks_holes_and_partition_without_labels():
    pytest.importorskip('pya')
    def polygon(x):return {'outer_dbu':[[x,0],[x+10,0],[x+10,10],[x,10]],'holes_dbu':[]}
    source=[{'native_layer_symbol':'metal1_con','net_id':'old.a','polygons':[polygon(0)]},
            {'native_layer_symbol':'metal2_con','net_id':'old.b','polygons':[polygon(20)]}]
    target=[{'native_layer_symbol':'metal1_con','net_id':'new.7','polygons':[polygon(0)]},
            {'native_layer_symbol':'metal2_con','net_id':'new.9','polygons':[polygon(20)]}]
    def run(rows):return subject._map_conductors(source,rows,source_dbu=.001,parent_dbu=.001,translation=[0,0])
    assert run(target)['net_map']=={'old.a':'new.7','old.b':'new.9'}
    merged=deepcopy(target);merged[1]['net_id']='new.7'
    assert not run(merged)['full_polygons_and_partition_preserved']
    holed=deepcopy(target);holed[0]['polygons'][0]['holes_dbu']=[[[2,2],[4,2],[4,4],[2,4]]]
    failed=run(holed)
    assert not failed['full_polygons_and_partition_preserved']
    assert failed['diagnostics'][0]['code']=='ORIGINAL_FINITE_CONDUCTOR_SUPPORT_UNAVAILABLE'
    unknown=deepcopy(source);unknown[0]['native_layer_symbol']='pwell'
    with pytest.raises(ValueError):subject._map_conductors(unknown,target,source_dbu=.001,parent_dbu=.001,translation=[0,0])


def _native_population():
    sources={};devices=[]
    for cid,count in [('phase',48),('driver',8)]:
        originals=[];mapping={}
        for i in range(count):
            row={'id':f'{cid}.old.{i}','family':'sg13_lv_nmos',
                'parameters':[{'name':'W','value':1.,'unit':'um'},{'name':'L','value':.13,'unit':'um'}],
                'terminals':[{'role':r,'net_id':f'{cid}.{i}.{r}'} for r in 'SGDB']}
            originals.append(row);new=deepcopy(row);new['id']=f'parent.{cid}.{i}'
            for t in new['terminals']:
                old=t['net_id'];t['net_id']='parent.'+old
                if t['role']!='B':mapping[old]=t['net_id']
            devices.append(new)
        sources[cid]={'devices':originals,'net_map':mapping}
    return sources,{'devices':devices}


def test_parent_primitive_graph_does_not_assume_ids_or_body_domain():
    sources,saved=_native_population()
    # Parent substrate context may change. Observe it without silently tying
    # semiconductor and hard-return roles or calling it body qualification.
    for d in saved['devices']:
        next(t for t in d['terminals'] if t['role']=='B')['net_id']='observed.shared.body'
    report=subject._primitive_correspondence(sources,saved)
    assert report['nonbody_graph_and_parameters_preserved']
    assert not report['body_terminals_in_graph_comparison']
    assert all(g['parent_devices'][0]['body_native_net']=='observed.shared.body' for g in report['groups'])
    assert all(g['individual_finger_identity_assigned'] is False for g in report['groups'])


@pytest.mark.parametrize('change',['parameter','terminal','lost','unmapped','duplicate'])
def test_parent_primitive_correspondence_rejects_actual_graph_or_inventory_mutation(change):
    sources,saved=_native_population()
    if change=='parameter':saved['devices'][0]['parameters'][0]['value']=2.
    if change=='terminal':saved['devices'][0]['terminals'][0]['net_id']=saved['devices'][1]['terminals'][0]['net_id']
    if change=='lost':saved['devices'].pop()
    if change=='unmapped':sources['phase']['net_map'].clear()
    if change=='duplicate':
        saved['devices'][1]['id']=saved['devices'][0]['id']
        with pytest.raises(ValueError,match='Duplicate'):subject._primitive_correspondence(sources,saved)
        return
    assert not subject._primitive_correspondence(sources,saved)['nonbody_graph_and_parameters_preserved']


def test_native_baseline_expectations_are_frozen_before_execution():
    assert subject.NATIVE_EXPECTATIONS['device_count']==56
    assert subject.NATIVE_EXPECTATIONS['driver_x_to_phase_selectors']=='distinct'
    assert subject.NATIVE_EXPECTATIONS['shared_body_relation']=='observe_without_presuming_same_or_distinct'
    assert not subject.NATIVE_EXPECTATIONS['external_ground_connected']
    assert subject._relation(None,None)=='NOT_ESTABLISHED'
    assert subject._relation('same','same')=='SAME_SAVED_NATIVE_NET'
    assert subject._relation('a','b')=='DISTINCT_SAVED_NATIVE_NETS'


def test_parent_native_reader_requires_completed_result_before_database_open(tmp_path,monkeypatch):
    # The public witness now rejects missing native inputs before source
    # analysis. The inner reader independently retains its driver-import gate.
    pytest.importorskip('pya')
    source=tmp_path/'parent';source.mkdir();job=tmp_path/'native';job.mkdir()
    yaml_io.write_yaml(source/'phase-driver-parent.yaml',{'driver_evidence':{'preparation':str(tmp_path/'driver')}})
    def forbidden(*args,**kwargs):raise AssertionError('Source/native analysis should not start')
    monkeypatch.setattr(subject,'_verify_context',forbidden)
    monkeypatch.setattr(subject.driver,'inspect_extraction',forbidden)
    with pytest.raises(FileNotFoundError,match='extraction-plan.yaml'):
        subject.inspect_native(job,source,pdk_source=tmp_path)
    with pytest.raises(ValueError,match='existing driver import'):
        subject._inspect_native_current(job,source,pdk_source=tmp_path)


def test_small_success_yaml_is_not_actual_selected_process_evidence(tmp_path):
    layout=tmp_path/'driver.gds';layout.write_bytes(b'not a native result')
    result=tmp_path/'process-rule-result.yaml'
    yaml_io.write_yaml(result,{'execution_status':'PROCESS_COMPLETED','violation_count':0})
    with pytest.raises((ValueError,FileNotFoundError)):
        subject._collect_rule_result(result,source_layout=layout,top_cell='T',source_binding={})


@pytest.mark.parametrize('change',['source','top','binding','scope','rule_set'])
def test_rule_plan_must_match_actual_requested_layout_before_recollection(tmp_path,monkeypatch,change):
    observed={'artifact_id':'driver03','source_binding':{'project_id':'p','design_id':'d','design_revision_id':'rev8','architecture':'monolithic_on_die'}}
    layout,_,calls=_rule_fixture(tmp_path,monkeypatch,observed)
    plan=yaml_io.read_yaml(tmp_path/'process-rule-plan.yaml')
    if change=='source':
        other=tmp_path/'other.gds';other.write_bytes(layout.read_bytes());plan['source_layout']=str(other)
    if change=='top':plan['top_cell']='Other'
    if change=='binding':plan['source_binding']['design_revision_id']='rev9'
    if change=='scope':plan['scope']='process_fixture'
    if change=='rule_set':plan['rule_set']='access_beol'
    yaml_io.write_yaml(tmp_path/'process-rule-plan.yaml',plan,overwrite=True)
    with pytest.raises(ValueError,match='current source'):
        subject._driver_rule_gate(tmp_path/'process-rule-result.yaml',observed,source_layout=layout)
    assert calls==[]


def test_exact_operation_witness_rejects_same_length_mutation(tmp_path):
    p=tmp_path/'source';p.write_bytes(b'abcd');witness=subject._witness([p])
    subject._current(witness);p.write_bytes(b'abce')
    with pytest.raises(ValueError,match='changed'):subject._current(witness)


def _matrix_fixture(tmp_path,monkeypatch):
    campaign=tmp_path;read=campaign/'phase-sel-complement-readback-18c';read.mkdir()
    oldread=campaign/'phase-sel-stem-readback-17';oldread.mkdir()
    (campaign/'process-phase-sel-complement-main_core-18c').mkdir()
    def write(path,value):path.write_text(json.dumps(value),encoding='utf-8')
    baseline={'request_binding':{'request_id':'old17'},'actual':'baseline',
        'phase':{'current_candidate_audit':{'elapsed_seconds':1.25}}}
    write(oldread/'positive-native-observation.json',baseline)
    expected=[('positive',None)]+[(f'missing-via1-{i}',{'kind':'via1','index':i}) for i in range(4)]
    expected += [(f'edge-open-{i}',{'kind':'edge','index':i}) for i in range(3)]
    cases=[];summaries=[];observations={};computed={};masters={};calls={'inspect':[],'assess':[]}
    for name,control in expected:
        source=campaign/f'phase-sel-complement-{name}-18c';source.mkdir()
        native=campaign/f'native-phase-sel-complement-{name}-18c';native.mkdir()
        record={'control':control,'source_observation_binding':baseline['request_binding'],
                'status':'generated_sel_complement_tree','plan':{'via2_endpoint_indices':[]}}
        master={'manifest':{subject.complement.KEY:record,'component_id':'pc_ch_00'},'scene':{'case':name}}
        masters[name]=master;write(source/'process-geometry.json',{'masters':{'master':master}})
        write(source/'project.json',{'design':'actual'});(source/'pc_ch_00.sp').write_text('same unchanged circuit')
        observation={'request_binding':{'request_id':'request_'+name,'geometry_artifact_id':'artifact_'+name},'case':name,
            'phase':{'current_candidate_audit':{'elapsed_seconds':1.25}}}
        observations[name]=observation;write(read/(name+'-native-observation.json'),observation)
        result={'control':control,'request_binding':observation['request_binding'],'expected_topology_observed':True,'device_count':48}
        computed[name]=deepcopy(result);yaml_io.write_yaml(read/(name+'-summary.yaml'),result)
        summaries.append({'case':name,**result})
        case={'case':name,'control':control,'source':str(source),'native':str(native),'dispatch':False}
        if name=='positive':case['main_core']=str(campaign/'process-phase-sel-complement-main_core-18c')
        cases.append(case)
    matrix={'cases':cases};retained={'cases':summaries,'physical_qualified':False,'external_ground_connected':False}
    yaml_io.write_yaml(campaign/'phase-sel-complement-cases-18c.yaml',matrix)
    yaml_io.write_yaml(read/'summary.yaml',retained)
    def inspect(native,source,*,pdk_source):
        calls['inspect'].append(str(native))
        if Path(native).name=='native-phase-sel-stem-positive-17':return deepcopy(baseline)
        name=Path(native).name.removeprefix('native-phase-sel-complement-').removesuffix('-18c')
        return deepcopy(observations[name])
    def assess(observed,manifest,scene,*,baseline_observation,pdk_source):
        assert baseline_observation==baseline;calls['assess'].append(scene['case']);return deepcopy(computed[scene['case']])
    monkeypatch.setattr(subject.physical_rf_access,'inspect',inspect)
    monkeypatch.setattr(subject.complement,'assess',assess)
    # Isolate orchestration/admission; actual source/native byte witness has a
    # separate same-length-mutation regression and the real-parent test.
    monkeypatch.setattr(subject,'_case_witness',lambda *args:{})
    row={'root':campaign/'phase-sel-complement-positive-18c','master':masters['positive'],'project':{'design':'actual'}}
    return row,read,cases,computed,observations,calls,masters


def test_every_positive_and_control_is_replayed_and_reassessed_once(tmp_path,monkeypatch):
    row,read,cases,_,_,calls,_=_matrix_fixture(tmp_path,monkeypatch)
    result=subject._replay_phase_matrix(row,read,tmp_path)
    assert len(result)==8 and len(calls['inspect'])==9
    assert calls['assess']==[case['case'] for case in cases]


@pytest.mark.parametrize('change',['positive_flag','negative_flag','control_source','native_path','retained_native','baseline','duplicate_request'])
def test_forged_complement_summaries_or_case_bindings_never_admit_parent(tmp_path,monkeypatch,change):
    row,read,cases,computed,observations,calls,masters=_matrix_fixture(tmp_path,monkeypatch)
    if change=='positive_flag':computed['positive']['expected_topology_observed']=False
    if change=='negative_flag':computed['missing-via1-3']['expected_topology_observed']=False
    if change=='control_source':
        master=masters['missing-via1-0'];master['manifest'][subject.complement.KEY]['control']={'kind':'via1','index':1}
        (tmp_path/'phase-sel-complement-missing-via1-0-18c/process-geometry.json').write_text(json.dumps({'masters':{'master':master}}))
    if change=='native_path':
        cases[1]['native']=cases[0]['native']
        yaml_io.write_yaml(tmp_path/'phase-sel-complement-cases-18c.yaml',{'cases':cases},overwrite=True)
    if change=='retained_native':(read/'missing-via1-0-native-observation.json').write_text(json.dumps({'forged':True}))
    if change=='baseline':(tmp_path/'phase-sel-stem-readback-17/positive-native-observation.json').write_text(json.dumps({'forged':True}))
    if change=='duplicate_request':
        observations['missing-via1-0']['request_binding']['request_id']=observations['positive']['request_binding']['request_id']
        (read/'missing-via1-0-native-observation.json').write_text(json.dumps(observations['missing-via1-0']))
    with pytest.raises(ValueError):subject._replay_phase_matrix(row,read,tmp_path)


def _timed_observation():
    return {'request_binding':{'request_id':'same'},'native_regions':[{'polygons':[{'outer_dbu':[[0,0],[4,0],[4,4]]}]}],
        'phase':{'current_candidate_audit':{'elapsed_seconds':1.25,'summary':{'open_count':2}},
            'observation':{'saved_inventory':{'devices':[{'id':'actual.d1','parameters':[{'name':'W','value':1}]}]}}}}


def test_replay_comparison_changes_only_declared_runtime_and_preserves_records():
    old=_timed_observation();fresh=deepcopy(old);fresh['phase']['current_candidate_audit']['elapsed_seconds']=7.5
    before=deepcopy(old);after=deepcopy(fresh)
    assert subject._same_native_observation(old,fresh)
    assert old==before and fresh==after


@pytest.mark.parametrize('bad',['missing',None,True,-1,float('nan'),float('inf'),-float('inf')])
@pytest.mark.parametrize('side',['old','fresh'])
def test_replay_timing_exception_requires_valid_typed_measurement(bad,side):
    old=_timed_observation();fresh=deepcopy(old);target=old if side=='old' else fresh
    if bad=='missing':del target['phase']['current_candidate_audit']['elapsed_seconds']
    else:target['phase']['current_candidate_audit']['elapsed_seconds']=bad
    with pytest.raises(ValueError,match='audit timing'):subject._same_native_observation(old,fresh)


@pytest.mark.parametrize('change',['region','device','parameter','audit_summary','binding','unknown','other_elapsed'])
def test_replay_semantic_changes_are_not_hidden_by_timing_exception(change):
    old=_timed_observation();fresh=deepcopy(old);fresh['phase']['current_candidate_audit']['elapsed_seconds']=8.
    if change=='region':fresh['native_regions'][0]['polygons'][0]['outer_dbu'][0][0]=1
    if change=='device':fresh['phase']['observation']['saved_inventory']['devices'][0]['id']='other'
    if change=='parameter':fresh['phase']['observation']['saved_inventory']['devices'][0]['parameters'][0]['value']=2
    if change=='audit_summary':fresh['phase']['current_candidate_audit']['summary']['open_count']=0
    if change=='binding':fresh['request_binding']['request_id']='another'
    if change=='unknown':fresh['phase']['current_candidate_audit']['unknown_new_field']=True
    if change=='other_elapsed':fresh['elapsed_seconds']=8.
    assert not subject._same_native_observation(old,fresh)


@pytest.mark.parametrize('label,retained',[('baseline17','phase-sel-stem-readback-17'),('positive18c','phase-sel-complement-readback-18c')])
def test_actual298_retained_and_fresh_observation_semantics_without_native_reexecution(label,retained):
    repo=Path(__file__).resolve().parents[4];pointer=repo/'tmp/rfic-codesign08/current-root.txt'
    if not pointer.is_file():pytest.skip('Actual campaign source absent')
    root=Path(pointer.read_text().strip());fresh_path=root/'parent-native-observation-diagnosis-01'/(label+'-fresh-native-observation.json')
    if not fresh_path.is_file():pytest.skip('Actual298 diagnostic absent')
    original_path=root/retained/'positive-native-observation.json'
    original_bytes=original_path.read_bytes();fresh_bytes=fresh_path.read_bytes()
    old=json.loads(original_bytes);fresh=json.loads(fresh_bytes)
    assert old['phase']['current_candidate_audit']['elapsed_seconds']!=fresh['phase']['current_candidate_audit']['elapsed_seconds']
    assert subject._same_native_observation(old,fresh)
    assert original_path.read_bytes()==original_bytes and fresh_path.read_bytes()==fresh_bytes
