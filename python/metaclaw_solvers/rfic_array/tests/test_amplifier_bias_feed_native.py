"""Synthetic source/recognition contracts; never a native execution receipt."""
from copy import deepcopy
from pathlib import Path
import pytest
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_array import amplifier_bias_feed as subject
from metaclaw_solvers.rfic_array.tests.test_amplifier_two_stage_routes import native_fixture


def record(stage=None):
    return dict(schema=subject.SCHEMA,version=subject.NATIVE_VERSION,artifact_id='synthetic_bias',
        source_root='synthetic_original',source_readback_root='synthetic_readback',pdk_source='synthetic_pdk',
        source_binding={'project_id':'synthetic_project'},source_options=dict(diameters_um=[None,None],gap_um=5.,allow_rotate=True),
        parent_source=None,omitted_marker_stage=stage,expected_recognized_device_count=12 if stage is None else 11,
        marker_authority={'layer':[27,0]},primitives=[dict(id=i,recipe=dict(width_um=2.,spacing_um=2.1,diameter_um=15.48,turns=1)) for i in subject.IDS],
        physical_candidate_fit=True,physical_qualified=False,rf_qualified=False,adopted=False,body_access_qualified=False,
        supply_interfaces_connected=False,collector_interfaces_connected=False)


def native(stage=None):
    baseline,_,_=native_fixture();current=deepcopy(baseline);r=record(stage)
    for number,identity in enumerate(subject.IDS,1):
        if number==stage:continue
        device=dict(id='new'+str(number),family='inductor',parameters=[dict(name=k,value=v,unit=u) for k,v,u in
            [('w',2.,'um'),('s',2.1,'um'),('d',15.48,'um'),('nr_r',1.,'1')]],
            terminals=[dict(role=role,net_id=f'new{number}_{role}') for role in subject.base.reader.ALL_ROLES['inductor']])
        current['saved_inventory']['devices'].append(device)
        current['assessment']['occurrence_matches'].append(dict(source_occurrence_id=identity,native_device_ids=[device['id']]))
        for pin,role in [('LA','inductor_1'),('LB','inductor_2')]:
            current['pin_observations']['pa_ch_00.'+identity+'.'+pin]=dict(full_pin_net_ids=[f'new{number}_{role}'])
    return baseline,current,r


@pytest.mark.parametrize('stage',[None,1,2])
def test_exact_positive_and_each_recognition_control_preserve_original_partitions(stage):
    baseline,current,r=native(stage);before=deepcopy((baseline,current,r))
    value=subject.assess_native(baseline,current,r)
    assert value['expected_recognition_observed'],value['diagnostics']
    assert value['device_count']==(12 if stage is None else 11)
    assert [row['stage'] for row in value['interfaces']]==[s for s in (1,2) if s!=stage]
    assert value['supplies_connected'] is value['collectors_connected'] is value['body_access_qualified'] is False
    assert value['extracted_spiral_impedance'] is None and (baseline,current,r)==before


@pytest.mark.parametrize('change',['dimension','family','missing','duplicate','unknown_pin','partial_pin','shorted_ends','other_coil','old_body','unknown_layer','bool_stage','promote','wrong_control'])
def test_recognition_and_interface_mutations_fail_closed(change):
    baseline,current,r=native();device=current['saved_inventory']['devices'][-1]
    if change=='dimension':device['parameters'][0]['value']+=.005
    elif change=='family':device['family']='ideal_inductor'
    elif change=='missing':current['saved_inventory']['devices'].pop()
    elif change=='duplicate':current['saved_inventory']['devices'].append(deepcopy(device))
    elif change=='unknown_pin':current['pin_observations']['invented']={'full_pin_net_ids':['n']}
    elif change=='partial_pin':current['pin_observations']['pa_ch_00.LS2_L8.LA']['full_pin_net_ids']=[]
    elif change in ('shorted_ends','other_coil'):
        net='new2_inductor_2' if change=='shorted_ends' else 'new1_inductor_1'
        device['terminals'][0]['net_id']=net
        current['pin_observations']['pa_ch_00.LS2_L8.LA']['full_pin_net_ids']=[net]
    elif change=='old_body':current['saved_inventory']['devices'][0]['terminals'][-1]['net_id']='n1_S'
    elif change=='unknown_layer':current['unavailable_conductor_symbols']=['ind_pin']
    elif change=='bool_stage':r['omitted_marker_stage']=True
    elif change=='promote':r['physical_qualified']=True
    else:r['omitted_marker_stage']=1;r['expected_recognized_device_count']=11
    assert not subject.assess_native(baseline,current,r)['expected_recognition_observed']


def test_marker_control_changes_only_the_selected_recognition_layer():
    import pya
    layout=pya.Layout();top=layout.create_cell('synthetic');before={}
    for number,identity in enumerate(subject.IDS):
        cell=layout.create_cell(identity)
        for layer in [(27,0),(27,2),(134,0),(46,21)]:cell.shapes(layout.layer(*layer)).insert(pya.Box(0,0,100,100))
        cell.shapes(layout.layer(27,25)).insert(pya.Text('LA',pya.Trans(0,0)))
        top.insert(pya.CellInstArray(cell.cell_index(),pya.Trans(number*300,0)))
        before[identity]=subject.base.source.exact._observed(layout,cell,pya.Trans())
    subject._marker_control(layout,record(1))
    for identity in subject.IDS:
        old=before[identity];now=subject.base.source.exact._observed(layout,layout.cell(identity),pya.Trans())
        if identity==subject.IDS[0]:
            assert layout.cell(identity).shapes(layout.layer(27,0)).is_empty()
            # Exact comparison of every remaining mask/text, independently of
            # the control's disappearance count.
            expected_masks={k:v for k,v in old[0].items() if k!=(27,0)}
            subject.base.source.exact._equal((expected_masks,old[1]),now)
        else:subject.base.source.exact._equal(old,now)


@pytest.mark.parametrize('mutation',['mask','hole','text','transform','extra_cell'])
def test_exact_parent_gds_comparison_rejects_finite_source_changes(tmp_path,mutation):
    import pya
    expected=pya.Layout();expected.dbu=.005;top=expected.create_cell('TEST');cell=expected.create_cell('primitive')
    region=pya.Region(pya.Box(0,0,100,100))-pya.Region(pya.Box(20,20,40,40))
    cell.shapes(expected.layer(134,0)).insert(region);cell.shapes(expected.layer(27,25)).insert(pya.Text('LA',pya.Trans(0,0)))
    top.insert(pya.CellInstArray(cell.cell_index(),pya.Trans(100,200)));path=tmp_path/'source.gds';top.write(str(path))
    subject._compare_top(expected,top,path)
    changed=pya.Layout();changed.read(str(path));c=changed.cell('primitive');t=changed.cell('TEST')
    if mutation=='mask':c.shapes(changed.layer(134,0)).insert(pya.Box(200,200,201,201))
    elif mutation=='hole':c.shapes(changed.layer(134,0)).insert(pya.Box(20,20,40,40))
    elif mutation=='text':c.shapes(changed.layer(27,25)).insert(pya.Text('wrong',pya.Trans(1,1)))
    elif mutation=='transform':next(t.each_inst()).trans=pya.Trans(101,200)
    else:
        extra=changed.create_cell('extra');extra.shapes(changed.layer(134,0)).insert(pya.Box(0,0,1,1));t.insert(pya.CellInstArray(extra.cell_index(),pya.Trans()))
    t.write(str(path))
    with pytest.raises(ValueError):subject._compare_top(expected,top,path)


@pytest.mark.parametrize('field',['source_binding','parent_source','artifact_id','physical_qualified'])
def test_verification_recomputes_record_before_native_preparation(tmp_path,monkeypatch,field):
    expected=record();written=deepcopy(expected)
    if field=='source_binding':written[field]={'project_id':'other'}
    elif field=='parent_source':written[field]={'kind':'base_route','root':'other','record':{}}
    elif field=='artifact_id':written[field]='other'
    else:written[field]=True
    yaml_io.write_yaml(tmp_path/'bias-feed.yaml',written)
    witness=subject.base.reader._Witness()
    monkeypatch.setattr(subject,'_inputs',lambda *a,**k:(expected,{}, {},witness,None,None,None))
    with pytest.raises(ValueError):subject.prepare_native(tmp_path,tmp_path/'request',profile={})
    assert not (tmp_path/'request').exists()


def test_legacy_records_are_not_inferred_as_native_ready():
    value=record();value['version']=subject.VERSION
    with pytest.raises(ValueError):subject._native_options(value)
    with pytest.raises(ValueError,match='MISSING_EXTRACTED_SPIRAL_IMPEDANCE'):subject.lower_circuit(record())


@pytest.mark.parametrize('field,value',[('allow_rotate',1),('gap_um',True),('gap_um',float('nan')),('diameters_um',[None]),('diameters_um',[None,float('inf')])])
def test_native_options_never_coerce_invalid_design_values(field,value):
    r=record();r['source_options'][field]=value
    with pytest.raises(ValueError):subject._native_options(r)


def parent_gate_fixture(tmp_path,monkeypatch):
    """Synthetic call-boundary records; no native or process tools invoked."""
    from metaclaw_solvers.rfic_array import amplifier_emitter_access as emitter,process_rule_check
    source=tmp_path/'positive';source.mkdir();readback=tmp_path/'readback';readback.mkdir()
    rule=tmp_path/'rule';rule.mkdir();(rule/'execution.yaml').write_text('synthetic',encoding='utf-8')
    deck=tmp_path/'deck';deck.mkdir();(deck/'source').write_text('synthetic',encoding='utf-8')
    for name in ('technology','versions'):(tmp_path/name).write_text('synthetic',encoding='utf-8')
    source_record=dict(source_binding={'project_id':'synthetic'},source_root='original',source_readback_root='original_readback',
        prior_base_route={'synthetic':True},artifact_id='synthetic_positive',plan={'open_stage':None})
    records={};summaries=[]
    for case,stage in [('positive',None),('gap_stage1',1),('gap_stage2',2)]:
        candidate=source if stage is None else tmp_path/case
        if stage is not None:candidate.mkdir()
        job=tmp_path/('native_'+case);job.mkdir()
        yaml_io.write_yaml(job/'extraction-plan.yaml',{'profile':{'synthetic':True}})
        src=deepcopy(source_record);src['plan']['open_stage']=stage;src['artifact_id']='synthetic_'+case
        binding={k:case+'_'+k for k in ('request_id','attempt_id','nonce','geometry_artifact_id')}
        observation=dict(native_root=str(job),source_root=str(candidate),request_binding=binding)
        summary=dict(expected_topology_observed=True,device_count=10)
        row=dict(source=src,observation=observation,summary=summary)
        records[str(job.resolve())]=deepcopy(row);yaml_io.write_yaml(readback/(case+'.yaml'),row)
        summaries.append(dict(case=case,**summary))
    selected=dict(raw_refs={'execution':str(rule/'execution.yaml')},rule_status='NO_VIOLATIONS_IN_SELECTED_SCOPE',violation_count=0)
    plan=dict(job_dir=str(rule),source_layout=str(source/'emitter-access.gds'),rule_set='main_core',scope='rfic_component',top_cell=subject.base.source.TOP,
        profile={'synthetic':True},source_deck=str(deck),source_technology=str(tmp_path/'technology'),source_versions=str(tmp_path/'versions'),
        source_binding=dict(source_record['source_binding'],artifact_id=source_record['artifact_id'],component_id='pa_ch_00'))
    yaml_io.write_yaml(rule/'process-rule-plan.yaml',plan);yaml_io.write_yaml(rule/'process-rule-result.yaml',selected)
    yaml_io.write_yaml(readback/'summary.yaml',dict(cases=summaries,selected_process=selected,physical_qualified=False,rf_qualified=False,adopted=False))
    monkeypatch.setattr(emitter,'inspect_native',lambda job,candidate:deepcopy(records[str(Path(job).resolve())]))
    monkeypatch.setattr(process_rule_check,'collect',lambda p:deepcopy(selected))
    return source,readback,source_record,records,selected,rule


def test_parent_gate_recomputes_all_three_cases_and_selected_rules(tmp_path,monkeypatch):
    source,readback,r,records,selected,rule=parent_gate_fixture(tmp_path,monkeypatch)
    subject._admit_emitter_parent(source,readback,r,subject.base.reader._Witness())


@pytest.mark.parametrize('change',['missing_control','changed_native','wrong_control','duplicate_attempt','wrong_parent','failed_topology','changed_rule','wrong_rule_source','failed_rule','promoted_summary'])
def test_parent_gate_rejects_stale_or_incomplete_native_dependencies(tmp_path,monkeypatch,change):
    source,readback,r,records,selected,rule=parent_gate_fixture(tmp_path,monkeypatch)
    if change=='missing_control':(readback/'gap_stage2.yaml').unlink()
    elif change=='changed_rule':selected['violation_count']=1
    elif change in ('wrong_rule_source','failed_rule'):
        if change=='wrong_rule_source':
            p=yaml_io.read_yaml(rule/'process-rule-plan.yaml');p['source_layout']=str(source/'other.gds');(rule/'process-rule-plan.yaml').unlink();yaml_io.write_yaml(rule/'process-rule-plan.yaml',p)
        else:
            selected['rule_status']='VIOLATIONS';(rule/'process-rule-result.yaml').unlink();yaml_io.write_yaml(rule/'process-rule-result.yaml',selected)
            s=yaml_io.read_yaml(readback/'summary.yaml');s['selected_process']=deepcopy(selected);(readback/'summary.yaml').unlink();yaml_io.write_yaml(readback/'summary.yaml',s)
    elif change=='promoted_summary':
        s=yaml_io.read_yaml(readback/'summary.yaml');s['physical_qualified']=True;(readback/'summary.yaml').unlink();yaml_io.write_yaml(readback/'summary.yaml',s)
    else:
        path=readback/'gap_stage2.yaml';row=yaml_io.read_yaml(path);key=row['observation']['native_root']
        if change=='changed_native':records[key]['summary']['device_count']=9
        else:
            if change=='wrong_control':row['source']['plan']['open_stage']=1
            elif change=='duplicate_attempt':row['observation']['request_binding']['attempt_id']='positive_attempt_id'
            elif change=='wrong_parent':row['source']['prior_base_route']={'changed':True}
            else:row['summary']['expected_topology_observed']=False
            records[key]=deepcopy(row);path.unlink();yaml_io.write_yaml(path,row)
    with pytest.raises((ValueError,FileNotFoundError)):
        subject._admit_emitter_parent(source,readback,r,subject.base.reader._Witness())
