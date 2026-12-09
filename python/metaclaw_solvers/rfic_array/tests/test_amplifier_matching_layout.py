"""Current source replacement and eleven-device oracle, without native dispatch."""
from copy import deepcopy
from pathlib import Path
import json
import pytest
from metaclaw_solvers.rfic_array import amplifier_matching_layout as subject
from metaclaw_solvers.rfic_array.tests.test_amplifier_cap_match import graph_and_input
from metaclaw_solvers.rfic_array.tests.test_amplifier_two_stage import source


def request_fixture():
    seed,part=graph_and_input();original={'topology':subject.match.output.single.topology(source('baseline'),'baseline'),'source_binding':{'design_revision_id':'revision8'}}
    request=dict(schema=subject.match.SCHEMA,version=subject.match.VERSION,input_matching=part,output_block=seed['output_block'],topology=subject.match.topology(seed,part),source_binding=deepcopy(original['source_binding']))
    return original,request


def test_selected_circuit_changes_only_both_actual_cmims():
    original,request=request_fixture();old=deepcopy(original)
    assert subject.selected_change(original,request)==request['topology'] and original==old


@pytest.mark.parametrize('current',[False,True])
def test_explicit_matching_version_reconstructs_its_original_policy(tmp_path,monkeypatch,current):
    calls=[]
    def inputs(development,readback,selected,**options):
        finite=options.get('source_rule_spacing',False);calls.append(finite)
        row=dict(schema=subject.SCHEMA,version=subject.FINITE_COLLECTOR_VERSION if finite else subject.VERSION,
            source_root=str(development),source_readback_root=str(readback),selected_root=str(selected),
            pdk_source=str(options['pdk_source']),artifact_id=options['artifact_id'],route_root=options['route_root'],omit_via1=options['omit_via1'],
            plan={'version':subject.assembly.FINITE_COLLECTOR_VERSION if finite else subject.assembly.VERSION},
            topology={'leaves':[]},status='blocked')
        if finite:row['source_rule_spacing']=True
        return row,{}, {},subject.base.reader._Witness(),None
    monkeypatch.setattr(subject,'_inputs',inputs)
    args={'source_rule_spacing':True} if current else {}
    created=subject.build(tmp_path,tmp_path,tmp_path,tmp_path/'result',pdk_source=tmp_path,artifact_id='synthetic_policy',**args)
    assert subject.verify(tmp_path/'result')==created
    assert calls==[current,current]
    assert ('source_rule_spacing' in created) is current
    assert not (tmp_path/'result'/subject.GDS).exists()


@pytest.mark.parametrize('mutation',['unversioned_true','legacy_false_field','new_missing','new_false','new_int','old_plan','unknown_version'])
def test_matching_policy_cannot_upgrade_history_or_relabel_output_plan(mutation):
    row=dict(schema=subject.SCHEMA,version=subject.FINITE_COLLECTOR_VERSION,source_rule_spacing=True,
        plan={'version':subject.assembly.FINITE_COLLECTOR_VERSION})
    if mutation=='unversioned_true':row['version']=subject.VERSION
    elif mutation=='legacy_false_field':row.update(version=subject.VERSION,source_rule_spacing=False,plan={'version':subject.assembly.VERSION})
    elif mutation=='new_missing':row.pop('source_rule_spacing')
    elif mutation=='new_false':row['source_rule_spacing']=False
    elif mutation=='new_int':row['source_rule_spacing']=1
    elif mutation=='old_plan':row['plan']['version']=subject.assembly.VERSION
    else:row['version']='future_unreviewed'
    with pytest.raises(ValueError):subject._routing_options(row)


def test_invalid_matching_policy_rejected_before_source_admission(monkeypatch,tmp_path):
    def forbidden(*args):raise AssertionError('Invalid selector reached source replay')
    monkeypatch.setattr(subject,'_source',forbidden)
    with pytest.raises(ValueError,match='policy'):
        subject.build(tmp_path,tmp_path,tmp_path,tmp_path/'out',pdk_source=tmp_path,artifact_id='synthetic_policy',source_rule_spacing=1)
    assert not (tmp_path/'out').exists()


@pytest.mark.parametrize('current',[False,True])
def test_extraction_context_binds_exact_matching_version(monkeypatch,current):
    monkeypatch.setattr(subject.base.reader,'context',lambda original:{'parent_obligations':['retained']})
    row=dict(schema=subject.SCHEMA,version=subject.FINITE_COLLECTOR_VERSION if current else subject.VERSION,
        selected_request={'development_artifact_id':'synthetic_selected'},selected_execution_receipt={'ledger_receipt':{'id':'synthetic_execution'}},
        omit_via1=False,input_change={'actual_source':'synthetic'},topology={'leaves':[]},
        plan={'version':subject.assembly.FINITE_COLLECTOR_VERSION if current else subject.assembly.VERSION})
    if current:row['source_rule_spacing']=True
    context=subject._context(row,{})
    assert context['selected_matching']['version']==row['version']
    assert context['parent_obligations']==['retained']


@pytest.mark.parametrize('mutation',['old_schema','revision','third_stage','input_model','bias','old_input_card'])
def test_selected_graph_never_reuses_baseline_or_other_topology(mutation):
    original,request=request_fixture()
    if mutation=='old_schema':request['schema']=subject.match.output.SCHEMA
    elif mutation=='revision':request['source_binding']['design_revision_id']='other'
    elif mutation=='third_stage':request['topology']['leaves'].append(deepcopy(request['topology']['leaves'][0]))
    elif mutation=='input_model':request['input_matching']['model']='ideal_capacitor'
    elif mutation=='bias':request['topology']['leaves'][0]['card']+=' fabricated'
    else:
        row=next(r for r in request['topology']['leaves'] if r['id']==subject.CQ)
        row['source_tail']=['cap_cmim','w=5.1e-6','l=5.1e-6']
    with pytest.raises(ValueError):subject.selected_change(original,request)


def native_fixture(control):
    from metaclaw_solvers.rfic_array.tests.test_amplifier_output_assembly import native_fixture as eleven
    old,new,record=eleven(control)
    for report,width in ((old,5.1),(new,6.0)):
        report['assessment']['occurrence_matches'][4]['source_occurrence_id']=subject.CQ
        d=report['saved_inventory']['devices'][4];d.update(family='cap_cmim',parameters=[dict(name=k,value=v,unit=u) for k,v,u in [('w',width,'um'),('l',width,'um'),('m',1.,'1')]],
            terminals=[dict(role='mim_top',net_id='cq_plus'),dict(role='mim_btm',net_id='cq_minus')])
        for pin,net in [('PLUS','cq_plus'),('MINUS','cq_minus')]:report['pin_observations']['pa_ch_00.'+subject.CQ+'.'+pin]={'full_pin_net_ids':[net]}
    record.update(prior_routes=None,selected_request=dict(input_matching={'model_parameters':{'w':6e-6,'l':6e-6}},output_block={'model_parameters':{'w':8.1e-6,'l':8.1e-6}}))
    return old,new,record


@pytest.mark.parametrize('control',[False,True])
def test_new_cq_parameters_and_eleventh_device_require_current_full_partition(control):
    old,new,record=native_fixture(control);result=subject.assess_native(old,new,record)
    assert result['expected_topology_observed'] and result['device_count']==11
    assert result['collector_plus_same_saved_net'] is not control
    assert not result['physical_qualified'] and not result['rf_qualified']
    record['omit_via1']=not control
    assert not subject.assess_native(old,new,record)['expected_topology_observed']


@pytest.mark.parametrize('mutation',['old_cq','other_parameters','missing_new_cap','lost_cq_pin','cq_wrong_net','body','unknown','old_receipt'])
def test_historical_ten_device_or_changed_support_does_not_admit_current(mutation):
    old,new,record=native_fixture(False)
    if mutation=='old_cq':new['saved_inventory']['devices'][4]['parameters']=deepcopy(old['saved_inventory']['devices'][4]['parameters'])
    elif mutation=='other_parameters':new['saved_inventory']['devices'][2]['parameters'][0]['value']=2.
    elif mutation=='missing_new_cap':new['saved_inventory']['devices'].pop()
    elif mutation=='lost_cq_pin':new['pin_observations']['pa_ch_00.'+subject.CQ+'.PLUS']['full_pin_net_ids']=[]
    elif mutation=='cq_wrong_net':new['pin_observations']['pa_ch_00.'+subject.CQ+'.PLUS']['full_pin_net_ids']=['cq_minus']
    elif mutation=='body':new['saved_inventory']['devices'][1]['terminals'][-1]['net_id']='n0_rhigh_sub'
    elif mutation=='unknown':new['unavailable_conductor_symbols']=['metal5_con']
    else:new=old
    result=subject.assess_native(old,new,record)
    assert not result['expected_topology_observed'] and result['diagnostics']


def test_actual_input_replacement_preserves_other_nine_masks_and_occurrences(tmp_path):
    import pya
    from metaclaw_solvers.rfic_array.tests.test_amplifier_output_block import PDK,REPO
    root=Path((REPO/'tmp/rfic-codesign08/current-root.txt').read_text().strip())/'pa-two-stage-layout-01'
    original=json.loads((root/'physical.json').read_text());layout=pya.Layout();layout.read(str(root/'two-stage.gds'));top=layout.cell(subject.base.source.TOP)
    old=pya.Layout();old.read(str(root/'two-stage.gds'));prior=old.cell(subject.base.source.TOP)
    part=subject.match.input_recipe(PDK,50e-15);inp,cell,physical=subject.match._geometry(PDK,part)
    request=dict(input_matching=part,topology=deepcopy(original['topology']))
    row=next(r for r in request['topology']['leaves'] if r['id']==subject.CQ)
    row['source_tail']=['cap_cmim',*[f'{k}={v:.17g}' for k,v in part['model_parameters'].items()]]
    updated,shapes,delta=subject.replace_input(layout,top,original,inp,physical,request)
    assert delta['mask_geometry_changed'] and shapes
    assert updated['reservation_size_dbu']==original['reservation_size_dbu']
    scene=json.loads((root/'scene.json').read_text());new_scene=deepcopy(scene)
    new_scene['flattened_shapes']=[s for s in scene['flattened_shapes'] if s.get('instance_id')!='pa_ch_00.'+subject.CQ]+shapes
    foreign=deepcopy(shapes[0]);foreign.update(id='independent_foreign_obstacle',instance_id='pa_ch_00.foreign')
    new_scene['flattened_shapes'].append(foreign)
    issues=subject.screen_replacement(scene,new_scene,original,updated,subject.base.process_stack.manifest(PDK),rule=subject.assembly.rules(PDK))
    assert 'CQ_FOREIGN_SOURCE_MASK_OR_ROUTE_CLEARANCE' in issues
    for inst in prior.each_inst():
        name=old.cell(inst.cell_index).name;actual=next(i for i in top.each_inst() if layout.cell(i.cell_index).name==name)
        assert actual.cplx_trans==inst.cplx_trans
        if name!=subject.CQ:
            subject.base.source.exact._equal(subject.base.source.exact._observed(old,old.cell(inst.cell_index),pya.Trans()),subject.base.source.exact._observed(layout,layout.cell(actual.cell_index),pya.Trans()))
    path=tmp_path/'current.gds';layout.write(str(path));subject._compare(layout,path)
    bad=pya.Layout();bad.read(str(path));c=bad.cell('XS2_R1');b=c.bbox();c.shapes(bad.layer(8,0)).insert(pya.Box(b.right+10,b.top+10,b.right+12,b.top+12));bad.write(str(path))
    with pytest.raises(ValueError):subject._compare(layout,path)


def test_missing_actual_selected_execution_is_not_a_geometry_only_selection(tmp_path,monkeypatch):
    # Real preparation enters the native receipt parser; no fake receipt can be
    # manufactured from output_seed or a caller-provided selected success.
    from metaclaw_core import yaml_io
    selected=tmp_path/'selected';seed=selected/'output_seed/source_diagnostic';seed.mkdir(parents=True)
    executable=tmp_path/'native.exe';executable.write_bytes(b'independent fixture only')
    yaml_io.write_yaml(selected/'request.yaml',{'pdk_source':str(tmp_path)})
    yaml_io.write_yaml(seed/'request.yaml',{'snapshots':[],'command':[str(executable)]})
    calls=[];witness=subject.base.reader._Witness()
    monkeypatch.setattr(subject,'_source',lambda *a: ({},{},witness,tmp_path,None,[]))
    monkeypatch.setattr(subject.match.output,'_pcell_files',lambda *a: [])
    def receipt_required(root):
        calls.append(root)
        raise ValueError('actual selected execution receipt absent')
    monkeypatch.setattr(subject.match,'parse',receipt_required)
    with pytest.raises(ValueError,match='actual selected execution'):
        subject.build(tmp_path,tmp_path,selected,tmp_path/'new',pdk_source=tmp_path,artifact_id='new_selected')
    assert calls==[selected]
    assert not (tmp_path/'new').exists()
