"""Private70 assembly boundaries. No native dispatch and no qualification."""
from copy import deepcopy
from types import SimpleNamespace
from pathlib import Path
import json
import pytest
from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_array import phase_driver_parent as subject
from metaclaw_solvers.rfic_array import control_decoder as decoder


def circuit():
    return subject.wrapper('* Generated synthetic phase interface fixture\n.subckt pc_ch_00 RF_IN RF_OUT SEL SEL_N GND SUBSTRATE\n.ends\n',
        '.subckt METACLAW_DRIVER_CH00 SEL SEL_N VDD VSS OUT_SEL OUT_SEL_N\n.ends\n').encode('ascii')


def test_original8_and6_port_definitions_remain_exact_independent14():
    old=circuit();dec=decoder.circuit_text().encode('ascii');result=subject.decoder_wrapper(old,dec)
    assert result.startswith(old+b'\n'+dec)
    wrapper=result.split(('.subckt '+subject.DECODER_TOP+' ').encode())[1].decode()
    assert wrapper.splitlines()[0].split()==subject.DECODER_PORTS
    assert len(set(subject.DECODER_PORTS))==14
    assert wrapper.splitlines()[1]=='XEXISTING '+' '.join(subject.DECODER_PORTS[:8])+' '+subject.TOP
    assert wrapper.splitlines()[2]=='XDECODER '+' '.join(subject.DECODER_PORTS[8:])+' '+decoder.TOP
    # The first line is the already-checked port list, beginning with RF_IN.
    # Only statements inside the wrapper can introduce a global or element.
    assert not any(line.startswith(('.global','R','V')) for line in wrapper.splitlines()[1:])
    with pytest.raises(ValueError):subject.decoder_wrapper(old.replace(b'GND SUBSTRATE',b'GND GND'),dec)
    with pytest.raises(ValueError):subject.decoder_wrapper(old,dec.replace(b'VDD VSS',b'VDD VDD'))


def test_full_mask_search_can_use_real_hole_but_never_overlap_or_snap():
    pya=pytest.importorskip('pya')
    ring=pya.Region(pya.Box(0,0,10000,10000))-pya.Region(pya.Box(1000,1000,9000,9000))
    small=pya.Region(pya.Box(0,0,1000,1000));before=ring.dup();before.flatten()
    args=dict(reservation=[0,0,10,10],origin=[0,0],site=[.48,3.78],clearance=1.92)
    got=subject.place_decoder_geometry(ring,small,**args)
    placed=small.transformed(pya.Trans(*got['translation_dbu']))
    assert (placed&ring.sized(1920)).is_empty() and (ring^before).is_empty()
    assert all(v%p==0 for v,p in zip(got['translation_dbu'],[480,3780]))
    with pytest.raises(ValueError,match='NO_SOURCE_BOUNDED'):
        subject.place_decoder_geometry(pya.Region(pya.Box(0,0,10000,10000)),small,**args)
    with pytest.raises(ValueError):subject.place_decoder_geometry(ring,small,**dict(args,origin=[.0005,0]))
    with pytest.raises(InterruptedError):subject.place_decoder_geometry(ring,small,**args,cancelled=lambda:True)


def polygon(x):
    return dict(outer_dbu=[[x,0],[x+100,0],[x+100,100],[x,100]],holes_dbu=[])


def observation_fixture():
    reports=[];target=[];devices=[]
    for prefix,count,shift in [('p',56,0),('d',14,10000)]:
        source=[];rows=[]
        for index,role in enumerate('DGS'):
            rows.append(dict(native_layer_symbol='metal1_con',net_id=prefix+role,polygons=[polygon(index*200)]))
            target.append(dict(native_layer_symbol='metal1_con',net_id='new_'+prefix+role,polygons=[polygon(index*200+shift)]))
        for i in range(count):
            item=dict(id=prefix+str(i),family='sg13_lv_nmos',parameters=[dict(name='W',value=1.,unit='um')],
                terminals=[dict(role=role,net_id=prefix+role) for role in 'DGSB'])
            source.append(item);new=deepcopy(item);new['id']='new_'+item['id']
            for t in new['terminals']:t['net_id']='observed_shared_semiconductor' if t['role']=='B' else 'new_'+t['net_id']
            devices.append(new)
        reports.append(dict(saved_inventory=dict(dbu_um=.001,devices=source),native_regions=rows))
    reports[0]['assessment']=dict(landings=[dict(key=key,upper_support=dict(net_ids=[net])) for key,net in [('sel_a','pG'),('sel_n_a','pS')]])
    reports[1]['assessment']=dict(full_pin_native_support={'AND_SEL.X':['dG'],'AND_SEL_N.X':['dS'],
        'INV_BIT.A':['dD'],'AND_SEL.A':['dG'],'INV_BIT.VDD':['dD'],'INV_BIT.VSS':['dS']})
    record=dict(schema=subject.DECODER_SCHEMA,version=subject.DECODER_VERSION,ports=list(subject.DECODER_PORTS),expected_device_count=70,
        occurrences=[dict(component_id='current_parent',translation_um=[0.,0.]),dict(component_id='control_decoder_ch_00',translation_um=[10.,0.])],**subject._decoder_claims())
    return record,*reports,dict(dbu_um=.001,devices=devices),target


def test_70_graph_preserves_full_conductors_and_observes_body_without_metal_claim():
    pytest.importorskip('pya');args=observation_fixture();before=deepcopy(args)
    report=subject.assess_decoder_parent(*args)
    assert report['expected_unrouted_baseline_observed'] and report['device_count']==70
    assert report['primitive_correspondence']['nonbody_graph_and_parameters_preserved']
    assert report['primitive_correspondence']['body_terminals_in_graph_comparison'] is False
    assert all(r['relation']=='DISTINCT_SAVED_NATIVE_NETS' for r in report['unrouted_decoder_driver_relations'])
    assert report['projection_status']=='blocked_pending_separate_compound_contract'
    assert report['body_domain_qualified'] is report['physical_qualified'] is report['controller_connected'] is False
    assert args==before
    sources={cid:dict(devices=r['saved_inventory']['devices'],net_map={n:'new_'+n for n in (cid+'D',cid+'G',cid+'S')}) for cid,r in zip(('p','d'),args[1:3])}
    assert any(d['code']=='EXACT_56_DEVICE_POPULATION_REQUIRED' for d in subject._primitive_correspondence(sources,args[3])['diagnostics'])


@pytest.mark.parametrize('change',['missing','parameter','role','duplicate','conductor_hole','conductor_split','merge','pin','unavailable','unknown_layer'])
def test_actual_assessment_boundary_rejects_changed_complete_support(change):
    pytest.importorskip('pya');args=list(observation_fixture())
    assert subject.assess_decoder_parent(*args)['expected_unrouted_baseline_observed']
    record,parent,dec,saved,regions=args
    if change=='missing':saved['devices'].pop()
    if change=='parameter':saved['devices'][0]['parameters'][0]['value']=2.
    if change=='role':saved['devices'][0]['terminals'][0]['role']='UNKNOWN'
    if change=='duplicate':saved['devices'][0]['id']=saved['devices'][1]['id']
    if change=='conductor_hole':regions[0]['polygons'][0]['holes_dbu']=[[[20,20],[40,20],[40,40],[20,40]]]
    if change=='conductor_split':regions[0]['polygons'][0]['outer_dbu'][1][0]=50;regions[0]['polygons'][0]['outer_dbu'][2][0]=50
    if change=='merge':regions[1]['net_id']=regions[0]['net_id']
    if change=='pin':dec['assessment']['full_pin_native_support']['AND_SEL.X']=[]
    if change=='unknown_layer':regions[0]['native_layer_symbol']='unknown'
    if change=='unknown_layer':
        with pytest.raises(ValueError):subject.assess_decoder_parent(*args)
    else:
        report=subject.assess_decoder_parent(*args,unavailable=['explicit unavailable query'] if change=='unavailable' else [])
        assert report['expected_unrouted_baseline_observed'] is False and report['diagnostics']


def test_missing_actual_prerequisite_refuses_before_source_mutation(tmp_path):
    out=tmp_path/'candidate'
    with pytest.raises(ValueError,match='Exact current parent/decoder admission'):
        subject.assemble_decoder_parent(out,admission={},artifact_id='unadmitted70')
    assert not out.exists()


def geometry_fixture(tmp_path,monkeypatch):
    pya=pytest.importorskip('pya')
    old=tmp_path/'old';dec=tmp_path/'decoder';old.mkdir();dec.mkdir()
    for path,top_name,offset in [(old/'parent.gds',subject.TOP,6000),(dec/'decoder.gds',decoder.TOP,0)]:
        kl=pya.Layout();kl.dbu=.001;top=kl.create_cell(top_name);child=kl.create_cell('source_master')
        child.shapes(kl.layer(8,0)).insert(pya.Box(0,0,500,500))
        child.shapes(kl.layer(31,0)).insert(pya.Box(-50,-50,550,550))
        child.shapes(kl.layer(8,25)).insert(pya.Text('ACTUAL_PIN',pya.Trans(200,200)))
        top.insert(pya.CellInstArray(child.cell_index(),pya.Trans(offset,offset)));kl.write(str(path))
    (old/'intended-parent.cir').write_bytes(circuit())
    # Match the production writer's explicit LF bytes on Windows as well.
    (dec/'decoder.cir').write_bytes(decoder.circuit_text().encode('ascii'))
    (old/'project.json').write_text('{"immutable":"original"}')
    lef=tmp_path/'source.lef';lef.write_text('source-site-text')
    class Witness:
        def current(self):pass
    monkeypatch.setattr(decoder,'_placement_policy',lambda root,w:({},dict(whole_master_gap_um=1.92)))
    monkeypatch.setattr(decoder,'_views',lambda root:(root,{'lef':lef},{},Witness()))
    def site(text):
        assert text=='source-site-text';return [.48,3.78]
    monkeypatch.setattr(decoder,'_reviewed_site',site)
    monkeypatch.setattr(subject.process_repair,'gate_metal2_rules',lambda root:{'wide_clearance_um':.6})
    ctx=SimpleNamespace(source=old,decoder_source=dec,input_record={'top_cell':subject.TOP,'source_binding':{'design_revision_id':8}},
        decoder_record={'top_cell':decoder.TOP,'source_decoder_version':decoder.WELL_SPACING_VERSION},
        base=SimpleNamespace(batch=SimpleNamespace(admission=[dict(occurrences=[{'translation_um':[0.,0.]}],
            private_placement={'phase_reservation_local_um':[-1.,-1.,12.,12.]})])),
        pdk=tmp_path,pycell=tmp_path,decoder_witnesses=[],cancelled=None,admission={'synthetic':'test-only'},
        input_report={'request_binding':{'request_id':'old'}},decoder_report={'request_binding':{'request_id':'dec'}},check=lambda:None)
    out=tmp_path/'assembled';out.mkdir();kl,record,expected,wrapper=subject._decoder_geometry(ctx,'synthetic_parent70')
    kl.write(str(out/'parent.gds'))
    for name,data in [('intended-parent.cir',wrapper),('source-intended-parent.cir',circuit()),('source-decoder.cir',decoder.circuit_text().encode('ascii')),
        ('project.json',(old/'project.json').read_bytes())]:(out/name).write_bytes(data)
    return out,ctx,record,expected,wrapper


@pytest.mark.parametrize('change',[None,'mask','text','occurrence','hierarchy','circuit','project'])
def test_real_copy_reopen_preserves_masks_text_hierarchy_and_complete_source_bytes(tmp_path,monkeypatch,change):
    import gc
    pya=pytest.importorskip('pya');out,ctx,record,expected,wrapper=geometry_fixture(tmp_path,monkeypatch)
    gc.collect()  # Expected Region owners deliberately left _decoder_geometry.
    subject._decoder_exact_files(out,ctx,record,expected,wrapper)
    if change is None:return
    if change in ('circuit','project'):
        target=out/('source-decoder.cir' if change=='circuit' else 'project.json');target.write_bytes(target.read_bytes()+b'changed')
    else:
        kl=pya.Layout();kl.read(str(out/'parent.gds'));top=kl.cell(subject.DECODER_TOP)
        if change=='mask':top.shapes(kl.layer(8,0)).insert(pya.Box(11000,11000,11001,11001))
        if change=='text':top.shapes(kl.layer(8,25)).insert(pya.Text('CHANGED',pya.Trans()))
        if change=='occurrence':next(top.each_inst()).transform(pya.Trans(1,0))
        if change=='hierarchy':kl.create_cell('foreign_empty_master')
        kl.write(str(out/'parent.gds'))
    with pytest.raises(ValueError):subject._decoder_exact_files(out,ctx,record,expected,wrapper)


@pytest.mark.parametrize('change',['scope','source','binding','forged','nonpass'])
def test_actual_rule_recollection_and_complete_binding_required(tmp_path,monkeypatch,change):
    from metaclaw_solvers.rfic_array import process_rule_check
    source=tmp_path/'source';source.mkdir();(source/'decoder.gds').write_bytes(b'explicit synthetic GDS')
    record=dict(source_binding={'design_revision_id':8},artifact_id='decoder04',component_id='control_decoder_ch_00',top_cell=decoder.TOP)
    plan=dict(job_dir=str(tmp_path),source_layout=str(source/'decoder.gds'),top_cell=decoder.TOP,
        source_binding=dict(record['source_binding'],artifact_id=record['artifact_id'],component_id=record['component_id']),scope='rfic_component',rule_set='main_core')
    result=dict(execution_status='PROCESS_COMPLETED',rule_status='NO_VIOLATIONS_IN_SELECTED_SCOPE',violation_count=0)
    calls=[]
    monkeypatch.setattr(process_rule_check,'collect',lambda p:(calls.append(deepcopy(p)) or deepcopy(result)))
    yaml_io.write_yaml(tmp_path/'process-rule-plan.yaml',plan);yaml_io.write_yaml(tmp_path/'process-rule-result.yaml',result)
    subject._decoder_rules_result(tmp_path/'process-rule-result.yaml',record,source);assert len(calls)==1
    if change=='scope':plan['rule_set']='access_beol'
    if change=='source':plan['source_layout']=str(source/'different.gds');(source/'different.gds').write_bytes(b'other')
    if change=='binding':plan['source_binding']['design_revision_id']=9
    if change=='nonpass':result['violation_count']=1
    yaml_io.write_yaml(tmp_path/'process-rule-plan.yaml',plan,overwrite=True)
    if change=='forged':yaml_io.write_yaml(tmp_path/'process-rule-result.yaml',dict(result,forged=True),overwrite=True)
    with pytest.raises(ValueError):subject._decoder_rules_result(tmp_path/'process-rule-result.yaml',record,source)
