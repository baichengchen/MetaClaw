"""Private81 source boundaries; no native dispatch or qualification."""
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
from metaclaw_core import yaml_io

from metaclaw_solvers.rfic_array import channel_pa_source as adapter
from metaclaw_solvers.rfic_array import channel_pa_assembly as subject


def profiles():
    ep=subject.extraction_profile
    old=dict(profile_id='old_v2',family_semantics_policy=ep.INDUCTOR_FAMILY_POLICY,
        families=ep.families_for_policy(ep.INDUCTOR_FAMILY_POLICY),source_root='same/deck',
        executable='same/engine',expected_engine_version=ep.ENGINE_VERSION,
        executable_observation={'file_bytes':12,'version_probe_executed':False},entry='same.lvs',files=[],
        strict_options=deepcopy(ep.STRICT_OPTIONS),schema=ep.SCHEMA,layer_declaration_policy=ep.LEGACY_LAYER_POLICY,
        layer_declarations=[],mode_policy={'mode':'synthetic_unchanged'})
    new=deepcopy(old);new.update(profile_id='new_v3',family_semantics_policy=ep.CONTROL_FAMILY_POLICY,
        families=ep.families_for_policy(ep.CONTROL_FAMILY_POLICY),family_semantics_parent=dict(profile_id='old_v2',
        policy=ep.INDUCTOR_FAMILY_POLICY,record='parent-profile.yaml',native_qualification_inherited=False))
    return new,old,deepcopy(old)


def test_exact_additive_family_bridge_preserves_both_original_identities():
    new,old,retained=profiles();before=deepcopy((new,old,retained))
    result=subject._profile_bridge(new,old,retained)
    assert result['parent_profile_id']=='new_v3' and result['pa_profile_id']=='old_v2'
    assert result['new_native_profile_id']=='new_v3' and result['native_qualification_inherited'] is False
    assert (new,old,retained)==before


@pytest.mark.parametrize('change',['ancestor','same_id','parent_id','empty_id','typed_id','cut_source','executable','options','layer_semantics','mode','pa_roles','new_family','inherited'])
def test_profile_bridge_rejects_direct_ancestry_or_semantics_drift(change):
    new,old,retained=profiles();subject._profile_bridge(new,old,retained)
    if change=='ancestor':retained['profile_id']='foreign'
    elif change=='same_id':new['profile_id']=old['profile_id']
    elif change=='parent_id':new['family_semantics_parent']['profile_id']='foreign'
    elif change=='empty_id':new['profile_id']=''
    elif change=='typed_id':new['profile_id']=True
    elif change=='cut_source':new['files']=[{'path':'changed'}]
    elif change=='executable':new['executable']='other/engine'
    elif change=='options':new['strict_options']['implicit_nets']='SUBSTRATE'
    elif change=='layer_semantics':new['layer_declarations']=[{'symbol':'fake'}]
    elif change=='mode':new['mode_policy']['mode']='other'
    elif change=='pa_roles':new['families']['inductor']['raw_terminals'].reverse()
    elif change=='new_family':new['families']['unreviewed']={}
    else:new['family_semantics_parent']['native_qualification_inherited']=True
    with pytest.raises(ValueError):subject._profile_bridge(new,old,retained)


def encoded(layout):
    pya=pytest.importorskip('pya');options=pya.SaveLayoutOptions();options.format='GDS2'
    options.gds2_write_timestamps=False
    return layout.write_bytes(options)


def layouts():
    pya=pytest.importorskip('pya')
    old=pya.Layout();old.dbu=.001;top=old.create_cell('OLD70');part=old.create_cell('source_child')
    ring=pya.Polygon(pya.Box(0,0,1000,1000));ring.insert_hole(pya.Box(100,100,900,900))
    part.shapes(old.layer(8,0)).insert(ring);part.shapes(old.layer(8,25)).insert(pya.Text('KEEP_RF_LABEL',pya.Trans(150,150)))
    top.insert(pya.CellInstArray(part.cell_index(),pya.Trans(-4000,-2000),pya.Vector(2000,0),pya.Vector(0,2000),2,2))
    pa=pya.Layout();pa.dbu=.005;pt=pa.create_cell('PA11');child=pa.create_cell('pa_child')
    hole=pya.Polygon(pya.Box(0,0,200,200));hole.insert_hole(pya.Box(40,40,160,160))
    child.shapes(pa.layer(126,0)).insert(hole);child.shapes(pa.layer(126,2)).insert(pya.Text('ORIGINAL_PIN',pya.Trans(20,20)))
    pt.insert(pya.CellInstArray(child.cell_index(),pya.Trans(0,0)))
    return pya,old,top,pa,pt


def test_whole_hierarchy_integer_regrid_preserves_holes_arrays_text_and_sources():
    pya,old,ot,pa,pt=layouts();before=(encoded(old),encoded(pa))
    new,top,expected,records=subject._copy_sources(before[0],ot.name,before[1],pt.name,[10000,-10000])
    assert new.dbu==.001 and len(list(top.each_inst()))==2
    assert records[1]['dbu_conversion']['integer_coordinate_factor']==5
    subject.exact._equal(subject.exact._observed(new,top,pya.Trans()),expected)
    assert expected[1][(126,2,'ORIGINAL_PIN',10100,-9900)]==1
    assert any(p.holes() for p in expected[0][(126,0)].each())
    assert (encoded(old),encoded(pa))==before
    # Independent full shape and label mutations must fail the exact oracle.
    new.cell('private_pa').shapes(new.layer(126,0)).insert(pya.Box(100,100,900,900))
    with pytest.raises(ValueError):subject.exact._equal(subject.exact._observed(new,top,pya.Trans()),expected)


def test_wrong_source_grid_or_extra_top_is_rejected_without_snapping():
    pya,old,ot,pa,pt=layouts();subject._layout(encoded(pa),'PA11',.005)
    with pytest.raises(ValueError):subject._layout(encoded(pa),'PA11',.001)
    pa.create_cell('FOREIGN_TOP')
    with pytest.raises(ValueError):subject._layout(encoded(pa),'PA11',.005)


def test_exact_pa_placement_uses_all_masks_and_real_reservation():
    pya=pytest.importorskip('pya');pa={(126,0):pya.Region(pya.Box(100,100,900,900)),(31,9):pya.Region(pya.Box(0,0,1000,1000))}
    old={(8,0):pya.Region(pya.Box(-2000,-2000,-1000,-1000))}
    args=([5000,5000,6000,6000],[-5000,-5000,10000,10000])
    assert subject._placement(pa,old,*args)==[5000,5000]
    larger=deepcopy(pa);larger[(31,9)]=pya.Region(pya.Box(0,0,1005,1000))
    with pytest.raises(ValueError,match='RESERVATION'):subject._placement(larger,old,*args)
    overlap={(99,37):pya.Region(pya.Box(5000,5000,5100,5100))}
    with pytest.raises(ValueError,match='OVERLAPS'):subject._placement(pa,overlap,*args)
    with pytest.raises(ValueError,match='OUTSIDE_DIE'):subject._placement(pa,old,args[0],[-5000,-5000,5999,6000])


def test_canonical_reservation_is_recovered_from_actual_project_projection(monkeypatch):
    calls=[];project={'actual':'revision8'}
    monkeypatch.setattr(subject.rfdesign,'validate_project',lambda p:calls.append(('validate',p)))
    monkeypatch.setattr(subject.rfdesign,'generate_physical',lambda p:dict(shapes=[dict(kind='device_placeholder_footprint',
        component_id='pa_ch_00',bbox_m=[-.00389741,-.00467198,0,-.00359741,-.00452198,1e-6])],
        derived={'die_outline_m':[-.006,-.006,.006,.006]}))
    bounds,die=subject._reservation(project)
    assert bounds==[-3897410,-4671980,-3597410,-4521980] and die==[-6000000,-6000000,6000000,6000000]
    assert calls==[('validate',project)]


def route_fixture():
    pya=pytest.importorskip('pya')
    masks={};names={'Metal1':8,'Metal2':10,'Metal3':30,'Metal4':50,'Metal5':67,'TopMetal1':126}
    cut={'Via1':19,'Via2':29,'Via3':49,'Via4':66,'TopVia1':125,'TopVia2':133,'Cont':6,'Vmim':129}
    for name,layer in names.items():masks[name]=f'gds:{layer}:0';masks[name+'_filler']=f'gds:{layer}:22'
    masks.update({n:f'gds:{l}:0' for n,l in cut.items()})
    rule=dict(grid_um=.005,masks=masks,metals={n:dict(width=.2,spacing=.2,area=.04,notch=.2) for n in names},
        vias={n:dict(width=.2,spacing=.2,lower_enclosure=.1,upper_enclosure=.1) for n in cut if n not in ('Cont','Vmim','TopVia2')})
    phase=dict(outer_um=[[1.,1.],[3.,1.],[3.,3.],[1.,3.]],holes_um=[],layer_id='gds:30:0')
    target=dict(outer_um=[[30.,30.],[32.,30.],[32.,32.],[30.,32.]],holes_um=[])
    geometry={(30,0):subject._face_region(phase),(126,0):subject._face_region(target)}
    return pya,geometry,[phase],target,rule


def test_positive_missing_via3_only_control_preserves_full_source_and_wire_polygons():
    pya,masks,faces,face,rule=route_fixture();before={k:v.dup() for k,v in masks.items()}
    pos=subject.plan_route(masks,faces,face,rule=rule,bounds=[0,0,40,40])
    assert pos['status']=='screened_private_phase_to_pa_source'
    neg=subject.plan_route(masks,faces,face,rule=rule,bounds=[0,0,40,40],case='missing_via3')
    assert neg['status']==pos['status'] and neg['positive_polygons']==pos['new_polygons']
    cut=[p for p in pos['new_polygons'] if p['id'].startswith('phase_to_pa.stack.Via3.')]
    assert len(cut)==1 and neg['omitted_polygon']==cut[0]
    assert neg['new_polygons']==[p for p in pos['new_polygons'] if p not in cut]
    assert {p['layer_id'] for p in pos['new_polygons']}=={rule['masks'][n] for n in (*subject.METALS,'Via3','Via4','TopVia1')}
    assert all((masks[k]^before[k]).is_empty() for k in before)
    for result in (pos,neg):assert all(result[k]==v for k,v in subject._claims().items())


@pytest.mark.parametrize('kind',['foreign_m3','foreign_tm1','foreign_cut','width','hole'])
def test_screened_positive_baseline_precedes_each_full_geometry_obstruction(kind):
    pya,masks,faces,face,rule=route_fixture()
    assert subject.plan_route(masks,faces,face,rule=rule,bounds=[0,0,40,40])['status']=='screened_private_phase_to_pa_source'
    if kind=='foreign_m3':masks[(30,22)]=pya.Region(pya.Box(500,500,3500,3500))
    elif kind=='foreign_tm1':masks[(126,22)]=pya.Region(pya.Box(29500,29500,32500,32500))
    elif kind=='foreign_cut':masks[(129,0)]=pya.Region(pya.Box(0,0,40000,40000))
    elif kind=='width':rule['metals']['Metal3']['width']=50.
    else:
        masks[(30,0)]-=pya.Region(pya.Box(1900,1900,2100,2100))
        with pytest.raises(ValueError,match='Whole finite'):subject.plan_route(masks,faces,face,rule=rule,bounds=[0,0,40,40])
        return
    result=subject.plan_route(masks,faces,face,rule=rule,bounds=[0,0,40,40])
    assert result['status']=='blocked' and not result['new_polygons']


def test_source_route_cancellation_and_process_grid_are_mandatory():
    pya,masks,faces,face,rule=route_fixture()
    with pytest.raises(InterruptedError):subject.plan_route(masks,faces,face,rule=rule,bounds=[0,0,40,40],cancelled=lambda:True)
    rule['grid_um']=.001
    with pytest.raises(ValueError):subject.plan_route(masks,faces,face,rule=rule,bounds=[0,0,40,40])


def test_finite_native_support_uses_whole_transformed_polygon_not_center():
    face=dict(outer_um=[[10.,10.],[11.,10.],[11.,11.],[10.,11.]],holes_um=[])
    region=dict(native_layer_symbol='topmetal1_con',net_id='original.pa.input',
        polygons=[dict(outer_dbu=[[0,0],[1000,0],[1000,1000],[0,1000]],holes_dbu=[])])
    assert subject._full_native_face(face,[region],'topmetal1_con',shift=[10000,10000])['net_ids']==['original.pa.input']
    region['polygons'][0]['outer_dbu']=[[400,400],[600,400],[600,600],[400,600]]
    with pytest.raises(ValueError,match='Complete independently'):subject._full_native_face(face,[region],'topmetal1_con',shift=[10000,10000])


def test_explicit_circuit_edge_preserves_all_original_leaves_and_reference_zero():
    parent=('.subckt '+subject.parent.DECODER_TOP+' '+' '.join(subject.parent.DECODER_PORTS)+'\r\n.ends\r\n').encode()
    pa=b'RS2_RLQ S2_MATCH S2_LIN 2.8999316802367323\r\nLS2_LQ S2_LIN S2_VBIAS 1e-10\r\nLS2_L8 S2_VCC S2_COLLECTOR 1e-6\r\nRS2_RSUB S2_SUBSTRATE 0 10\r\n'
    joined=subject._circuit(parent,pa)
    assert joined.startswith(parent) and pa in joined
    assert b'XPRIVATE_PA PHASE_TO_PA PA_RF_OUT S1_VCC S2_VCC S1_VBIAS S2_VBIAS S1_SUBSTRATE S2_SUBSTRATE S1_RETURN S2_RETURN PRIVATE_PA11' in joined
    assert b'.global' not in joined and b'RS2_RLQ S2_MATCH S2_LIN 2.8999316802367323' in joined
    with pytest.raises(ValueError):subject._circuit(parent.replace(b'RF_OUT',b'GND'),pa)
    with pytest.raises(ValueError):subject._circuit(parent,b'.include unadmitted.lib\n'+pa)


@pytest.mark.parametrize('failure',[ValueError('changed bytes'),InterruptedError('cancelled')])
def test_failed_currentness_permanently_disposes_local_operation(failure):
    op=object.__new__(subject._Operation);op._closed=False;op._cancelled=None
    state={'failure':None}
    def check():
        if state['failure']:raise state['failure']
    op.ctx=SimpleNamespace(check=check);op.check();state['failure']=failure
    with pytest.raises(type(failure)):op.check()
    state['failure']=None
    with pytest.raises(ValueError,match='closed'):op.check()


def test_context_close_and_standalone_build_always_create_fresh_path_owner(monkeypatch):
    owners=[]
    class Owned:
        def __init__(self,stack,**paths):self._closed=False;owners.append(self);self.paths=deepcopy(paths)
        def check(self):
            if self._closed:raise ValueError('closed')
        def build(self,path,**values):self.check();return {'destination':path,**deepcopy(values)}
    monkeypatch.setattr(subject,'_Operation',Owned)
    paths={'parent_root':'future70','pa_root':'actual435'}
    first=subject.build('a',artifact_id='new_a',**paths);second=subject.build('b',artifact_id='new_b',**paths)
    assert first['artifact_id']=='new_a' and second['artifact_id']=='new_b' and len(owners)==2
    assert all(o._closed for o in owners) and all(o.paths==paths for o in owners)


def test_transformed_pin_retains_layer_holes_ownership_z_and_unqualified_claims():
    original=dict(id='actual.pin',polygon_um=[[1,1],[2,1],[2,2],[1,2]],holes_um=[[[1.2,1.2],[1.4,1.2],[1.4,1.4],[1.2,1.4]]],
        anchor_um=[1.5,1.5],position_3d_m=[1.5e-6,1.5e-6,7e-6],conductor_thickness_m=2e-6,
        circuit_binding={'net':'RF_IN'},**subject._claims())
    placed=subject._translated(original,[10000,-10000])
    assert placed['polygon_um'][0]==[11.,-9.] and placed['holes_um'][0][0]==[11.2,-8.8]
    assert placed['position_3d_m'][2]==7e-6 and placed['conductor_thickness_m']==2e-6
    assert original['polygon_um'][0]==[1,1] and placed['circuit_binding']==original['circuit_binding']
    assert all(placed[k]==v for k,v in subject._claims().items())


def writer(tmp_path,monkeypatch,*,blocked=False):
    pya=pytest.importorskip('pya');root=tmp_path/'retained70';root.mkdir()
    (root/'project.json').write_bytes(b'{"retained":8}')
    inputs=subject.parent._InspectionInputs();inputs.tree(root)
    witness=subject.metal.base.reader._Witness();pa=tmp_path/'retained11';pa.mkdir();witness.tree(pa)
    op=object.__new__(subject._Operation);op._closed=False;op._cancelled=None;op._outputs={};op._published={};op.root=root
    op.ctx=SimpleNamespace(inputs=inputs,check=inputs.current)
    op.pa=SimpleNamespace(_owner=SimpleNamespace(_witness=witness),check=witness.current)
    op.snapshot={'intended_circuit_bytes':b'* original PA\n'}
    def render(artifact,case):
        kl=pya.Layout();kl.dbu=.001;top=kl.create_cell(subject.TOP);child=kl.create_cell('complete_original')
        poly=pya.Polygon(pya.Box(0,0,1000,1000));poly.insert_hole(pya.Box(200,200,800,800))
        child.shapes(kl.layer(126,0)).insert(poly);child.shapes(kl.layer(126,25)).insert(pya.Text('ORIGINAL',pya.Trans(100,100)))
        top.insert(pya.CellInstArray(child.cell_index(),pya.Trans(1000,-1000)))
        masks=subject.exact._observed(kl,top,pya.Trans())
        record=dict(schema=subject.SCHEMA,version=subject.VERSION,artifact_id=artifact,case=case,
            route={'status':'blocked' if blocked else 'screened_private_phase_to_pa_source'},
            hierarchy_inventory=subject.parent._decoder_hierarchy(kl),**subject._claims())
        return kl,record,masks,b'* explicit source wrapper\n',b'* exact original parent\n'
    monkeypatch.setattr(op,'_render',render)
    return op,root


@pytest.mark.parametrize('mutation',['mask','text','hierarchy','circuit','record','source_bytes','source_member'])
def test_real_publication_and_reconstruction_fail_closed_on_each_independent_mutation(tmp_path,monkeypatch,mutation):
    pya=pytest.importorskip('pya');op,source=writer(tmp_path,monkeypatch);out=tmp_path/'new'
    record=op.build(out,artifact_id='fresh');assert op.verify(out)==record
    if mutation in ('mask','text','hierarchy'):
        kl=subject.pya_layout(out/subject.GDS);child=kl.cell('complete_original')
        if mutation=='mask':child.shapes(kl.layer(126,0)).insert(pya.Box(200,200,800,800))
        elif mutation=='text':child.shapes(kl.layer(126,25)).clear()
        else:next(kl.cell(subject.TOP).each_inst()).trans=pya.Trans(1001,-1000)
        kl.write(str(out/subject.GDS))
    elif mutation=='circuit':(out/'original-pa.sp').write_bytes(b'changed')
    elif mutation=='record':yaml_io.write_yaml(out/subject.FILE,dict(record,case='missing_via3'),overwrite=True)
    elif mutation=='source_bytes':(source/'project.json').write_bytes(b'{"retained":9}')
    else:(source/'new_member').write_bytes(b'changed')
    with pytest.raises(ValueError):op.verify(out)
    assert op._closed


def test_blocked_source_record_is_reopenable_but_cannot_expose_gds(tmp_path,monkeypatch):
    op,_=writer(tmp_path,monkeypatch,blocked=True);out=tmp_path/'blocked'
    record=op.build(out,artifact_id='blocked_new');assert record['route']['status']=='blocked'
    assert not (out/subject.GDS).exists() and op.verify(out)==record
    (out/subject.GDS).write_bytes(b'unadmitted')
    with pytest.raises(ValueError):op.verify(out)


def test_publication_failure_disposes_owner_and_preserves_partial_output(tmp_path,monkeypatch):
    op,_=writer(tmp_path,monkeypatch);out=tmp_path/'partial'
    monkeypatch.setattr(subject,'_layout',lambda *a:(_ for _ in ()).throw(ValueError('reopen failed')))
    with pytest.raises(ValueError,match='reopen failed'):op.build(out,artifact_id='fresh')
    assert out.exists() and (out/subject.FILE).is_file() and op._closed
    with pytest.raises(ValueError,match='closed'):op.check()


@pytest.mark.parametrize('mutation',['circuit','polygon'])
def test_first_output_capture_cannot_adopt_a_changed_publication_as_correct(tmp_path,monkeypatch,mutation):
    pya=pytest.importorskip('pya');op,_=writer(tmp_path,monkeypatch)
    baseline=tmp_path/'positive';op.build(baseline,artifact_id='baseline');op.verify(baseline)
    out=tmp_path/'changed';capture=op.ctx.inputs.tree
    def changed(path,*args,**kwargs):
        if Path(path)==out:
            if mutation=='circuit':(out/'original-pa.sp').write_bytes(b'changed before first capture')
            else:
                kl=subject.pya_layout(out/subject.GDS)
                kl.cell('complete_original').shapes(kl.layer(126,0)).insert(pya.Box(200,200,800,800))
                kl.write(str(out/subject.GDS))
        return capture(path,*args,**kwargs)
    monkeypatch.setattr(op.ctx.inputs,'tree',changed)
    with pytest.raises(ValueError):op.build(out,artifact_id='changed')
    assert out.exists() and op._closed


@pytest.mark.parametrize('kind',['file','directory','ignored_pyc'])
def test_unknown_member_before_first_capture_cannot_enter_output_contract(tmp_path,monkeypatch,kind):
    op,_=writer(tmp_path,monkeypatch);baseline=tmp_path/'positive'
    op.build(baseline,artifact_id='baseline');op.verify(baseline)
    out=tmp_path/'changed';capture=op.ctx.inputs.tree
    def changed(path,*args,**kwargs):
        if Path(path)==out:
            if kind=='directory':(out/'unknown').mkdir()
            else:(out/('unknown.pyc' if kind=='ignored_pyc' else 'unknown.txt')).write_bytes(b'unknown')
        return capture(path,*args,**kwargs)
    monkeypatch.setattr(op.ctx.inputs,'tree',changed)
    with pytest.raises(ValueError):op.build(out,artifact_id='changed')
    assert op._closed and out.is_dir()


@pytest.mark.parametrize('kind',['file','directory','ignored_pyc'])
def test_extra_member_on_reopen_is_rejected_even_when_new_operation_captures_it(tmp_path,monkeypatch,kind):
    op,source=writer(tmp_path,monkeypatch);out=tmp_path/'positive'
    original=op.build(out,artifact_id='original');assert op.verify(out)==original
    # A fresh synthetic owner of the same input has not captured this output.
    # Only the output's initial roster, rather than previous-currentness, can
    # reject a foreign file already present when that new operation begins.
    op.ctx.inputs=subject.parent._InspectionInputs();op.ctx.inputs.tree(source)
    op.ctx.check=op.ctx.inputs.current;op._outputs={};op._published={}
    if kind=='directory':(out/'unknown').mkdir()
    else:(out/('unknown.pyc' if kind=='ignored_pyc' else 'unknown.txt')).write_bytes(b'unknown')
    with pytest.raises(ValueError):op.verify(out)
    assert op._closed


def test_immutable_case_outputs_do_not_overwrite_or_reuse_artifacts(tmp_path,monkeypatch):
    op,_=writer(tmp_path,monkeypatch);out=tmp_path/'positive';op.build(out,artifact_id='positive_new')
    with pytest.raises(ValueError,match='Independent source'):op.build(tmp_path/'other',artifact_id='positive_new',case='missing_via3')
    assert not (tmp_path/'other').exists() and out.is_dir()


def admission_fixture(tmp_path,monkeypatch):
    """Production constructor orchestration; readers are explicit synthetic IO."""
    p=SimpleNamespace(**{k:tmp_path/k for k in ('source','native','readback','rules','v3','v2','pdk','pa','pa_readback')})
    for root in vars(p).values():root.mkdir()
    new,old,retained=profiles();new['profile_root']=str(p.v3);old['profile_root']=str(p.v2);retained=deepcopy(old)
    yaml_io.write_yaml(p.v3/'parent-profile.yaml',retained)
    (p.source/'parent.gds').write_bytes(b'explicit synthetic native IO seam')
    record=dict(artifact_id='original70',source_binding={'design_revision_id':'rev_0008'})
    report=dict(assessment=dict(expected_unrouted_baseline_observed=True,device_count=70,diagnostics=[]))
    selected={'actual':'selected main_core synthetic reader seam'}
    (p.readback/'native-observation.json').write_text(__import__('json').dumps(report),encoding='utf-8')
    yaml_io.write_yaml(p.readback/'summary.yaml',dict(report['assessment'],selected_process_result=selected))
    rule=p.rules/'process-rule-result.yaml';yaml_io.write_yaml(rule,selected)
    yaml_io.write_yaml(p.rules/'process-rule-plan.yaml',{'profile':new})
    inputs=subject.parent._InspectionInputs();inputs.tree(p.source);calls=[]
    inputs.native=lambda root:inputs.tree(root);inputs.rules=lambda file:inputs.tree(Path(file).parent)
    inputs.profile=lambda value:inputs.tree(value['profile_root'])
    ctx=SimpleNamespace(inputs=inputs,check=inputs.current,profile=new,pycell=p.pdk,
        input_report={'request_binding':{'geometry_artifact_id':'original56'}},decoder_report={'request_binding':{'geometry_artifact_id':'original14'}})
    monkeypatch.setattr(subject.parent,'_verify_decoder_parent',lambda *a,**k:(calls.append('verify70') or (record,ctx)))
    monkeypatch.setattr(subject.parent,'inspect_decoder_parent',lambda *a,**k:(calls.append('native70') or deepcopy(report)))
    monkeypatch.setattr(subject.parent,'_collect_rule_result',lambda *a,**k:(calls.append('rules70') or deepcopy(selected)))
    monkeypatch.setattr(subject,'_reserved_pa',lambda owner:{'original11'})
    seen=[]
    @contextmanager
    def pa_import(source,readback,**options):
        calls.append('admit435');seen.append(deepcopy(options))
        assert source==p.pa and readback==p.pa_readback
        try:yield SimpleNamespace(check=inputs.current,_owner=object(),snapshot=lambda:dict(source={'pdk_source':str(p.pdk)}))
        finally:calls.append('close435')
    monkeypatch.setattr(subject.pa_source,'_input_access_source',pa_import)
    paths=dict(parent_root=p.source,parent_native=p.native,parent_readback=p.readback,parent_rules=rule,pa_root=p.pa,pa_readback=p.pa_readback)
    return p,paths,calls,seen,report,new,old


def test_actual_parent_reader_and_unmodified_exact_pa_import_boundary_are_both_called(tmp_path,monkeypatch):
    p,paths,calls,seen,report,new,old=admission_fixture(tmp_path,monkeypatch)
    with subject._operation(**paths) as op:
        op.check();assert seen[0]['profile']==old and seen[0]['profile']!=new
        assert seen[0]['source_binding']=={'design_revision_id':'rev_0008'}
    assert calls==['verify70','native70','rules70','admit435','close435'] and op._closed


@pytest.mark.parametrize('mutation',['missing_readback','false_topology','changed_record','bad_count','different_rule_profile'])
def test_current70_failures_prevent_pa_import_and_any_source_publication(tmp_path,monkeypatch,mutation):
    p,paths,calls,seen,report,new,old=admission_fixture(tmp_path,monkeypatch)
    if mutation=='missing_readback':(p.readback/'native-observation.json').unlink()
    elif mutation=='false_topology':report['assessment']['expected_unrouted_baseline_observed']=False
    elif mutation=='changed_record':(p.readback/'native-observation.json').write_text('{}')
    elif mutation=='bad_count':report['assessment']['device_count']=71
    else:yaml_io.write_yaml(p.rules/'process-rule-plan.yaml',{'profile':dict(new,profile_id='other')},overwrite=True)
    with pytest.raises((ValueError,FileNotFoundError)):
        with subject._operation(**paths):pytest.fail('An unqualified current70 source was admitted')
    if mutation!='different_rule_profile':assert 'admit435' not in calls
    assert not (tmp_path/'new81').exists()
