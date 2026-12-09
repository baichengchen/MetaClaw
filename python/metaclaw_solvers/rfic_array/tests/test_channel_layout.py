"""Actual GDS assembly/roundtrip with independent tiny polygons; no extractor."""
from copy import deepcopy
from pathlib import Path
import json
import pytest
from metaclaw_solvers.rfic_array import channel_layout as subject


def sources(tmp_path,monkeypatch):
    pya=pytest.importorskip('pya');rows={}
    project={'project_id':'example','design_id':'design','architecture':'monolithic_on_die',
        'revision':{'design_revision_id':'rev8'}}
    for index,cid in enumerate(('pa_ch_00','pc_ch_00')):
        root=tmp_path/cid;root.mkdir();gds=root/'source.gds'
        kl=pya.Layout();kl.dbu=.005;top=kl.create_cell('SAME_TOP');child=kl.create_cell('SAME_DEVICE_NAME')
        layer=kl.layer(8,0);pin=kl.layer(8,2)
        # Deliberately different same-named masters, a hole, local transform,
        # and an identically named label whose original location must survive.
        region=pya.Region(pya.Box(0,0,100+index*20,80))-pya.Region(pya.Box(20,20,40,40))
        child.shapes(layer).insert(region)
        child.shapes(pin).insert(pya.Text('SUBSTRATE',pya.Trans(50,60)))
        top.insert(pya.CellInstArray(child.cell_index(),pya.Trans(10,20)));kl.write(str(gds))
        rows[cid]={'root':root,'gds':gds,'project':deepcopy(project),
            'candidate':{'technology_ref':'actual_test_process','process_stack':{'identity':'same_stack'}},
            'projection':{'artifact_id':'geometry_'+str(index)},
            'entry':{'master_id':'master','translation_um':[index*10.,index*20.]},
            'master':{'scene':{'source':{'top_cell':'SAME_TOP'}},'source_component_id':cid,'manifest':{}},
            'source_check':{'mask_comparison':'unit_fixture_separately_bound'}}
    monkeypatch.setattr(subject,'_load',lambda root,cid:rows[cid])
    return {cid:row['root'] for cid,row in rows.items()},rows


def test_actual_parent_keeps_same_named_masters_holes_texts_and_transforms(tmp_path,monkeypatch):
    source,rows=sources(tmp_path,monkeypatch);original={cid:r['gds'].read_bytes() for cid,r in rows.items()}
    result=subject.assemble(source,tmp_path/'parent')
    assert result['channels']==['ch_00'] and len(result['occurrences'])==2
    assert not result['physical_qualified'] and not result['parent_context_closed']
    assert not result['implicit_net_joins'] and result['added_routes']==result['added_labels']==[]
    assert all(r['gds'].read_bytes()==original[cid] for cid,r in rows.items())
    import pya
    kl=pya.Layout();kl.read(str(tmp_path/'parent/parent.gds'));top=kl.cell(result['top_cell'])
    actual=pya.Region(top.begin_shapes_rec(kl.layer(8,0)))
    expected=(pya.Region(pya.Box(10,20,110,100))-pya.Region(pya.Box(30,40,50,60)))
    expected+=(pya.Region(pya.Box(2010,4020,2130,4100))-pya.Region(pya.Box(2030,4040,2050,4060)))
    assert (actual^expected).is_empty()
    _,labels=subject._observed(kl,top,pya.Trans())
    assert labels=={(8,2,'SUBSTRATE',60,80):1,(8,2,'SUBSTRATE',2060,4080):1}
    assert {r['component_id'] for r in result['occurrences']}==set(source)
    assert subject.verify(tmp_path/'parent')[0]['artifact_id']==result['artifact_id']
    with pytest.raises(FileExistsError):subject.assemble(source,tmp_path/'parent')


@pytest.mark.parametrize('defect',['revision','stack','dbu','offgrid'])
def test_different_project_stack_grid_or_offgrid_translation_blocks_before_output(tmp_path,monkeypatch,defect):
    source,rows=sources(tmp_path,monkeypatch);row=rows['pc_ch_00']
    if defect=='revision':row['project']['revision']['design_revision_id']='rev9'
    if defect=='stack':row['candidate']['process_stack']['identity']='different'
    if defect=='offgrid':row['entry']['translation_um'][0]=.001
    if defect=='dbu':
        import pya
        kl=pya.Layout();kl.read(str(row['gds']));kl.dbu=.0015;kl.write(str(row['gds']))
    with pytest.raises(ValueError):subject.assemble(source,tmp_path/'parent')
    assert not (tmp_path/'parent').exists()


@pytest.mark.parametrize('ids',[['pc_ch_00'],['pa_ch_00','pc_ch_01'],['pa_ch_16','pc_ch_16'],['arbitrary']])
def test_only_complete_canonical_channel_pairs_are_admitted(tmp_path,ids):
    pytest.importorskip('pya')
    with pytest.raises(ValueError):subject.assemble({cid:tmp_path for cid in ids},tmp_path/'out')


@pytest.mark.parametrize('value',[True,float('inf'),.001])
def test_invalid_grid_coordinates_are_not_silently_snapped(value):
    with pytest.raises(ValueError):subject._units(value,.005)


def retained_source(tmp_path,monkeypatch):
    from metaclaw_core.rfdesign import process_geometry
    root=tmp_path/'retained';root.mkdir();gds=root/'source.gds';gds.write_bytes(b'opaque source-binding fixture')
    project={'project_id':'example','design_id':'design','architecture':'monolithic_on_die',
        'revision':{'design_revision_id':'rev8'}}
    projection={'artifact_id':'geometry','z_translation_m':0.}
    candidate={'design_revision_id':'rev8','architecture':'monolithic_on_die','design_id':'design',
        'source_input':{'canonical':'exact'},'fit_issues':[],
        'components':[{'component_id':'pa_ch_00','master_id':'master','rotation_deg':0,'scale':1,
            'translation_um':[0.,0.],'fits_reserved_footprint':True}],
        'masters':{'master':{'gds_path':'source.gds','scene':{'source':{'path':str(gds)}}}}}
    monkeypatch.setattr(subject.physical_design,'geometry_projection',lambda *args,**kwargs:deepcopy(projection))
    monkeypatch.setattr(process_geometry,'source_input',lambda _: {'canonical':'exact'})
    checks=[]
    monkeypatch.setattr(subject.extraction_request,'verify_master_geometry',lambda *args:checks.append(args) or {'tested':'called'})
    def write():
        for name,value in [('project.json',project),('process-geometry.json',candidate),('geometry-projection.json',projection)]:
            (root/name).write_text(json.dumps(value),encoding='utf-8')
    write()
    return root,candidate,project,checks,write


def test_retained_loader_calls_exact_source_mask_and_label_validation(tmp_path,monkeypatch):
    root,_,_,checks,_=retained_source(tmp_path,monkeypatch)
    assert subject._load(root,'pa_ch_00')['source_check']=={'tested':'called'}
    assert len(checks)==1 and checks[0][0]==root and checks[0][2]=='master'


@pytest.mark.parametrize('defect',['stale_path','rotation','scale','mirror','fit','source_parameters','revision'])
def test_retained_source_identity_and_placement_are_not_inferred(tmp_path,monkeypatch,defect):
    root,candidate,project,checks,write=retained_source(tmp_path,monkeypatch)
    entry=candidate['components'][0]
    if defect=='stale_path':
        other=root/'identical.gds';other.write_bytes((root/'source.gds').read_bytes())
        candidate['masters']['master']['scene']['source']['path']=str(other)
    if defect=='rotation':entry['rotation_deg']=90
    if defect=='scale':entry['scale']=2
    if defect=='mirror':entry['mirror']=True
    if defect=='fit':candidate['fit_issues']=[{'code':'SOURCE_COLLISION'}]
    if defect=='source_parameters':candidate['source_input']['canonical']='changed'
    if defect=='revision':project['revision']['design_revision_id']='rev9'
    write()
    with pytest.raises(ValueError):subject._load(root,'pa_ch_00')
    assert checks==[]


@pytest.mark.parametrize('change',['polygon','text','transform','scope'])
def test_changed_actual_parent_cannot_be_prepared_as_original(tmp_path,monkeypatch,change):
    source,_=sources(tmp_path,monkeypatch);root=tmp_path/'parent';report=subject.assemble(source,root)
    import pya
    from metaclaw_core import yaml_io
    if change=='scope':
        report['parent_context_closed']=True
        yaml_io.write_yaml(root/'parent-layout.yaml',report,overwrite=True)
    else:
        kl=pya.Layout();kl.read(str(root/'parent.gds'));top=kl.cell(report['top_cell'])
        if change=='polygon':top.shapes(kl.layer(8,0)).insert(pya.Box(9000,9000,9010,9010))
        if change=='text':top.shapes(kl.layer(8,2)).insert(pya.Text('UNAUTHORIZED_GROUND',pya.Trans()))
        if change=='transform':
            instance=next(top.each_inst());instance.trans=pya.Trans(1,0)
        kl.write(str(root/'parent.gds'))
    with pytest.raises(ValueError):subject.verify(root)


def test_parent_intended_wrapper_preserves_canonical_interstage_and_separate_body():
    physical={'nets':[{'id':'net_ch_00_pc_out','role':'phase-cell output to amplifier input'}]}
    source=subject._wrapper('PARENT',physical)
    assert 'XPC RF_IN net_ch_00_pc_out SEL SEL_N GND SUBSTRATE pc_ch_00' in source
    assert 'XPA net_ch_00_pc_out RF_OUT VCC VBIAS GND SUBSTRATE pa_ch_00' in source
    assert 'physical parent routes and finite return remain unresolved' in source
    assert '.global' not in source.lower() and '\nR' not in source and '\nV' not in source
    for nets in ([],physical['nets']*2,[{'id':'renamed','role':physical['nets'][0]['role']}]):
        with pytest.raises(ValueError):subject._wrapper('PARENT',{'nets':nets})


def test_mixed_dbu_parent_exact_integer_masks_holes_text_ports_and_source_bytes(tmp_path,monkeypatch):
    source,rows=sources(tmp_path,monkeypatch);import pya
    # The two genuine source units remain different; no source file is rewritten.
    pc=rows['pc_ch_00'];kl=pya.Layout();kl.read(str(pc['gds']));kl.dbu=.001;kl.write(str(pc['gds']))
    rows['pa_ch_00']['master']['manifest']['ports']=[{'id':'finite_plane',
        'integration_path_m':[[.05e-6,.1e-6,1.46e-6],[.05e-6,.1e-6,11.23e-6]],
        'reference_plane':{'origin_m':[.05e-6,.1e-6,11.23e-6],'normal':[-1,0,0]}}]
    original={cid:r['gds'].read_bytes() for cid,r in rows.items()}
    result=subject.assemble(source,tmp_path/'parent');assert result['dbu_um']==.001
    parent=pya.Layout();parent.read(str(tmp_path/'parent/parent.gds'));top=parent.cell(result['top_cell'])
    expected=pya.Region(pya.Box(50,100,550,500))-pya.Region(pya.Box(150,200,250,300))
    expected+=pya.Region(pya.Box(10010,20020,10130,20100))-pya.Region(pya.Box(10030,20040,10050,20060))
    actual,labels=subject._observed(parent,top,pya.Trans())
    assert (actual[(8,0)]^expected).is_empty()
    assert labels=={(8,2,'SUBSTRATE',300,400):1,(8,2,'SUBSTRATE',10060,20080):1}
    assert [o['dbu_conversion']['integer_coordinate_factor'] for o in result['occurrences']]==[5,1]
    assert result['occurrences'][0]['source_ports']==rows['pa_ch_00']['master']['manifest']['ports']
    assert result['occurrences'][0]['parent_ports'][0]['reference_plane']['origin_m'][2]==11.23e-6
    assert all(r['gds'].read_bytes()==original[cid] for cid,r in rows.items())
    assert subject.verify(tmp_path/'parent')[0]['artifact_id']==result['artifact_id']


@pytest.mark.parametrize('source_dbu,target_dbu',[(.001,.005),(.0015,.001),(0,.001),(True,.001),(.005,float('nan'))])
def test_no_fractional_or_invalid_dbu_resampling(source_dbu,target_dbu):
    with pytest.raises(ValueError):subject.conversion_factor(source_dbu,target_dbu)


def test_source_port_off_parent_grid_blocks_without_snap(tmp_path,monkeypatch):
    source,rows=sources(tmp_path,monkeypatch);import pya
    kl=pya.Layout();kl.read(str(rows['pc_ch_00']['gds']));kl.dbu=.001;kl.write(str(rows['pc_ch_00']['gds']))
    rows['pa_ch_00']['master']['manifest']['ports']=[{'id':'offgrid',
        'integration_path_m':[[.0025e-6,0.,1e-6],[.0025e-6,0.,2e-6]],
        'reference_plane':{'origin_m':[.0025e-6,0.,2e-6]}}]
    with pytest.raises(ValueError,match='off the exact'):subject.assemble(source,tmp_path/'parent')
    assert not (tmp_path/'parent').exists()


@pytest.mark.parametrize('mutation',['factor','ports','mask'])
def test_mixed_dbu_replay_rejects_changed_binding_or_geometry(tmp_path,monkeypatch,mutation):
    source,rows=sources(tmp_path,monkeypatch);import pya
    from metaclaw_core import yaml_io
    kl=pya.Layout();kl.read(str(rows['pc_ch_00']['gds']));kl.dbu=.001;kl.write(str(rows['pc_ch_00']['gds']))
    root=tmp_path/'parent';report=subject.assemble(source,root)
    if mutation=='factor':report['occurrences'][0]['dbu_conversion']['integer_coordinate_factor']=1
    elif mutation=='ports':report['occurrences'][0]['parent_ports']=[{'fabricated':True}]
    else:
        kl=pya.Layout();kl.read(str(root/'parent.gds'));kl.cell('pa_ch_00').shapes(kl.layer(8,0)).insert(pya.Box(1000,1000,1005,1005));kl.write(str(root/'parent.gds'))
    if mutation!='mask':yaml_io.write_yaml(root/'parent-layout.yaml',report,overwrite=True)
    with pytest.raises(ValueError):subject.verify(root)


def test_optional_source_devices_legacy_only_compatibility(tmp_path,monkeypatch):
    root,candidate,project,checks,write=retained_source(tmp_path,monkeypatch)
    legacy={'artifact_id':'geometry','z_translation_m':0.,'masters':{'master':{'ports':['unchanged']}}}
    (root/'geometry-projection.json').write_text(json.dumps(legacy))
    current=deepcopy(legacy);current['masters']['master']['source_devices']=[{'id':'actual_device'}]
    monkeypatch.setattr(subject.physical_design,'geometry_projection',lambda *a,**k:deepcopy(current))
    subject._load(root,'pa_ch_00');assert len(checks)==1
    # Once retained, source_devices is authoritative; changing it cannot hide.
    changed=deepcopy(current);changed['masters']['master']['source_devices']=[{'id':'tampered'}]
    (root/'geometry-projection.json').write_text(json.dumps(changed))
    with pytest.raises(ValueError,match='projection differs'):subject._load(root,'pa_ch_00')
    legacy['masters']['master']['ports']=['changed']
    (root/'geometry-projection.json').write_text(json.dumps(legacy))
    with pytest.raises(ValueError,match='projection differs'):subject._load(root,'pa_ch_00')


def test_repair_projection_routing_summary_is_recomputed_not_ignored(tmp_path,monkeypatch):
    from metaclaw_solvers.rfic_array import process_routing
    root,candidate,_,checks,_=retained_source(tmp_path,monkeypatch)
    projection=json.loads((root/'geometry-projection.json').read_text())
    summary={'component_count':1,'open_net_count':2,'physical_qualified':False}
    projection['routing_audit_summary']=deepcopy(summary)
    (root/'geometry-projection.json').write_text(json.dumps(projection))
    calls=[]
    def audit(actual,*,artifact_id):
        assert actual==candidate and artifact_id=='geometry';calls.append(True)
        return {'summary':deepcopy(summary)}
    monkeypatch.setattr(process_routing,'audit_candidate',audit)
    subject._load(root,'pa_ch_00')
    assert calls==[True] and len(checks)==1
    projection['routing_audit_summary']['open_net_count']=0
    (root/'geometry-projection.json').write_text(json.dumps(projection))
    with pytest.raises(ValueError,match='projection differs'):subject._load(root,'pa_ch_00')
    assert len(checks)==1
    projection['routing_audit_summary']=deepcopy(summary);projection['unreviewed_extra']={'physical_qualified':True}
    (root/'geometry-projection.json').write_text(json.dumps(projection))
    with pytest.raises(ValueError,match='projection differs'):subject._load(root,'pa_ch_00')


def test_actual18c_projection_parent_source_boundary():
    # Exact source boundary that failed294, without assembling or invoking
    # native readback. It remains separate from the expensive parent test.
    pytest.importorskip('pya');repo=Path(__file__).resolve().parents[4]
    pointer=repo/'tmp/rfic-codesign08/current-root.txt'
    if not pointer.is_file():pytest.skip('Actual campaign source absent')
    root=Path(pointer.read_text().strip())/'phase-sel-complement-positive-18c'
    if not (root/'geometry-projection.json').is_file():pytest.skip('Actual18c source absent')
    original=(root/'geometry-projection.json').read_bytes()
    retained=json.loads(original);assert 'routing_audit_summary' in retained
    loaded=subject._load(root,'pc_ch_00')
    assert loaded['projection']==retained
    assert (root/'geometry-projection.json').read_bytes()==original
