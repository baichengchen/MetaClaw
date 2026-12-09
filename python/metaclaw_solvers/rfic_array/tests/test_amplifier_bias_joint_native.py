"""Synthetic native/layout boundaries, never actual native evidence.

The actual production module is imported. PCell/model ancestry is synthetic; actual
integer GDS transforms, whole-source reopen, fixed marker cuts, parameter and
complete pin association kernels execute only in the root-owned test worker.
"""
from copy import deepcopy
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace
import pytest

from metaclaw_solvers.rfic_array import amplifier_bias_feed as subject


@pytest.fixture
def source(tmp_path,monkeypatch):
    import pya
    from metaclaw_solvers.rfic_array import amplifier_matching_layout as matching
    kl=pya.Layout();kl.dbu=.005;top=kl.create_cell(subject.base.source.TOP)
    pins=[];parts=[];placements={};old=[]
    pdk=tmp_path/'ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib';pdk.mkdir(parents=True)
    marker=pdk.parent.parent/'tech/lvs/rule_decks/layers_definitions.lvs';marker.parent.mkdir(parents=True)
    marker.write_text('ind_drw  = get_polygons(27, 0)\n',encoding='utf-8')
    for n,identity in enumerate(sorted(subject.JOINT_IDS)):
        cell=kl.create_cell(identity)
        # Synthetic source extent marker; finite signal faces are genuinely
        # separate M1 islands, not several named pins on one metal sheet.
        cell.shapes(kl.layer(99,0)).insert(pya.Box(0,0,400,400))
        cell.shapes(kl.layer(8,25)).insert(pya.Text(identity,pya.Trans(1,1)))
        angle=n%4;t=[2000+8000*(n%4),2000+8000*(n//4)]
        transform=pya.Trans(angle,False,*t);top.insert(pya.CellInstArray(cell.cell_index(),transform))
        placements[identity]=dict(rotation_deg=angle*90,mirror=False,translation_dbu=t)
        if identity in subject.IDS:
            family='inductor';roles={'LA':'inductor_1','LB':'inductor_2'}
            params={'w':dict(value=2.,unit='um'),'s':dict(value=2.,unit='um'),'d':dict(value=20.,unit='um'),'nr_r':dict(value=1.,unit='1')}
            cell.shapes(kl.layer(27,0)).insert(pya.Box(0,0,400,400))
            recipe=dict(width_um=2.,spacing_um=2.,diameter_um=20.,turns=1,parameters={})
        elif 'npn' in identity:
            family='npn13G2';roles={'C':'C','B':'B','E':'E'};params={'m':dict(value=1.,unit='1')}
        elif identity.endswith('R1'):
            family='rhigh';roles={'PLUS0':'rhigh_1','MINUS0':'rhigh_2'};params={'w':dict(value=1.,unit='um')}
        elif 'LQ' in identity:
            family='inductor';roles={'LA':'inductor_1','LB':'inductor_2'};params={'w':dict(value=2.,unit='um')}
        else:
            family='cap_cmim';roles={'PLUS':'mim_top','MINUS':'mim_btm'};params={'w':dict(value=1.,unit='um')}
        local=[];native=[]
        for j,(terminal,role) in enumerate(roles.items()):
            x=40+80*j;points=[pya.Point(x,40),pya.Point(x+30,40),pya.Point(x+30,70),pya.Point(x,70)]
            cell.shapes(kl.layer(8,0)).insert(pya.Box(x-2,38,x+32,72))
            moved=[transform*p for p in points];center=transform*pya.Point(x+15,55)
            pin=dict(id='pa_ch_00.'+identity+'.'+terminal,device_id='pa_ch_00.'+identity,terminal=terminal,
                layer='Metal1',gds_layer=8,datatype=2,polygon_um=[[p.x*.005,p.y*.005] for p in moved],
                anchor_um=[center.x*.005,center.y*.005],position_m=[center.x*.005e-6,center.y*.005e-6],
                position_3d_m=[center.x*.005e-6,center.y*.005e-6,1e-6],circuit_binding={'net':'historical_unqualified'})
            pins.append(pin);native.append(dict(terminal=deepcopy(pin),native_role=role));local.append(pin)
        if identity not in subject.IDS:
            old.append(dict(id=identity,family=family,parameters=params,all_roles=subject.base.reader.ALL_ROLES[family],
                source_bbox_dbu=[999,999,9999,9999],pins=native,interchangeable_ends=family in ('rhigh','inductor')))
        parts.append(dict(id=identity,source_pins=deepcopy(local),**({'recipe':recipe} if identity in subject.IDS else {})))
    root=tmp_path/'joint';root.mkdir();kl.write(str(root/subject.JOINT_GDS));(root/'historical-intended.sp').write_bytes(b'* original ideal-L diagnostic, unlowered\n')
    joint=dict(version=subject.JOINT_VERSION,artifact_id='joint_source',source_artifact_id='matching_source',
        source_binding={'design_revision_id':'rev_new'},physical_candidate_fit=True,dbu_um=.005,pdk_source=str(pdk),
        historical_parent_source={},primitives=parts,terminals=pins,reservation_size_dbu=[60000,30000],
        placement={'placements':placements},top_cell=subject.base.source.TOP)
    monkeypatch.setattr(matching,'oracle',lambda *a:dict(devices=deepcopy(old)))
    witness=subject.base.reader._Witness();witness.tree(root)
    owner=SimpleNamespace(_witness=witness,check=witness.current)
    op=subject._Joint13NativeOperation(owner,root,joint,kl,{}, {'profile_id':'synthetic'})
    return SimpleNamespace(root=root,joint=joint,layout=kl,op=op,old=old,marker=marker)


def current_for(oracle,record):
    devices=[];pins={};local={}
    for row in oracle['devices']:
        identity='native_'+row['id'];roles={r:identity+'.'+r for r in row['all_roles']}
        devices.append(dict(id=identity,family=row['family'],parameters=[dict(name=k,**v) for k,v in row['parameters'].items()],
            terminals=[dict(role=k,net_id=v) for k,v in roles.items()]))
        for p in row['pins']:
            net=roles[p['native_role']];pins[p['terminal']['id']]=dict(anchor_status='STRICT_INTERIOR_ONE_NATIVE_NET',
                full_pin_net_ids=[net],anchor_net_ids=[net])
        local[(row['id'],identity)]=True
    saved=dict(devices=devices)
    assessment=subject.base.reader.assess(oracle,saved,pins,local)
    return dict(request_binding={'geometry_artifact_id':record['artifact_id']},saved_inventory=saved,pin_observations=pins,
        assessment=assessment,strict_raw_saved_replay={'status':'NOT_ESTABLISHED'},unavailable_conductor_symbols=[]),local


@pytest.mark.parametrize('case',subject.JOINT_NATIVE_CASES)
def test_transformed_thirteen_recipe_oracle_and_actual_cut_geometry(source,case):
    import pya
    r,kl,oracle,reference=source.op._render('fresh_'+case,case)
    assert oracle['expected_device_count']==(13 if case=='positive' else 12)
    assert oracle['source_binding']==source.joint['source_binding']
    assert len(oracle['devices'])==oracle['expected_device_count']
    for row in oracle['devices']:
        cell=source.layout.cell(row['id']);b=subject._region(source.layout,cell).bbox()
        move=source.joint['placement']['placements'][row['id']];b=b.transformed(pya.Trans(move['rotation_deg']//90,False,*move['translation_dbu']))
        assert row['source_bbox_dbu']==[b.left,b.bottom,b.right,b.top]
        assert [p['terminal'] for p in row['pins']]==[p for p in source.joint['terminals'] if p['device_id']=='pa_ch_00.'+row['id']]
    for stage,identity in enumerate(subject.IDS,1):
        before=subject.base.source.exact._observed(source.layout,source.layout.cell(identity),pya.Trans())
        after=subject.base.source.exact._observed(kl,kl.cell(identity),pya.Trans())
        expected={key:value for key,value in before[0].items() if not (stage==r['omitted_marker_stage'] and key==(27,0))}
        subject.base.source.exact._equal((expected,before[1]),after)
    assert reference.count(b'\nX')==13 and b'1e-06' not in reference
    assert b'S1_VCC' not in reference and b'S2_COLLECTOR' not in reference
    assert r['historical_native_verdict_reused'] is False
    current,_=current_for(oracle,r);assert subject.assess_joint_native(oracle,current,r)['expected_recognition_observed'] is True


@pytest.mark.parametrize('case',subject.JOINT_NATIVE_CASES)
def test_build_and_reopen_case_preserve_exact_source_and_independent_marker(source,tmp_path,case):
    out=tmp_path/case;r=source.op.build(out,artifact_id='fresh_'+case,case=case)
    assert source.op.verify(out)==r
    assert {p.name for p in out.iterdir()}=={subject.JOINT_GDS,subject.JOINT_FILE,subject.JOINT_REFERENCE,'historical-intended.sp'}
    assert (out/'historical-intended.sp').read_bytes()==(source.root/'historical-intended.sp').read_bytes()
    with pytest.raises(ValueError,match='New output overlaps an admitted input'):
        source.op.build(out,artifact_id='other',case=case)


@pytest.mark.parametrize('defect',['other_marker','conductor','text','transform','unknown_cell','reference','case','extra_file'])
def test_reopen_rejects_same_count_material_or_control_changes(source,tmp_path,defect):
    import pya
    out=tmp_path/'case';r=source.op.build(out,artifact_id='new_control',case='omit_stage1_IND');assert source.op.verify(out)==r
    # New operation fixture deliberately starts from fresh bytes to reach exact
    # reconstruction, not merely the first operation's byte-currentness gate.
    if defect in ('reference','case','extra_file'):
        if defect=='reference':(out/subject.JOINT_REFERENCE).write_bytes(b'L1 VCC COL 1u\n')
        elif defect=='extra_file':(out/'old-native-pass.yaml').write_bytes(b'PASS')
        else:r['case']='positive';subject.yaml_io.write_yaml(out/subject.JOINT_FILE,r,overwrite=True)
    else:
        kl=pya.Layout();kl.read(str(out/subject.JOINT_GDS));top=kl.cell(subject.base.source.TOP)
        if defect=='other_marker':kl.cell(subject.IDS[1]).shapes(kl.layer(27,0)).clear()
        elif defect=='conductor':kl.cell(subject.IDS[0]).shapes(kl.layer(8,0)).clear()
        elif defect=='text':top.shapes(kl.layer(8,25)).insert(pya.Text('foreign',pya.Trans()))
        elif defect=='transform':next(top.each_inst()).trans=pya.Trans(1,0)
        else:top.insert(pya.CellInstArray(kl.create_cell('foreign').cell_index(),pya.Trans()))
        kl.write(str(out/subject.JOINT_GDS))
    witness=subject.base.reader._Witness();witness.tree(source.root)
    owner=SimpleNamespace(_witness=witness,check=witness.current)
    fresh=subject._Joint13NativeOperation(owner,source.root,source.joint,source.layout,{},source.op._profile)
    with pytest.raises(ValueError):fresh.verify(out)


@pytest.mark.parametrize('defect',['parameter','unit','family','locality','missing_role','duplicate_role','missing_pin','split_pin','anchor',
    'signal_short','omitted_survivor','extra_device','wrong_artifact','native_unavailable','old_verdict','count','marker_case'])
def test_real_association_and_narrow_reader_reject_mutations_after_positive(source,defect):
    r,_,oracle,_=source.op._render('fresh_positive','positive');current,local=current_for(oracle,r)
    assert subject.assess_joint_native(oracle,current,r)['expected_recognition_observed'] is True
    row=current['saved_inventory']['devices'][0];pin=next(iter(current['pin_observations']))
    if defect=='parameter':row['parameters'][0]['value']*=2
    elif defect=='unit':row['parameters'][0]['unit']='m'
    elif defect=='family':row['family']='unknown'
    elif defect=='locality':local.clear()
    elif defect=='missing_role':row['terminals'].pop()
    elif defect=='duplicate_role':row['terminals'].append(deepcopy(row['terminals'][0]))
    elif defect=='missing_pin':current['pin_observations'].pop(pin)
    elif defect=='split_pin':current['pin_observations'][pin]['full_pin_net_ids'].append('foreign')
    elif defect=='anchor':current['pin_observations'][pin]['anchor_net_ids']=['foreign']
    elif defect=='signal_short':
        pinrows=list(current['pin_observations'].values());pinrows[1]['full_pin_net_ids']=pinrows[0]['full_pin_net_ids'];pinrows[1]['anchor_net_ids']=pinrows[0]['anchor_net_ids']
    elif defect=='omitted_survivor':r['case']='omit_stage1_IND';r['omitted_marker_stage']=1
    elif defect=='extra_device':current['saved_inventory']['devices'].append(deepcopy(row))
    elif defect=='wrong_artifact':current['request_binding']['geometry_artifact_id']='old_matching'
    elif defect=='native_unavailable':current['unavailable_conductor_symbols']=['metal1_con']
    elif defect=='old_verdict':r['historical_native_verdict_reused']=True
    elif defect=='count':r['expected_recognized_device_count']=12
    else:r['omitted_marker_stage']=2
    current['assessment']=subject.base.reader.assess(oracle,current['saved_inventory'],current['pin_observations'],local)
    assert subject.assess_joint_native(oracle,current,r)['expected_recognition_observed'] is False


def test_body_observations_are_not_old_route_partition_admission(source):
    r,_,oracle,_=source.op._render('new_joint','positive');current,_=current_for(oracle,r)
    summary=subject.assess_joint_native(oracle,current,r)
    assert summary['expected_recognition_observed'] is True and summary['observed_intrinsic_body_roles']
    assert summary['body_partition_equivalence']=='NOT_ESTABLISHED' and summary['body_access_qualified'] is False
    assert summary['raw_saved_replay_status']=='NOT_ESTABLISHED' and summary['retired_route_connectivity']=='NOT_APPLICABLE_TO_NEW_PLACEMENT'
    assert summary['extracted_spiral_impedance'] is None and summary['rf_qualified'] is False


@pytest.mark.parametrize('defect',['subgrid','missing_pin','wrong_marker','changed_source','duplicate_artifact','closed'])
def test_source_and_operation_lifetime_fail_closed(source,tmp_path,defect):
    if defect=='subgrid':source.joint['terminals'][0]['polygon_um'][0][0]+=.001
    elif defect=='missing_pin':source.joint['terminals'].pop()
    elif defect=='wrong_marker':source.marker.write_text('ind_drw = get_polygons(999,0)\n',encoding='utf-8')
    elif defect=='changed_source':(source.root/'historical-intended.sp').write_bytes(b'changed')
    elif defect=='closed':source.op._closed=True
    else:source.op.build(tmp_path/'first',artifact_id='dup',case='positive')
    with pytest.raises(ValueError):source.op.build(tmp_path/'out',artifact_id='dup' if defect=='duplicate_artifact' else 'fresh',case='omit_stage1_IND')
    assert not (tmp_path/'out').exists()


def test_profile_mismatch_refused_before_prepare_without_native_launch(source,tmp_path,monkeypatch):
    out=tmp_path/'source';source.op.build(out,artifact_id='new_positive')
    monkeypatch.setattr(subject.base.extraction_request,'prepare',lambda *a,**k:pytest.fail('Foreign profile may not prepare'))
    with pytest.raises(ValueError,match='profile'):source.op.prepare_native(out,tmp_path/'native',profile={'profile_id':'foreign'})
    assert not (tmp_path/'native').exists()


@pytest.mark.parametrize('defect',['artifact','component','dbu','top','families','revision','context','layout','circuit','job','plan_request','profile'])
def test_actual_reader_request_binding_rejects_retired_or_foreign_proof(source,tmp_path,defect):
    record,_,_,_=source.op._render('new_positive','positive');root=tmp_path/'job'
    request=dict(geometry_artifact_id=record['artifact_id'],component_id='pa_ch_00',dbu_um=.001,
        top_cell=subject.base.source.TOP,required_families=deepcopy(subject.base.reader.FAMILIES),
        source_binding=deepcopy(record['source_binding']),context=subject._joint13_native_context(record),
        inputs={'layout':{'source_path':str(source.root/subject.JOINT_GDS)},
                'intended':{'source_path':str(source.root/subject.JOINT_REFERENCE)}})
    profile={'profile_id':'actual_admitted_fixture'}
    plan=dict(job_dir=str(root),request=deepcopy(request),profile=deepcopy(profile))
    subject._joint13_request_bound(record,request,plan,root,source.root,profile)
    if defect=='artifact':request['geometry_artifact_id']='old_matching'
    elif defect=='component':request['component_id']='pa_ch_01'
    elif defect=='dbu':request['dbu_um']=.005
    elif defect=='top':request['top_cell']='foreign'
    elif defect=='families':request['required_families'].pop()
    elif defect=='revision':request['source_binding']['design_revision_id']='rev_old'
    elif defect=='context':request['context']['joint_bias_feed']['case']='omit_stage1_IND'
    elif defect=='layout':request['inputs']['layout']['source_path']=str(source.root/'retired.gds')
    elif defect=='circuit':request['inputs']['intended']['source_path']=str(source.root/'historical-intended.sp')
    elif defect=='job':plan['job_dir']=str(root/'foreign')
    elif defect=='profile':plan['profile']['profile_id']='foreign'
    else:plan['request']['foreign']='injected'
    if defect not in ('job','profile','plan_request'):plan['request']=deepcopy(request)
    with pytest.raises(ValueError):subject._joint13_request_bound(record,request,plan,root,source.root,profile)


def test_prepare_uses_only_structural_reference_and_current_transformed_oracle(source,tmp_path,monkeypatch):
    out=tmp_path/'case';record=source.op.build(out,artifact_id='new_case',case='omit_stage2_IND')
    calls=[]
    monkeypatch.setattr(subject,'_joint13_profile_capture',lambda witness,profile:calls.append('capture_profile'))
    def prepare(layout,intended,**kwargs):
        assert (layout,intended)==(subject.JOINT_GDS,subject.JOINT_REFERENCE)
        assert kwargs['source_binding']==source.joint['source_binding'] and kwargs['geometry_artifact_id']=='new_case'
        assert kwargs['context']==subject._joint13_native_context(record)
        assert kwargs['context']['mode']=='component_local_with_parent_obligations'
        assert kwargs['context']['parent_obligations'] and 'all_prior_routes_retired_for_new_placement' in kwargs['context']['parent_obligations']
        Path(kwargs['destination']).mkdir();calls.append('prepare');return {'fixture_request_only':True}
    monkeypatch.setattr(subject.base.extraction_request,'prepare',prepare)
    assert source.op.prepare_native(out,tmp_path/'native',profile=source.op._profile)=={'fixture_request_only':True}
    expected=subject.yaml_io.read_yaml(tmp_path/'native/source-expectation.yaml')
    assert expected['expected_device_count']==12 and subject.IDS[1] not in {d['id'] for d in expected['devices']}
    assert calls==['capture_profile','prepare']


def test_same_size_source_change_during_read_invalidates_operation(source,tmp_path,monkeypatch):
    out=tmp_path/'case';source.op.build(out,artifact_id='new_case')
    def inspect(op,*args):
        path=source.root/'historical-intended.sp';path.write_bytes(b'X'*len(path.read_bytes()))
        return {'synthetic_result':'must_not_escape'}
    monkeypatch.setattr(subject,'_joint13_inspect_current',inspect)
    with pytest.raises(ValueError):source.op.inspect_native(tmp_path/'native',out)
    assert source.op._closed is True
    with pytest.raises(ValueError,match='closed'):source.op.verify(out)


@pytest.mark.parametrize('entry',['check','build'])
@pytest.mark.parametrize('failure',[ValueError,InterruptedError])
def test_initial_owner_failure_permanently_closes_local_operation(source,tmp_path,monkeypatch,entry,failure):
    """Restoring a synthetic parent cannot revive this operation after failure."""
    out=tmp_path/'must_not_publish';original=source.op._owner.check
    def stop():raise failure('synthetic owner currentness or cancellation')
    monkeypatch.setattr(source.op._owner,'check',stop)
    with pytest.raises(failure,match='synthetic owner'):
        if entry=='check':source.op.check()
        else:source.op.build(out,artifact_id='new_case')
    assert source.op._closed is True and not out.exists()
    monkeypatch.setattr(source.op._owner,'check',original)
    with pytest.raises(ValueError,match='closed'):source.op.check()
    with pytest.raises(ValueError,match='closed'):source.op.build(out,artifact_id='new_case')
    assert not out.exists()


def test_source_metal_isolation_uses_full_islands_not_pin_labels(source):
    import pya
    record,_,oracle,_=source.op._render('new_positive','positive')
    row=next(r for r in oracle['devices'] if r['family']=='rhigh')
    source.layout.cell(row['id']).shapes(source.layout.layer(8,0)).insert(pya.Box(38,38,152,72))
    with pytest.raises(ValueError,match='share hard metal'):subject._joint13_hard_faces(source.layout,oracle['devices'])


def test_private_reader_checks_case_ancestors_before_capture(source,tmp_path,monkeypatch):
    out=tmp_path/'case';source.op.build(out,artifact_id='new_case');assert source.op.verify(out)
    plain=source.op._witness._plain;seen=[]
    def guarded(path):
        seen.append(path)
        if path==tmp_path:raise ValueError('synthetic ancestor reparse')
        return plain(path)
    monkeypatch.setattr(source.op._witness,'_plain',guarded)
    with pytest.raises(ValueError,match='ancestor reparse'):source.op.verify(out)
    assert tmp_path in seen and source.op._closed is True


@pytest.mark.parametrize('defect',['none','missing_case','aliased_path','wrong_case','failed_control','duplicate_request',
    'wrong_rule_source','wrong_profile','wrong_revision','failed_rules','changed_retained_result'])
def test_three_fresh_native_cases_and_selected_rules_are_all_required(source,tmp_path,monkeypatch,defect):
    """Native IO synthetic, real case-group source/rule binding is exercised."""
    source_cases={c:tmp_path/('source_'+c) for c in subject.JOINT_NATIVE_CASES}
    native_cases={c:tmp_path/('native_'+c) for c in subject.JOINT_NATIVE_CASES}
    values={}
    for case in subject.JOINT_NATIVE_CASES:
        record,_,oracle,_=source.op._render('new_'+case,case);current,_=current_for(oracle,record)
        current['request_binding'].update(request_id='r_'+case,attempt_id='a_'+case,nonce='n_'+case)
        values[case]=dict(source=record,observation=current,summary=subject.assess_joint_native(oracle,current,record))
    rules=tmp_path/'rules';rules.mkdir();deck=tmp_path/'deck';deck.mkdir();(deck/'rules.rb').write_text('synthetic')
    tech=tmp_path/'tech.json';tech.write_text('{}');versions=tmp_path/'versions';versions.write_text('synthetic')
    plan=dict(job_dir=str(rules),rule_set='main_core',scope='rfic_component',
        source_layout=str(source_cases['positive']/subject.JOINT_GDS),top_cell=subject.base.source.TOP,
        profile=deepcopy(source.op._profile),source_binding=dict(values['positive']['source']['source_binding'],
            artifact_id=values['positive']['source']['artifact_id'],component_id='pa_ch_00'),
        source_deck=str(deck),source_technology=str(tech),source_versions=str(versions))
    result=dict(execution_status='PROCESS_COMPLETED',rule_status='NO_VIOLATIONS_IN_SELECTED_SCOPE',violation_count=0)
    if defect=='missing_case':native_cases.pop(subject.JOINT_NATIVE_CASES[-1])
    elif defect=='aliased_path':native_cases[subject.JOINT_NATIVE_CASES[-1]]=native_cases['positive']
    elif defect=='wrong_case':values[subject.JOINT_NATIVE_CASES[-1]]['source']['case']='positive'
    elif defect=='failed_control':values[subject.JOINT_NATIVE_CASES[-1]]['summary']['expected_recognition_observed']=False
    elif defect=='duplicate_request':values[subject.JOINT_NATIVE_CASES[-1]]['observation']['request_binding']['request_id']='r_positive'
    elif defect=='wrong_rule_source':plan['source_layout']=str(source_cases[subject.JOINT_NATIVE_CASES[-1]]/subject.JOINT_GDS)
    elif defect=='wrong_profile':plan['profile']['profile_id']='foreign'
    elif defect=='wrong_revision':plan['source_binding']['design_revision_id']='old'
    elif defect=='failed_rules':result['violation_count']=1
    subject.yaml_io.write_yaml(rules/'process-rule-plan.yaml',plan)
    subject.yaml_io.write_yaml(rules/'process-rule-result.yaml',result)
    witness=subject.base.reader._Witness();calls=[]
    class Operation:
        _witness=witness;_profile=source.op._profile
        def check(self):witness.current()
        def inspect_native(self,job,root):
            case=next(c for c in subject.JOINT_NATIVE_CASES if root==source_cases[c]);calls.append(case)
            assert job==native_cases[case];return deepcopy(values[case])
    @contextmanager
    def operation(*a,**k):
        yield Operation();witness.current()
    monkeypatch.setattr(subject,'_joint13_native_operation',operation)
    from metaclaw_solvers.rfic_array import process_rule_check
    monkeypatch.setattr(process_rule_check,'collect',lambda p:dict(result,violation_count=99) if defect=='changed_retained_result' else deepcopy(result))
    if defect=='none':
        value=subject.inspect_joint_native_cases(source.root,source_cases=source_cases,native_cases=native_cases,selected_rule_root=rules)
        assert calls==list(subject.JOINT_NATIVE_CASES) and value['recognition_controls_established'] is True
        assert value['marker_control_is_metal_open'] is False and value['body_access_qualified'] is False
    else:
        with pytest.raises(ValueError):subject.inspect_joint_native_cases(source.root,source_cases=source_cases,native_cases=native_cases,selected_rule_root=rules)
