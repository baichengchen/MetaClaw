"""Synthetic81 saved IO/geometry boundaries only; root executes, no native run."""
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
from metaclaw_core import yaml_io

from metaclaw_solvers.rfic_array import channel_pa_native as subject


def polygon(x,y=0,w=1000):
    return dict(outer_dbu=[[x,y],[x+w,y],[x+w,y+w],[x,y+w]],holes_dbu=[])


def region(identity,net,symbol,poly):
    return dict(id=identity,net_id=net,native_layer_symbol=symbol,polygons=[deepcopy(poly)],
        coordinate_frame='NATIVE_NET_CIRCUIT_LOCAL',dbu_um=.001)


def binding(prefix,top,artifact,profile,component):
    return dict(request_id=prefix+'_request',attempt_id=prefix+'_attempt',nonce=prefix+'_nonce',
        profile_id=profile,source_revision_id='revision8',geometry_artifact_id=artifact,
        component_id=component,top_cell=top,dbu_um=.001)


def normalized(request):
    return dict(execution=dict(status='completed',exit_code=0),recognition=dict(status='complete'),
        comparison=dict(status='not_requested'),process_rules=dict(status='not_requested'),reduction_map=[],
        physical_qualified=False,rf_qualified=False,diagnostics=[
            dict(code='NATIVE_DOMAIN_IDENTITY_UNAVAILABLE',detail='Terminal support queries do not establish semiconductor domain identity or body access'),
            dict(code='PARENT_CONTEXT_UNCLOSED',obligations=deepcopy(request['context']['parent_obligations']))])


@pytest.mark.parametrize('change',[None,'missing','duplicate','obligations','extra_field','failure','parent_extra',
    'qualified','bool_exit','reduction','comparison','extra_diagnostic'])
def test_actual_normalizer_parent_diagnostic_shape_is_required_not_removed(change):
    request=dict(context=dict(parent_obligations=['SUPPLY_UNRESOLVED','BODY_UNQUALIFIED']))
    result=normalized(request);subject._recognition_result(result,request)
    if change is None:return
    row=result['diagnostics'][-1]
    if change=='missing':result['diagnostics'].pop()
    elif change=='duplicate':result['diagnostics'].append(deepcopy(row))
    elif change=='obligations':row['obligations'].pop()
    elif change=='extra_field':row['physical_qualified']=True
    elif change=='parent_extra':result['diagnostics'].append(dict(code='PARENT_CONTEXT_UNCLOSED',obligations=['different']))
    elif change=='failure':result['recognition']['status']='incomplete'
    elif change=='qualified':result['physical_qualified']=True
    elif change=='bool_exit':result['execution']['exit_code']=False
    elif change=='reduction':result['reduction_map']=['simplified']
    elif change=='comparison':result['comparison']['status']='passed'
    else:result['diagnostics'].append(dict(code='UNCONNECTED_RECOGNIZED_TERMINAL',role='B'))
    with pytest.raises(ValueError):subject._recognition_result(result,request)


def terminal(identity,role,layer,poly):
    ring=[[v*.001 for v in p] for p in poly['outer_dbu']]
    return dict(id=identity+'.'+role,device_id='pa_ch_00.'+identity,terminal=role,layer=layer,
        polygon_um=ring,holes_um=[],anchor_um=[sum(p[i] for p in ring)/4 for i in (0,1)])


def native_fixture(case='positive'):
    """Actual reader APIs over explicit fake saved inventory/polygons, no PDK."""
    pytest.importorskip('pya')
    old_binding=binding('parent','OLD70','parent70','v3','ch_00')
    pa_binding=binding('pa','OLD11','access435','v2','pa_ch_00')
    current_binding=binding('combined_'+case,subject.source.TOP,'combined_'+case,'v3','ch_00')
    parent_devices=[];parent_regions=[];all_devices=[];target=[];pa_devices=[];pa_regions=[];observations=[]
    oldpins={};source_devices=[];matches=[]
    for i,role in enumerate('DGS'):
        p=polygon(i*2000,-10000)
        parent_regions.append(region('old70_'+role,'old70_'+role,'metal1_con',p))
        target.append(region('new70_'+role,'new70_'+role,'metal1_con',p))
    parent_regions.append(region('old70_rf','old70_D','metal3_con',polygon(0,5000)))
    target.append(region('new70_rf','new70_D','metal3_con',polygon(0,5000)))
    for i in range(70):
        d=dict(id='old70_'+str(i),family='sg13_lv_nmos',parameters=[dict(name='W',value=1.,unit='um'),dict(name='rfmode',value=1.,unit=None)],
            terminals=[dict(role=r,net_id='old70_'+r) for r in 'DGSB'])
        parent_devices.append(d);new=deepcopy(d);new['id']='new70_'+str(i)
        for t in new['terminals']:t['net_id']='new70_'+t['role']
        all_devices.append(new)
    families=['cap_cmim']*5+['npn13G2']*2+['rhigh']*2+['inductor']*2
    input_old=None;input_new='new70_D' if case=='positive' else 'newpa_input'
    faces={}
    for i,family in enumerate(families):
        identity='sourcePA'+str(i);saved_id='savedPA'+str(i);x=10000+i*6000
        roles=list(subject.pa.ALL_ROLES[family]);body={'npn13G2':'S','rhigh':'rhigh_sub','inductor':'inductor_sub'}.get(family)
        physical=[r for r in roles if r!=body];pins=[];terms=[]
        for j,role in enumerate(roles):
            old='pa'+str(i)+'_'+role;new='new_'+old
            if i==j==0:input_old=old;new=input_new
            terms.append(dict(role=role,net_id=old))
            if role==body:continue
            layer=('TopMetal1' if j==0 else 'Metal5') if family=='cap_cmim' else ('TopMetal2' if family=='inductor' else 'Metal1')
            poly=polygon(x+j*1500);pin=terminal(identity,role,layer,poly)
            pins.append(dict(native_role=role,terminal=pin))
            symbol='ind_pin' if family=='inductor' else subject.pa.METALS[layer]
            pa_regions.append(region('old_'+pin['id'],old,symbol,poly))
            target.append(region('new_'+pin['id'],new,symbol,poly))
            oldpins[pin['id']]=dict(full_pin_net_ids=[old],anchor_net_ids=[old],anchor_status='STRICT_INTERIOR_ONE_NATIVE_NET',source_terminal=deepcopy(pin))
            observations.append(dict(device_id=saved_id,terminal_role=role,net_id=new,
                database_id=current_binding['attempt_id']+'.saved_readback',dbu_um=.001,circuit_id='c0',
                occurrence_path=subject.source.TOP,coordinate_frame='NATIVE_NET_CIRCUIT_LOCAL',
                additional_transform='IDENTITY',retrieval_method='LayoutToNetlist.shapes_of_terminal',physical_open_inferred=False,
                query_status='OBSERVED',regions=[dict(native_layer_index=0,native_layer_name='private_role',polygons=[deepcopy(poly)])]))
            faces[(i,j)]=(pin,old,new)
        wanted=dict(id=identity,family=family,parameters={'L':dict(value=1.,unit='um')},all_roles=roles,
            source_bbox_dbu=[x-100,-100,x+5000,1100],pins=pins,interchangeable_ends=family in ('rhigh','inductor'))
        source_devices.append(wanted)
        d=dict(id='oldPA'+str(i),family=family,parameters=[dict(name='L',value=1.,unit='um')],terminals=terms)
        pa_devices.append(d);matches.append(dict(source_occurrence_id=identity,native_device_ids=[d['id']]))
        new=deepcopy(d);new['id']=saved_id;new['raw_locator']=dict(circuit_id='c0',circuit_name=subject.source.TOP)
        for t in new['terminals']:t['net_id']=input_new if t['net_id']==input_old else 'new_'+t['net_id']
        all_devices.append(new)
    pin,old,new=faces[(0,0)];landing=dict(pin,id=subject.access.LANDING,terminal='external_input_face',gds_layer=126,datatype=0,
        evidence=dict(kind='generated_external_metal_face',generator_version=subject.access.VERSION,
            source_terminal_id=subject.access.SOURCE,compact_device_terminal=False),
        circuit_binding=dict(device='input_access',pin='external',net='RF_IN',physical_net_verified=False),**subject.access._claims())
    def face(pair,identity):
        pin,old,_=faces[pair];return dict(support_status='OBSERVED',full_pin_net_ids=[old],source_terminal=dict(pin,id=identity))
    report=dict(request_binding=pa_binding,saved_inventory=dict(devices=pa_devices),native_contact_regions=pa_regions,
        pin_observations=oldpins,assessment=dict(status='PASS',occurrence_matches=matches),
        input_observation=dict(support_status='OBSERVED',full_pin_net_ids=[input_old],source_terminal=landing),
        output_observation=face((4,1),'pa_output'),prior_emitter_landings={'1':face((5,2),'emitter1'),'2':face((6,2),'emitter2')})
    parent_report=dict(request_binding=old_binding,saved_inventory=dict(devices=parent_devices),native_regions=parent_regions)
    oracle=dict(source_dbu_um=.001,artifact_id=current_binding['geometry_artifact_id'],expected_device_count=11,devices=source_devices)
    shapes=[];cuts={}
    masks={'Metal3':'gds:30:0','Metal4':'gds:50:0','Metal5':'gds:67:0','TopMetal1':'gds:126:0',
        'Via3':'gds:49:0','Via4':'gds:66:0','TopVia1':'gds:125:0'}
    for i,(name,layer) in enumerate(masks.items()):
        poly=polygon(100000+i*2000)
        shape=dict(id='phase_to_pa.stack.'+name+'.0',layer_id=layer,
            outer_um=[[v*.001 for v in p] for p in poly['outer_dbu']],holes_um=[])
        shapes.append(shape)
        if name in subject.CUTS:cuts[subject.CUTS[name]]=[] if case!='positive' and name=='Via3' else [poly]
        else:target.append(region('route_'+name,'new70_D' if name=='Metal3' else input_new,subject.METALS[layer],poly))
    omitted=next(s for s in shapes if s['id'].startswith('phase_to_pa.stack.Via3.'))
    record=dict(schema=subject.source.SCHEMA,version=subject.source.VERSION,case=case,expected_device_count=81,dbu_um=.001,
        artifact_id=current_binding['geometry_artifact_id'],original_parent_profile=dict(profile_id='v3'),source_binding=dict(design_revision_id='revision8'),
        source_profile_bridge=dict(parent_profile_id='v3',pa_profile_id='v2',native_qualification_inherited=False),
        source_request_bindings=[old_binding,pa_binding],occurrences=[dict(component_id=cid,rotation_deg=0,mirror=False,scale=1,
            translation_dbu=[0,0],translation_um=[0.,0.]) for cid in ('phase_driver_decoder','private_pa')],
        source_interfaces=dict(parent_native_support=[dict(net_ids=['old70_D']),dict(net_ids=['old70_D'])]),
        route=dict(status='screened_private_phase_to_pa_source',positive_polygons=shapes,
            new_polygons=deepcopy(shapes if case=='positive' else [s for s in shapes if s!=omitted]),
            omitted_polygon=None if case=='positive' else deepcopy(omitted)))
    saved=dict(database_id=current_binding['attempt_id']+'.saved_readback',top_cell=subject.source.TOP,dbu_um=.001,
        circuits=[dict(id='c0',name=subject.source.TOP)],layers=[dict(index=0,name='private_role')],
        devices=all_devices,terminal_observations=observations)
    current=dict(request_binding=current_binding,saved_inventory=saved,native_regions=target,cut_regions=cuts,
        unavailable_queries=[],inductor_support=dict(symbols=['ind_pin'],status='ADMITTED',source_family='inductor',
            source_generator='inductor2',semantic_port_not_hard_metal=True))
    return record,parent_report,report,current,oracle


@pytest.mark.parametrize('case',subject.source.CASES)
def test_complete_disjoint81_real_geometry_association_and_causal_partition(case):
    args=native_fixture(case);before=deepcopy(args);result=subject.assess_native(*args)
    assert result['expected_topology_observed'],result
    assert result['device_count']==81 and result['phase_to_pa_same_saved_net'] is (case=='positive')
    derived=result['pa_derived_slice'];assert len(derived['selected_device_ids'])==11 and len(derived['residual_device_ids'])==70
    assert not set(derived['selected_device_ids'])&set(derived['residual_device_ids'])
    assert derived['database_id']==args[3]['saved_inventory']['database_id'] and derived['independent_extraction'] is False
    assert all(result[k] is False for k in subject._claims() if k not in ('reference_terminal_id','extracted_impedance'))
    assert args==before


@pytest.mark.parametrize('change',['missing','duplicate','substituted_family','pa_parameter','mos_parameter','rfmode','duplicate_role',
    'locality','locality_provenance','locality_missing','pin_hole','pin_partial','semantic_missing','semantic_hard_metal',
    'parent_hole','parent_split','old_pa_route_lost','cross_extra','positive_split','cut_missing','other_cut_missing',
    'query_unavailable','body_merge','body_split','wrong_profile','old_attempt','wrong_artifact','wrong_grid','wrong_database',
    'shift','source_case','control_changed_mask'])
def test_counts_cannot_admit_changed_material_devices_body_or_identity(change):
    args=list(native_fixture());assert subject.assess_native(*args)['expected_topology_observed']
    record,parent,old,current,oracle=args;saved=current['saved_inventory'];devices=saved['devices'];regions=current['native_regions']
    if change=='missing':devices.pop()
    elif change=='duplicate':devices[-1]['id']=devices[-2]['id']
    elif change=='substituted_family':devices[-1]['family']='rhigh'
    elif change=='pa_parameter':devices[-1]['parameters'][0]['value']=2.
    elif change=='mos_parameter':devices[0]['parameters'][0]['value']=2.
    elif change=='rfmode':devices[0]['parameters'][1]['value']=0.
    elif change=='duplicate_role':devices[-1]['terminals'].append(deepcopy(devices[-1]['terminals'][0]))
    elif change=='locality':saved['terminal_observations'][0]['regions'][0]['polygons'][0]['outer_dbu'][0][0]-=10000
    elif change=='locality_provenance':saved['terminal_observations'][0]['additional_transform']='INFERRED'
    elif change=='locality_missing':saved['terminal_observations'].pop(0)
    elif change=='pin_hole':regions[4]['polygons'][0]['holes_dbu']=[[[10020,20],[10040,20],[10040,40],[10020,40]]]
    elif change=='pin_partial':regions[4]['polygons'][0]['outer_dbu'][0][0]+=1
    elif change=='semantic_missing':current['native_regions']=[r for r in regions if r['native_layer_symbol']!='ind_pin']
    elif change=='semantic_hard_metal':
        for row in regions:
            if row['native_layer_symbol']=='ind_pin':row['native_layer_symbol']='topmetal2_con'
    elif change=='parent_hole':regions[0]['polygons'][0]['holes_dbu']=[[[20,-9980],[40,-9980],[40,-9960],[20,-9960]]]
    elif change=='parent_split':regions[1]['net_id']=regions[0]['net_id']
    elif change=='old_pa_route_lost':old['native_contact_regions'].append(region('prior_route','pa0_mim_top','topmetal1_con',polygon(200000)))
    elif change=='cross_extra':
        original=devices[71]['terminals'][0]['net_id']
        for row in regions:
            if row['net_id']==original:row['net_id']='new70_G'
        devices[71]['terminals'][0]['net_id']='new70_G'
        for row in saved['terminal_observations']:
            if row['net_id']==original:row['net_id']='new70_G'
    elif change=='positive_split':record['case']='missing_via3'
    elif change=='cut_missing':current['cut_regions']['via3_drw']=[]
    elif change=='other_cut_missing':current['cut_regions']['via4_drw']=[]
    elif change=='query_unavailable':current['unavailable_queries']=['unknown cut']
    elif change=='body_merge':devices[75]['terminals'][-1]['net_id']='new70_D'
    elif change=='body_split':
        old['saved_inventory']['devices'][6]['terminals'][-1]['net_id']=old['saved_inventory']['devices'][5]['terminals'][-1]['net_id']
    elif change in ('wrong_profile','old_attempt','wrong_artifact','wrong_grid'):
        key={'wrong_profile':'profile_id','old_attempt':'attempt_id','wrong_artifact':'geometry_artifact_id','wrong_grid':'dbu_um'}[change]
        current['request_binding'][key]=parent['request_binding'][key] if change=='old_attempt' else ('bad' if key!='dbu_um' else .005)
    elif change=='wrong_database':saved['database_id']='forged'
    elif change=='shift':record['occurrences'][1]['translation_dbu']=[1,0];record['occurrences'][1]['translation_um']=[.001,0.]
    elif change=='source_case':record['case']='invented'
    else:record['route']['new_polygons'].pop()
    result=subject.assess_native(*args);assert not result['expected_topology_observed'],(change,result)


def test_negative_control_cannot_retain_cut_or_relabel_just_one_endpoint():
    for change in ('retained_cut','joined','lost_upper_material'):
        args=native_fixture('missing_via3');assert subject.assess_native(*args)['expected_topology_observed']
        record,parent,old,current,oracle=args
        if change=='retained_cut':current['cut_regions']['via3_drw']=[polygon(108000)]
        elif change=='joined':
            for row in current['native_regions']:
                if row['net_id']=='newpa_input':row['net_id']='new70_D'
        else:current['native_regions']=[r for r in current['native_regions'] if r['id']!='route_Metal4']
        assert not subject.assess_native(*args)['expected_topology_observed']


def test_existing56_and70_population_contract_is_not_broadened():
    with pytest.raises(ValueError,match='Only reviewed'):subject.parent._primitive_correspondence({},dict(devices=[]),expected_count=81)


def test_translation_uses_exact_source_oracle_not_saved_coordinate_guess(monkeypatch):
    record,_,_,_,oracle=native_fixture();old=deepcopy(oracle);old['source_dbu_um']=.005
    for device in old['devices']:device['source_bbox_dbu']=[v//5 for v in device['source_bbox_dbu']]
    snapshot=dict(source=dict(schema=subject.access.SCHEMA,version=subject.access.VERSION,case='positive'))
    owner=SimpleNamespace(snapshot=snapshot,pa=SimpleNamespace(_owner=SimpleNamespace(_original={'synthetic_recipe':True})))
    monkeypatch.setattr(subject.access,'_expectation',lambda *a:dict(primitives=deepcopy(old)))
    record['occurrences'][1].update(translation_dbu=[300000,150000],translation_um=[300.,150.])
    result=subject._oracle(owner,record)
    assert result['source_dbu_um']==.001 and result['devices'][0]['source_bbox_dbu'][0]==309900
    assert result['devices'][0]['pins'][0]['terminal']['polygon_um'][0]==[310.,150.]
    assert old['devices'][0]['pins'][0]['terminal']['polygon_um'][0]==[10.,0.]
    snapshot['source']['version']='newer447'
    with pytest.raises(ValueError,match='older'):subject._oracle(owner,record)


def operation_fixture(tmp_path,monkeypatch):
    from metaclaw_solvers.rfic_array.extraction_profile import CONTROL_FAMILY_POLICY, families_for_policy
    root=tmp_path/'source';root.mkdir();(root/subject.source.GDS).write_bytes(b'SYNTHETIC GDS ONLY')
    (root/'intended-parent.cir').write_bytes(b'ORIGINAL CIRCUIT')
    args=native_fixture();record,parent,old,current,oracle=args;w=subject.parent._InspectionInputs();w.tree(root)
    profile=dict(profile_id='v3',families=families_for_policy(CONTROL_FAMILY_POLICY));checks=[]
    owner=SimpleNamespace(ctx=SimpleNamespace(inputs=w,profile=profile),parent_report=parent,
        snapshot=dict(native_readbacks={'positive':{'observation':old}}),
        pa=SimpleNamespace(_owner=SimpleNamespace(_witness=subject.pa._Witness())))
    owner.check=lambda:(checks.append('current'),w.current())
    owner.verify=lambda p:deepcopy(record)
    monkeypatch.setattr(subject,'_oracle',lambda *a:deepcopy(oracle))
    monkeypatch.setattr(subject.source.access,'_safe_outputs',lambda *a:None)
    monkeypatch.setattr(subject.metal.base,'_destination',lambda p,w:Path(p))
    def prepare(*a,**k):
        out=Path(k['destination']);out.mkdir();(out/'inputs').mkdir()
        request=deepcopy(current['request_binding']);request.update(required_families=subject.FAMILIES,
            context=deepcopy(k['context']),source_binding=deepcopy(k['source_binding']),inputs={
                'layout':dict(source_path=str(root/subject.source.GDS)),
                'intended':dict(source_path=str(root/'intended-parent.cir'))})
        for name,original in [('layout.gds',subject.source.GDS),('intended.cir','intended-parent.cir')]:
            (out/'inputs'/name).write_bytes((root/original).read_bytes())
        yaml_io.write_yaml(out/'request.yaml',request,overwrite=False);return request
    monkeypatch.setattr(subject.extraction_request,'prepare',prepare)
    return root,owner,checks,record,profile


def test_preparation_holds_owner_checks_exact_captured_sources_and_no_native_dispatch(tmp_path,monkeypatch):
    root,owner,checks,record,profile=operation_fixture(tmp_path,monkeypatch)
    op=subject._Operation(owner);out=tmp_path/'native';result=op.prepare_native(root,out,profile=profile)
    assert result['geometry_artifact_id']==record['artifact_id'] and len(checks)>=3
    assert (out/'source-expectation.yaml').exists() and out not in owner.ctx.inputs.trees
    assert set(p.relative_to(out).as_posix() for p in owner.ctx.inputs.files if p.is_relative_to(out))=={
        'request.yaml','source-expectation.yaml','inputs/layout.gds','inputs/intended.cir'}


@pytest.mark.parametrize('change',['wrong_profile','blocked','captured_mutation','publication_mutation','reused_destination'])
def test_prepare_failure_closes_operation_and_never_accepts_recapture(tmp_path,monkeypatch,change):
    root,owner,checks,record,profile=operation_fixture(tmp_path,monkeypatch);op=subject._Operation(owner);out=tmp_path/'native'
    if change=='wrong_profile':profile={'profile_id':'other'}
    elif change=='blocked':record['route']['status']='blocked'
    elif change=='captured_mutation':(root/subject.source.GDS).write_bytes(b'CHANGED')
    elif change=='reused_destination':out.mkdir()
    else:
        real=owner.ctx.inputs.add
        def capture(path):
            if Path(path)==out/'inputs/layout.gds':Path(path).write_bytes(b'UNADMITTED FIRST CAPTURE')
            return real(path)
        owner.ctx.inputs.add=capture
    with pytest.raises((ValueError,FileExistsError)):op.prepare_native(root,out,profile=profile)
    (root/subject.source.GDS).write_bytes(b'SYNTHETIC GDS ONLY')
    with pytest.raises(ValueError,match='closed'):op.check()


def test_operation_close_cancel_failure_and_independent_return_objects(tmp_path,monkeypatch):
    root,owner,checks,record,profile=operation_fixture(tmp_path,monkeypatch)
    @contextmanager
    def entered(**paths):yield owner
    monkeypatch.setattr(subject.source,'_operation',entered)
    with subject._operation() as op:
        result=op.prepare_native(root,tmp_path/'native',profile=profile);result['nonce']='caller edit';op.check()
        assert 'caller edit' not in op._requests
    with pytest.raises(ValueError,match='closed'):op.check()
    active=subject._Operation(owner)
    owner.check=lambda:(_ for _ in ()).throw(InterruptedError('cancelled'))
    with pytest.raises(InterruptedError):active.check()
    owner.check=lambda:None
    with pytest.raises(ValueError,match='closed'):active.check()


def test_distinct_case_native_identity_cannot_reuse_request_or_artifact(tmp_path,monkeypatch):
    _,owner,_,_,_=operation_fixture(tmp_path,monkeypatch);op=subject._Operation(owner)
    request=binding('one',subject.source.TOP,'artifact','v3','ch_00');op._identity(request,tmp_path/'one')
    for name in ('request_id','attempt_id','nonce','geometry_artifact_id'):
        other=binding('other',subject.source.TOP,'different','v3','ch_00');other[name]=request[name]
        with pytest.raises(ValueError,match='Independent'):op._identity(other,tmp_path/'two')


def inspection_fixture(tmp_path,monkeypatch):
    """Real owner/witness/request IO; only explicit synthetic external native IO."""
    import pya
    from metaclaw_core.rfdesign import extraction_evidence
    from metaclaw_solvers.rfic_array import extraction_queries
    root,owner,checks,record,profile=operation_fixture(tmp_path,monkeypatch)
    job=tmp_path/'native';op=subject._Operation(owner);request=op.prepare_native(root,job,profile=profile)
    # Preparation and independently saved reading are separate operation lives.
    op._closed=True;owner.ctx.inputs=subject.parent._InspectionInputs();owner.ctx.inputs.tree(root)
    owner.check=lambda:(checks.append('read-current'),owner.ctx.inputs.current())
    monkeypatch.setattr(owner.ctx.inputs,'profile',lambda p:None)
    (job/'native/deck').mkdir(parents=True);(job/'native/result.l2n').write_bytes(b'SYNTHETIC SAVED DB')
    yaml_io.write_yaml(job/'extraction-plan.yaml',dict(request=request,profile=profile,job_dir=str(job),command=['synthetic-owned']))
    yaml_io.write_yaml(job/'execution.yaml',dict(command=['synthetic-owned']))
    yaml_io.write_yaml(job/'result.yaml',normalized(request))
    (job/'native/raw-extraction.json').write_text('{"observation_scope":{"run_mode":"flat"}}')
    args=native_fixture();current=args[3];calls=[]
    monkeypatch.setattr(subject.extraction_request,'validate_staged',lambda request,job:calls.append('staged'))
    monkeypatch.setattr(subject.extraction_reconciliation,'_admitted_profile',lambda job,request:deepcopy(profile))
    monkeypatch.setattr(subject.pa,'_receipt',lambda job,request:dict(command=['synthetic-owned']))
    monkeypatch.setattr(extraction_evidence,'inspect_result',lambda *a,**k:calls.append('normalized'))
    monkeypatch.setattr(subject.extraction_backend,'collect',lambda *a,**k:calls.append('recollect'))
    monkeypatch.setattr(subject.database,'source_layer_bindings',lambda *a:{k:{} for k in subject.CUTS.values()})
    saved=deepcopy(current['saved_inventory']);saved['layers'] += [dict(index=i+1,name=s) for i,s in enumerate(subject.CUTS.values())]
    def inventory(*args,**kwargs):
        assert kwargs['families']==profile['families']
        calls.append('inventory');return deepcopy(saved)
    monkeypatch.setattr(subject.database,'inventory',inventory)
    monkeypatch.setattr(subject.database,'connection_rule_locators',lambda *a:[])
    monkeypatch.setattr(subject.database,'compare',lambda *a:dict(status='SYNTHETIC_SEPARATE_REPLAY'))
    monkeypatch.setattr(subject.pa,'inductor_port_support',lambda *a,**k:deepcopy(current['inductor_support']))
    monkeypatch.setattr(subject.queries,'_regions',lambda *a:deepcopy((current['native_regions'],[])))
    monkeypatch.setattr(subject.queries,'body_relations',lambda *a:dict(native_domain_identity='UNAVAILABLE',physical_qualified=False))
    class Native:
        def read_l2n(self,path):calls.append(('saved',path))
        def polygons_by_name(self,symbol):
            result=pya.Region()
            for polygon in current['cut_regions'][symbol]:result+=subject.pa._polygon_region(polygon)
            return result
    monkeypatch.setattr(pya,'LayoutToNetlist',Native)
    return root,job,owner,record,current,calls


def test_real_inspection_boundary_recollects_fresh_whole81_and_retains_database_identity(tmp_path,monkeypatch):
    root,job,owner,record,current,calls=inspection_fixture(tmp_path,monkeypatch)
    op=subject._Operation(owner);result=op.inspect_native(job,root)
    assert result['summary']['expected_topology_observed'],result['summary']
    assert calls.count('staged')==2 and calls.count('recollect')==calls.count('normalized')==1
    assert calls.count('inventory')==1
    assert sum(isinstance(x,tuple) and x[0]=='saved' for x in calls)==1
    assert result['observation']['strict_raw_saved_replay']['status']=='SYNTHETIC_SEPARATE_REPLAY'
    assert result['observation']['body_net_relations']['native_domain_identity']=='UNAVAILABLE'
    result['source']['case']='caller mutation';assert record['case']=='positive';op.check()


@pytest.mark.parametrize('change',['context','family','source','profile','plan_command','oracle','flat','late_database','late_member','receipt_replacement'])
def test_native_read_boundary_refuses_wrong_or_stale_actual_input_and_closes(tmp_path,monkeypatch,change):
    # Establish the same real reader boundary before injecting each defect,
    # using a separate owner/tree so the negative keeps its original failure seam.
    baseline_path=tmp_path/'baseline';baseline_path.mkdir()
    with monkeypatch.context() as baseline_patches:
        base_root,base_job,base_owner,_,_,base_calls=inspection_fixture(baseline_path,baseline_patches)
        baseline=subject._Operation(base_owner).inspect_native(base_job,base_root)
        assert baseline['summary']['expected_topology_observed'],baseline['summary']
        assert base_calls.count('inventory')==1
    root,job,owner,record,current,calls=inspection_fixture(tmp_path,monkeypatch)
    if change in ('context','family','source'):
        request=yaml_io.read_yaml(job/'request.yaml')
        if change=='context':request['context']['source_case']='missing_via3'
        elif change=='family':request['required_families']=request['required_families'][:-1]
        else:request['inputs']['layout']['source_path']=str(root/'another.gds')
        yaml_io.write_yaml(job/'request.yaml',request,overwrite=True)
    elif change=='profile':monkeypatch.setattr(subject.extraction_reconciliation,'_admitted_profile',lambda *a:dict(profile_id='foreign'))
    elif change=='plan_command':
        plan=yaml_io.read_yaml(job/'extraction-plan.yaml');plan['command']=['different'];yaml_io.write_yaml(job/'extraction-plan.yaml',plan,overwrite=True)
    elif change=='oracle':yaml_io.write_yaml(job/'source-expectation.yaml',dict(invented=True),overwrite=True)
    elif change=='flat':(job/'native/raw-extraction.json').write_text('{"observation_scope":{"run_mode":"hierarchical"}}')
    elif change=='receipt_replacement':
        # The receipt validator sees a transient successful replacement, but
        # the operation's captured original is a different/failed record.
        yaml_io.write_yaml(job/'execution.yaml',dict(command=['synthetic-owned'],status='FAILED'),overwrite=True)
    else:
        original=subject.queries._regions
        def mutate(*args):
            value=original(*args)
            calls.append(('injected',change))
            if change=='late_database':(job/'native/result.l2n').write_bytes(b'CHANGED SAVED DB')
            else:(job/'native/late-result.txt').write_text('new member')
            return value
        monkeypatch.setattr(subject.queries,'_regions',mutate)
    op=subject._Operation(owner)
    with pytest.raises((ValueError,FileNotFoundError)):op.inspect_native(job,root)
    if change in ('late_database','late_member'):
        assert calls.count('inventory')==1 and calls.count(('injected',change))==1
    owner.check=lambda:None
    with pytest.raises(ValueError,match='closed'):op.check()


def test_pair_reader_reimports_each_case_then_independent_positive_rules(tmp_path,monkeypatch):
    _,owner,_,_,_=operation_fixture(tmp_path,monkeypatch);op=subject._Operation(owner);calls=[];reports={};cases=[]
    for case in subject.source.CASES:
        args=native_fixture(case);record=args[0];summary=subject.assess_native(*args);assert summary['expected_topology_observed']
        for key in ('source_artifacts','source_interfaces','original_pa_profile','source_profile_bridge'):
            record.setdefault(key,{'same_retained':True})
        row=dict(source=record,observation=dict(request_binding=args[3]['request_binding']),summary=summary)
        location=tmp_path/case;reports[str(location)]=row;cases.append(dict(case=case,source_root=str(location),native_root=str(location)))
    op.inspect_native=lambda job,root:(calls.append(('case',str(job))) or deepcopy(reports[str(job)]))
    rule=tmp_path/'rules/process-rule-result.yaml';rule.parent.mkdir()
    yaml_io.write_yaml(rule.parent/'process-rule-plan.yaml',dict(profile=owner.ctx.profile));rule.write_text('synthetic rules')
    owner.ctx.inputs.rules=lambda p:owner.ctx.inputs.tree(p.parent)
    selected=dict(execution_status='PROCESS_COMPLETED',rule_status='NO_VIOLATIONS_IN_SELECTED_SCOPE',violation_count=0)
    def collect(path,**kwargs):calls.append(('rules',str(path)));assert kwargs['source_layout']==tmp_path/'positive'/subject.source.GDS;return deepcopy(selected)
    monkeypatch.setattr(subject.parent,'_collect_rule_result',collect)
    result=op.inspect_cases(cases,positive_rules=rule)
    assert [c[0] for c in calls]==['case','case','rules'] and result['selected_process']==selected
    # Fresh reports are recollected, never an externally passed verdict token.
    reports[str(tmp_path/'missing_via3')]['summary']['phase_to_pa_same_saved_net']=True
    with pytest.raises(ValueError,match='topology'):op.inspect_cases(cases,positive_rules=rule)
