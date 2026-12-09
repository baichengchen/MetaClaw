"""Portable synthetic association records. No PDK, raw files or native launch."""
from copy import deepcopy
import json
import pytest
from metaclaw_core import rfdesign
from metaclaw_core.rfdesign import circuit_diagnostic as c
from metaclaw_core.rfdesign.records import has_errors
from metaclaw_core.rfdesign.tests.test_circuit_development import supplied_development


def supplied_native_development():
    """Shared Python/TypeScript fixture; every path and observation is synthetic.

    Oracle dimensions/roles are authored independently here, not by the
    production native-assessment function. Caps A/P deliberately differ from
    source dimensions: those reported native values are explicitly unqualified.
    """
    project,entry=supplied_development();dev=entry['physical_development']
    dev['masters']['npn13G3']['source_parameters'].update(we='0.07u',le='0.9u')
    roles={'npn13G3':['C','B','E'],'CQ1':['mim_top','mim_btm'],'C13':['mim_top','mim_btm'],
           'R1':['rhigh_1','rhigh_2'],'LQ1':['inductor_1','inductor_2']}
    family={'npn13G3':'npn13G2','CQ1':'cap_cmim','C13':'cap_cmim','R1':'rhigh','LQ1':'inductor'}
    params={'npn13G3':{'we':(.07,'um'),'le':(.9,'um'),'Nx':(10.,'1'),'m':(1.,'1')},
        'CQ1':{'w':(5.,'um'),'l':(5.,'um'),'m':(1.,'1')},'C13':{'w':(8.,'um'),'l':(8.,'um'),'m':(1.,'1')},
        'R1':{'w':(2.,'um'),'l':(7.,'um'),'b':(0.,'1'),'ps':(0.,'um'),'m':(1.,'1')},
        'LQ1':{'w':(2.,'um'),'s':(2.,'um'),'d':(30.,'um'),'nr_r':(1.,'1')}}
    oracle=dict(artifact_id=dev['artifact_id'],source_binding=deepcopy(dev['source_binding']),source_dbu_um=.005,
        expected_device_count=10,devices=[],physical_qualified=False,body_access_qualified=False,rf_qualified=False)
    for i,o in enumerate(dev['occurrences']):
        name=o['master_id'];pins=[];master=dev['masters'][name];shift=o['translation_dbu']
        for j,p in enumerate(master['pins']):
            terminal=dict(id='pa_ch_00.'+o['id']+'.'+p['terminal'],device_id='pa_ch_00.'+o['id'],component_id='pa_ch_00',
                terminal=p['terminal'],layer=p['layer'],gds_layer=p['gds_layer'],datatype=p['datatype'],
                polygon_um=[[(v+shift[k])*.005 for k,v in enumerate(point)] for point in p['polygon_dbu']],
                circuit_binding=dict(device=o['id'],net=o['connections'][p['terminal']],physical_net_verified=False))
            pins.append(dict(terminal=terminal,native_role=roles[name][j]))
        all_roles=roles[name]+({'npn13G3':['S'],'R1':['rhigh_sub'],'LQ1':['inductor_sub']}.get(name,[]))
        oracle['devices'].append(dict(id=o['id'],family=family[name],parameters={k:dict(value=v,unit=u) for k,(v,u) in params[name].items()},
            all_roles=all_roles,source_bbox_dbu=[shift[0],0,shift[0]+100,100],pins=pins,interchangeable_ends=name in ('R1','LQ1')))
    pair={}
    for case in ('positive','omitted_c_int'):
        request=dict(request_id='synthetic_request_'+case,attempt_id='synthetic_attempt_'+case,nonce='synthetic_nonce_'+case,
            profile_id='synthetic_profile',source_revision_id=dev['source_binding']['design_revision_id'],
            geometry_artifact_id=dev['artifact_id']+('.omit_c_int' if case=='omitted_c_int' else ''),component_id='pa_ch_00',top_cell='TWO_CE_UNROUTED',dbu_um=.001)
        devices=[];nets=[];pins={};matches=[];local=[]
        for i,wanted in enumerate(oracle['devices']):
            missing=case=='omitted_c_int' and wanted['id']=='XC_INT';did='saved.c0.d'+str(i)
            if not missing:
                netnames=['saved.c0.n'+str(i*4+j) for j in range(len(wanted['all_roles']))]
                nets.extend(dict(id=n,name='',circuit_id='saved.c0') for n in netnames)
                native_params=[dict(name=k,**v) for k,v in wanted['parameters'].items()]
                if wanted['family']=='cap_cmim':native_params.extend([dict(name='A',value=17.,unit='um^2'),dict(name='P',value=19.,unit='um')])
                devices.append(dict(id=did,family=wanted['family'],name='',parameters=native_params,
                    terminals=[dict(role=r,net_id=n) for r,n in zip(wanted['all_roles'],netnames)],raw_locator=dict(circuit_id='saved.c0',circuit_name='TWO_CE_UNROUTED',device_id=i,source_name='',transform='r0 *1 0,0')))
            matches.append(dict(source_occurrence_id=wanted['id'],native_device_ids=[] if missing else [did]))
            for j,p in enumerate(wanted['pins']):
                t=p['terminal'];polygon=[[round(v/.001) for v in point] for point in t['polygon_um']]
                pins[t['id']]=dict(anchor_status='NO_OBSERVED_SUPPORT' if missing else 'STRICT_INTERIOR_ONE_NATIVE_NET',anchor_net_ids=[] if missing else [netnames[j]],
                    full_pin_net_ids=[] if missing else [netnames[j]],source_polygon_dbu=dict(outer_dbu=polygon,holes_dbu=[]),source_terminal=deepcopy(t),
                    physical_qualified=False,association_scope='SOURCE_FINITE_INDUCTOR_SEMANTIC_PORT' if wanted['family']=='inductor' else 'SOURCE_FINITE_NAMED_CONDUCTOR_PIN',
                    native_symbols=['SYNTHETIC_ONLY'],hard_conductor_access_verified=False)
        for i,w in enumerate(oracle['devices']):
            local.extend(dict(source_occurrence_id=w['id'],native_device_id=d['id'],contained=d['id']=='saved.c0.d'+str(i)) for d in devices)
        issues=[] if case=='positive' else ['DEVICE_COUNT_DIFFERS','SOURCE_DEVICE_ASSOCIATION:XC_INT']
        assessment=dict(status='PASS' if not issues else 'NOT_ESTABLISHED',issues=issues,occurrence_matches=matches,
            scope='Ten source recipe dimensions and full finite conductor-pin or inductor-semantic-port associations only',
            source_association_policy='saved-role-locality-and-source-finite-pin-or-semantic-port/2',unqualified_native_parameters=['cap_cmim.A','cap_cmim.P'],
            body_access_qualified=False,hard_interconnect_verified=False,full_lvs=False,process_drc=False,compact_circuit_equivalence=False,physical_qualified=False,rf_qualified=False)
        control=None
        if case=='omitted_c_int':
            remaining=deepcopy(assessment);remaining.update(status='PASS',issues=[],occurrence_matches=[m for m in matches if m['source_occurrence_id']!='XC_INT'])
            control=dict(status='EXPECTED_OMISSION_DETECTED',remaining_nine_assertion=remaining,removed_occurrence_id='XC_INT',
                scope='Whole-device omission detection only; not metal-open/body/RF qualification',physical_qualified=False)
        pair[case]=dict(schema=c.NATIVE_READBACK_SCHEMA,expectation=deepcopy(oracle),request_binding=request,
            execution_receipt=dict(request,source_binding=deepcopy(dev['source_binding']),producer='klayout_official_ihp',status='COLLECTED',exit_code=0,
                process_tree=dict(scope='windows_job_including_descendants',active_processes=0,root_exit_code=0)),assessment=assessment,
            saved_inventory=dict(database_id=request['attempt_id']+'.saved_readback',top_cell=request['top_cell'],dbu_um=.001,
                circuits=[dict(id='saved.c0',name=request['top_cell'],cell_index=0)],devices=devices,nets=nets,layers=[],terminal_observations=[],
                native_domain_identity='UNAVAILABLE',body_path_query_plan=[],body_terminal_net_observations=[],body_net_regions=[],physical_qualified=False),
            control_assertion=control,strict_raw_saved_replay=dict(inventory_relation='NOT_ESTABLISHED',terminal_support_relation='NOT_ESTABLISHED',issues=['SYNTHETIC_UNAUTHENTICATED'],
                native_locator_identity_established=False,native_domain_identity_established=False,physical_qualified=False,alias_policy='Synthetic no aliases',scope='Synthetic record consistency only'),
            pin_observations=pins,native_contact_regions=[],device_local_support=local,
            device_local_support_scope='Actual saved device-role query geometry and source-box locality only; extractor-private names are not semantic layer aliases',
            unavailable_conductor_symbols=[],inductor_semantic_port_availability=dict(symbols=[],unavailable=[],source_rules=[]),
            source_root='SYNTHETIC/development',native_root='SYNTHETIC/native/'+case,physical_qualified=False,rf_qualified=False,body_access_qualified=False,
            hard_interconnect_verified=False,adopted=False,limitations=['Synthetic record fixture only; no native authentication or physical result'])
    dev['native_readback']=pair
    return project,entry


def test_portable_pair_keeps_three_verdicts_separate_without_replacing_geometry():
    project,entry=supplied_native_development();before=deepcopy(entry)
    bundle=rfdesign.export_bundle(project,circuit_diagnostics={entry['id']:entry})
    opened=rfdesign.reopen_bundle(json.dumps(bundle))
    assert not has_errors(opened['issues']) and opened['circuit_diagnostics'][entry['id']]==before
    pair=entry['physical_development']['native_readback']
    assert pair['positive']['assessment']['status']=='PASS'
    assert pair['omitted_c_int']['control_assertion']['status']=='EXPECTED_OMISSION_DETECTED'
    assert all(r['strict_raw_saved_replay']['inventory_relation']=='NOT_ESTABLISHED' for r in pair.values())
    assert len(entry['physical_development']['occurrences'])==10 and entry['verification']['execution_authenticated'] is False


@pytest.mark.parametrize('name,mutate',[
    ('request',lambda p:p['positive']['request_binding'].update(source_revision_id='wrong')),
    ('receipt',lambda p:p['positive']['execution_receipt'].update(attempt_id='wrong')),
    ('child still running',lambda p:p['positive']['execution_receipt']['process_tree'].update(active_processes=1)),
    ('same request',lambda p:p['omitted_c_int']['request_binding'].update(request_id=p['positive']['request_binding']['request_id'])),
    ('same artifact',lambda p:p['omitted_c_int']['request_binding'].update(geometry_artifact_id=p['positive']['request_binding']['geometry_artifact_id'])),
    ('source occurrence',lambda p:p['positive']['expectation']['devices'][0].update(id='wrong')),
    ('physical dimensions',lambda p:p['positive']['expectation']['devices'][0]['parameters']['we'].update(value=1.)),
    ('native dimensions',lambda p:p['positive']['saved_inventory']['devices'][0]['parameters'][0].update(value=1.)),
    ('native role',lambda p:p['positive']['saved_inventory']['devices'][0]['terminals'][0].update(role='WRONG')),
    ('finite net',lambda p:next(iter(p['positive']['pin_observations'].values())).update(full_pin_net_ids=[])),
    ('source polygon',lambda p:p['positive']['expectation']['devices'][0]['pins'][0]['terminal']['polygon_um'][0].__setitem__(0,999.)),
    ('locality',lambda p:p['positive']['device_local_support'][0].update(contained=False)),
    ('duplicate local',lambda p:p['positive']['device_local_support'].append(deepcopy(p['positive']['device_local_support'][0]))),
    ('false positive',lambda p:p['omitted_c_int']['assessment'].update(status='PASS',issues=[])),
    ('control occurrence',lambda p:p['omitted_c_int']['control_assertion'].update(removed_occurrence_id='XS1_CQ')),
    ('body claim',lambda p:p['positive']['assessment'].update(body_access_qualified=True)),
    ('RF claim',lambda p:p['positive'].update(rf_qualified=True)),
    ('unknown field',lambda p:p['positive'].update(extra=True)),
    ('nonfinite',lambda p:p['positive']['saved_inventory']['devices'][0]['parameters'][0].update(value=float('nan'))),
    ('limits type',lambda p:p['positive'].update(limitations='not an array')),
    ('pin scope',lambda p:next(iter(p['positive']['pin_observations'].values())).update(association_scope='HARD_RF_PORT')),
])
def test_native_pair_rejects_inconsistent_records(name,mutate):
    project,entry=supplied_native_development();mutate(entry['physical_development']['native_readback'])
    with pytest.raises(ValueError):rfdesign.export_bundle(project,circuit_diagnostics={entry['id']:entry})


def test_unestablished_source_association_is_retained_honestly():
    project,entry=supplied_native_development();pair=entry['physical_development']['native_readback']
    for row in pair.values():
        row['device_local_support'][0]['contained']=False
        a=row['assessment'];a['status']='NOT_ESTABLISHED';a['issues'].insert(0 if not a['issues'] else 1,'SOURCE_DEVICE_ASSOCIATION:XS1_npn13G3')
        a['occurrence_matches'][0]['native_device_ids']=[]
    control=pair['omitted_c_int']['control_assertion'];control['status']='NOT_ESTABLISHED'
    remaining=control['remaining_nine_assertion'];remaining['status']='NOT_ESTABLISHED';remaining['issues']=['SOURCE_DEVICE_ASSOCIATION:XS1_npn13G3'];remaining['occurrence_matches'][0]['native_device_ids']=[]
    assert not has_errors(rfdesign.reopen_bundle(rfdesign.export_bundle(project,circuit_diagnostics={entry['id']:entry}))['issues'])


def test_recipe_arithmetic_roundoff_is_not_a_geometry_or_unit_tolerance():
    project,entry=supplied_native_development();pair=entry['physical_development']['native_readback']
    # Independently recorded decimal versus floating SI→um multiplication.
    for r in pair.values():r['expectation']['devices'][0]['parameters']['le']['value']=.9000000000000001
    assert c.validate_native_readback(pair,entry['physical_development']) is pair


@pytest.mark.parametrize('value,unit',[(.900000001,'um'),(True,'um'),(.9,'m'),(float('inf'),'um'),(float('nan'),'um')])
def test_recipe_dimension_boundary_rejects_physical_or_semantic_change(value,unit):
    _,entry=supplied_native_development();pair=entry['physical_development']['native_readback']
    for r in pair.values():r['expectation']['devices'][0]['parameters']['le'].update(value=value,unit=unit)
    with pytest.raises(ValueError):c.validate_native_readback(pair,entry['physical_development'])
