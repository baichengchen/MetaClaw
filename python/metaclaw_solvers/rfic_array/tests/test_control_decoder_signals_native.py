"""Synthetic source/native-shaped assertions, never execution evidence."""
from copy import deepcopy
import pytest
from metaclaw_solvers.rfic_array import control_decoder_signals_native as subject
from metaclaw_solvers.rfic_array.tests.test_control_decoder_rails_native import specimen


def rectangle(x):return {'outer_dbu':[[x,0],[x+10,0],[x+10,10],[x,10]],'holes_dbu':[]}


def fixture(control='positive'):
    record,devices,pins,_,stage=specimen()
    olddevices=deepcopy(devices)
    for d in olddevices:d['parameters'].append(dict(name='rfmode',value=0,unit='unknown'))
    nets=sorted({t['net_id'] for d in olddevices for t in d['terminals']})
    old=dict(dbu_um=.001,devices=olddevices,nets=[dict(id=n) for n in nets],terminal_observations=[])
    for i,d in enumerate(olddevices):
        for j,t in enumerate(d['terminals']):
            old['terminal_observations'].append(dict(device_id=d['id'],terminal_role=t['role'],net_id=t['net_id'],query_status='OBSERVED',
                regions=[dict(native_layer_name='source_device_role',polygons=[rectangle(1000+i*100+j*20)])]))
    baseline=dict(schema=subject.rails.SCHEMA,artifact_id=record['artifact_id'],source_binding=record['source_binding'],
        oracle=subject.rails._oracle(record),assessment=dict(assertion='PASS',variant='positive'),saved_inventory=old,external_pin_native_support=deepcopy(pins))
    expected=subject.source.expected_partition(record['terminals'],control)
    rows=[]
    for name,left,right in subject.source.PAIRS:
        for end in ('left','right'):
            rows.append(dict(id=name+'_'+end+'_metal1',layer_id='gds:8:0',outer_um=[[0.,0.],[.1,0.],[.1,.1],[0.,.1]],holes_um=[]))
    spec=dict(control=control,expected_pin_partition=expected,source_geometry_partition=expected,installed=rows)
    routed=subject.source._render(record,'SYNTHETIC_SOURCE','synthetic_signal_'+control,spec,'SYNTHETIC_JOB','SYNTHETIC_CONTROL','SYNTHETIC_CONTROL_JOB')
    _,_,classes=subject._expected(routed,baseline);netmap={n:'new_'+c for n,c in classes.items()}
    current=deepcopy(old);current['nets']=[dict(id=n) for n in sorted(set(netmap.values()))]
    for d in current['devices']:
        d['id']='new_'+d['id']
        for t in d['terminals']:t['net_id']=netmap[t['net_id']]
    for q in current['terminal_observations']:q['device_id']='new_'+q['device_id'];q['net_id']=netmap[q['net_id']]
    old_regions=[dict(native_layer_symbol='metal1_con',net_id=n,polygons=[rectangle(i*20)]) for i,n in enumerate(nets)]
    regions=[dict(deepcopy(row),net_id=netmap[row['net_id']]) for row in old_regions]
    current_pins={k:[netmap[ns[0]]] for k,ns in pins.items()}
    shapes={}
    for s in rows:
        pair=next(p for p in subject.source.PAIRS if s['id'].startswith(p[0]+'_'))
        key=pair[1] if '_left_' in s['id'] else pair[2]
        shapes[s['id']]=dict(status='FULL_POLYGON_SINGLE_NATIVE_NET',net_ids=current_pins[key][:])
    return routed,baseline,current,dict(old_regions=old_regions,regions=regions,pin_support=current_pins,partition=deepcopy(expected),shape_support=shapes,stage=stage)


def evaluate(case):
    pytest.importorskip('pya')
    return subject.assess(*case[:3],**case[3])


@pytest.mark.parametrize('control',subject.source.CONTROLS)
def test_exact_three_unions_or_causal_bit_n_open_preserve_every_other_net(control):
    case=fixture(control);before=deepcopy(case);result=evaluate(case)
    assert result['assertion']=='PASS',result
    assert case==before
    assert len(result['expected_allowed_native_unions'])==(3 if control=='positive' else 2)
    assert len(result['accepted_declared_unions'])==len(result['expected_allowed_native_unions'])
    assert len(result['primitive_correspondence']['device_correspondence'])==14
    assert result['source_signal_graph_verified'] is (control=='positive')
    assert result['causal_control_observed'] is (None if control=='positive' else True)
    for key in subject._claims():assert result[key] is False


@pytest.mark.parametrize('fault',['family','width','diffusion','unit','rfmode','missing_mode','body','role','device_missing','device_duplicate','query_missing','query_polygon','query_net','query_status','query_layer','extra_net','duplicate_net','internal_alias','signal_short','pin_missing','pin_ambiguous','pin_partial','wrong_partition','old_conductor_missing','old_conductor_partial','old_net_split','new_shape_missing','new_shape_partial','new_shape_foreign','stage_unavailable'])
def test_independent_source_primitive_pin_and_partition_faults_rejected(fault):
    case=fixture();record,baseline,current,args=case
    assert evaluate(deepcopy(case))['assertion']=='PASS'
    if fault=='family':current['devices'][0]['family']='rfnmos'
    elif fault in ('width','diffusion','unit','rfmode'):
        key={'width':'W','diffusion':'AS','unit':'W','rfmode':'rfmode'}[fault]
        p=next(p for p in current['devices'][0]['parameters'] if p['name']==key)
        if fault=='unit':p['unit']='m'
        else:p['value']+=.001 if fault!='rfmode' else 1
    elif fault=='missing_mode':current['devices'][0]['parameters']=[p for p in current['devices'][0]['parameters'] if p['name']!='rfmode']
    elif fault in ('body','role'):
        t=next(t for t in current['devices'][0]['terminals'] if t['role']=='B')
        if fault=='body':t['net_id']=args['pin_support']['INV_BIT.A'][0]
        else:t['role']='S'
    elif fault=='device_missing':current['devices'].pop()
    elif fault=='device_duplicate':current['devices'][1]['id']=current['devices'][0]['id']
    elif fault=='query_missing':current['terminal_observations'].pop()
    elif fault=='query_polygon':current['terminal_observations'][0]['regions'][0]['polygons'][0]['outer_dbu'][0][0]+=1
    elif fault=='query_net':current['terminal_observations'][0]['net_id']='wrong'
    elif fault=='query_status':current['terminal_observations'][0]['query_status']='UNAVAILABLE'
    elif fault=='query_layer':current['terminal_observations'][0]['regions'][0]['native_layer_name']='other'
    elif fault=='extra_net':current['nets'].append(dict(id='unowned_floating'))
    elif fault=='duplicate_net':current['nets'].append(deepcopy(current['nets'][0]))
    elif fault=='internal_alias':
        target=next(t['net_id'] for d in current['devices'] if d['id'].endswith('AND_SEL.XN0') for t in d['terminals'] if t['role']=='D')
        d=next(d for d in current['devices'] if d['id'].endswith('AND_SEL_N.XN0'));next(t for t in d['terminals'] if t['role']=='D')['net_id']=target
    elif fault=='signal_short':args['pin_support']['AND_SEL.X']=args['pin_support']['AND_SEL_N.X'][:]
    elif fault=='pin_missing':args['pin_support'].pop('INV_BIT.A')
    elif fault=='pin_ambiguous':args['pin_support']['INV_BIT.A'].append('other')
    elif fault=='pin_partial':args['pin_support']['INV_BIT.A']=[]
    elif fault=='wrong_partition':args['partition']=[sorted(p['id'] for p in record['terminals'])]
    elif fault=='old_conductor_missing':args['regions'].pop()
    elif fault=='old_conductor_partial':args['regions'][0]['polygons'][0]['outer_dbu'][0][0]+=1
    elif fault=='old_net_split':
        old=args['old_regions'][0];old['polygons'].append(rectangle(10000));args['regions'].append(dict(native_layer_symbol='metal1_con',net_id='split',polygons=[rectangle(10000)]))
    elif fault=='new_shape_missing':args['shape_support'].pop(next(iter(args['shape_support'])))
    elif fault=='new_shape_partial':next(iter(args['shape_support'].values()))['status']='PARTIAL_POLYGON'
    elif fault=='new_shape_foreign':next(iter(args['shape_support'].values()))['net_ids']=['power_foreign']
    else:args['stage']['status']='NOT_ESTABLISHED'
    assert evaluate(case)['assertion']=='FAIL'


def test_control_cannot_pass_on_same_native_names_with_a_claimed_geometric_gap():
    case=fixture('bit_n_wire_gap');record,baseline,current,args=case
    args['pin_support']['AND_SEL_N.B']=args['pin_support']['INV_BIT.Y'][:]
    assert evaluate(case)['assertion']=='FAIL'


def test_positive_cannot_pass_with_only_two_declared_unions():
    case=fixture('bit_n_wire_gap');case[0]['signal_plan']['control']='positive'
    with pytest.raises(ValueError,match='partition'):evaluate(case)


def test_empty_added_geometry_is_not_a_vacuous_support_pass():
    case=fixture();case[0]['signal_plan']['installed']=[];case[3]['shape_support']={}
    assert evaluate(case)['assertion']=='FAIL'


@pytest.mark.parametrize('fault',['ancestry','qualification','terminal','source_alias','body_source'])
def test_source_intent_cannot_be_relabelled(fault):
    case=fixture();record,baseline,_,_=case
    if fault=='ancestry':baseline['assessment']['assertion']='FAIL'
    elif fault=='qualification':record['physical_qualified']=True
    elif fault=='terminal':record['terminals'][0]['polygons_um'][0][0][0]+=.001
    elif fault=='source_alias':baseline['external_pin_native_support']['AND_SEL_N.B']=baseline['external_pin_native_support']['INV_BIT.Y'][:]
    else:baseline['external_pin_native_support']['INV_BIT.Y']=['power_VSS']
    with pytest.raises(ValueError):evaluate(case)


def test_sd_exchange_preserves_geometry_and_asymmetric_diffusion_ownership():
    case=fixture();current=case[2];d=current['devices'][0];did=d['id']
    terms={t['role']:t for t in d['terminals']};terms['S']['net_id'],terms['D']['net_id']=terms['D']['net_id'],terms['S']['net_id']
    for q in current['terminal_observations']:
        if q['device_id']==did:q['terminal_role']={'S':'D','D':'S'}.get(q['terminal_role'],q['terminal_role'])
    params={p['name']:p for p in d['parameters']}
    for a,b in [('AS','AD'),('PS','PD')]:params[a]['value'],params[b]['value']=params[b]['value'],params[a]['value']
    result=evaluate(case);assert result['assertion']=='PASS',result
    assert any(d['sd_exchanged'] for d in result['primitive_correspondence']['device_correspondence'])


def test_sd_exchange_cannot_move_asymmetric_values_to_wrong_end():
    case=fixture();old=case[1]['saved_inventory']['devices'][0];current=case[2]['devices'][0]
    for d in (old,current):
        next(p for p in d['parameters'] if p['name']=='AS')['value']=.2
        next(p for p in d['parameters'] if p['name']=='AD')['value']=.3
    terms={t['role']:t for t in current['terminals']};terms['S']['net_id'],terms['D']['net_id']=terms['D']['net_id'],terms['S']['net_id']
    for q in case[2]['terminal_observations']:
        if q['device_id']==current['id']:q['terminal_role']={'S':'D','D':'S'}.get(q['terminal_role'],q['terminal_role'])
    assert evaluate(case)['assertion']=='FAIL'


def test_source_and_target_polygon_fixture_are_independent():
    args=fixture()[3];before=deepcopy(args['old_regions'])
    args['regions'][0]['polygons'][0]['outer_dbu'][0][0]+=1
    assert args['old_regions']==before


@pytest.mark.parametrize('fault',['failed','timed_out','recognition','exit_nonzero','exit_bool','comparison','rules','reduction','diagnostic'])
def test_enclosing_execution_failure_cannot_be_promoted_by_fourteen_devices(fault):
    result=dict(execution=dict(status='completed',exit_code=0),recognition=dict(status='complete'),comparison=dict(status='not_requested'),
        process_rules=dict(status='not_requested'),reduction_map=[],diagnostics=[dict(code='NATIVE_DOMAIN_IDENTITY_UNAVAILABLE')])
    subject._recognition_result(result)
    if fault in ('failed','timed_out'):result['execution']['status']=fault
    elif fault=='recognition':result['recognition']['status']='incomplete'
    elif fault.startswith('exit_'):result['execution']['exit_code']=False if fault=='exit_bool' else 1
    elif fault=='comparison':result['comparison']['status']='matched'
    elif fault=='rules':result['process_rules']['status']='passed'
    elif fault=='reduction':result['reduction_map']=[{'synthetic':'not admitted'}]
    else:result['diagnostics']=[dict(code='UNEXPECTED')]
    with pytest.raises(ValueError):subject._recognition_result(result)


@pytest.mark.parametrize('symbol',sorted(subject.CONDUCTIVE_SYMBOLS))
def test_original_drawing_scope_cannot_silently_drop_a_non_m1_mask(symbol):
    declarations=[dict(symbol=s.removesuffix('_con')+'_drw',original_gds=dict(layer=i,datatype=0)) for i,s in enumerate(sorted(subject.CONDUCTIVE_SYMBOLS))]
    row=next(d for d in declarations if d['symbol']==symbol.removesuffix('_con')+'_drw')
    shape=dict(id='actual_mask',layer_id=f"gds:{row['original_gds']['layer']}:0",outer_um=[[0.,0.],[.01,0.],[.01,.01],[0.,.01]],holes_um=[])
    masks=subject._source_metal_masks([shape],declarations)
    assert masks=={symbol:[shape]}
    pytest.importorskip('pya')
    regions=[dict(native_layer_symbol=symbol,net_id='source_net',polygons=[rectangle(0)])]
    assert subject._source_conductor_support(masks,regions)[0]['support']['net_ids']==['source_net']
    with pytest.raises(ValueError,match='Whole original'):subject._source_conductor_support(masks,[])


def test_missing_original_declaration_is_not_an_empty_mask_claim():
    with pytest.raises(ValueError,match='declarations'):subject._source_metal_masks([],[])


def batch_fixture(tmp_path,monkeypatch):
    """Only isolates batch orchestration; native admission is deliberately mocked."""
    records=[];reports=[];witnesses=[];paths=[];calls=[]
    for i,control in enumerate(subject.source.CONTROLS):
        record=fixture(control)[0]
        path=tmp_path/str(i);path.write_bytes(b'same-original-bytes')
        witnesses.append(subject.source.decoder._capture([path]));paths.append(path)
        reports.append(dict(artifact_id=record['artifact_id'],request_binding=dict(request_id='req'+str(i),attempt_id='att'+str(i),nonce='nonce'+str(i),
            geometry_artifact_id=record['artifact_id'],profile_id='SYNTHETIC'),assessment=dict(control=control,assertion='PASS')))
        records.append(record)
    def inspect(job,geometry,**kwargs):
        i=int(geometry);calls.append((job,geometry));return reports[i],witnesses[i],records[i]
    monkeypatch.setattr(subject,'_inspect_with_inputs',inspect)
    return records,reports,witnesses,paths,calls


def test_batch_replays_each_case_and_does_not_promote_strict_or_physical(tmp_path,monkeypatch):
    records,reports,_,_,calls=batch_fixture(tmp_path,monkeypatch)
    result=subject.inspect_cases([(str(i),'job'+str(i)) for i in range(3)],pdk_source='SYNTHETIC')
    assert calls==[('job'+str(i),str(i)) for i in range(3)]
    assert result['cases']==reports and result['all_expected_assertions'] is True
    assert all(result[k] is False for k in subject._claims())


@pytest.mark.parametrize('fault',['reordered','duplicate_native','different_ancestry','different_terminal','different_profile','wrong_artifact','same_size_mutation','cancelled','failed_control'])
def test_batch_rejects_relabelled_controls_and_retains_input_lifetime(tmp_path,monkeypatch,fault):
    records,reports,witnesses,paths,calls=batch_fixture(tmp_path,monkeypatch)
    if fault=='reordered':records[1]['signal_plan']['control']='positive'
    elif fault=='duplicate_native':reports[1]['request_binding']['attempt_id']=reports[0]['request_binding']['attempt_id']
    elif fault=='different_ancestry':records[1]['source_root']='OTHER_SOURCE'
    elif fault=='different_terminal':records[1]['terminals'][0]['physical_net_verified']=True
    elif fault=='different_profile':reports[1]['request_binding']['profile_id']='OTHER'
    elif fault=='wrong_artifact':reports[1]['artifact_id']='OTHER'
    elif fault=='failed_control':reports[1]['assessment']['assertion']='FAIL'
    elif fault=='same_size_mutation':
        original=subject._inspect_with_inputs
        def changed(job,geometry,**kw):
            result=original(job,geometry,**kw)
            if geometry=='2':paths[0].write_bytes(b'SAME-original-bytes')
            return result
        assert len(b'SAME-original-bytes')==len(paths[0].read_bytes())
        monkeypatch.setattr(subject,'_inspect_with_inputs',changed)
    cases=[(str(i),'job'+str(i)) for i in range(3)]
    if fault=='failed_control':
        assert subject.inspect_cases(cases,pdk_source='SYNTHETIC')['all_expected_assertions'] is False
    else:
        with pytest.raises((ValueError,InterruptedError)):
            subject.inspect_cases(cases,pdk_source='SYNTHETIC',cancelled=(lambda:True) if fault=='cancelled' else None)
    if fault=='cancelled':assert calls==[]
