"""Synthetic native-shaped records exercise the real collector boundary.

These records are arithmetic/graph fixtures, never native execution evidence.
Actual source cell W/L and pin declarations are frozen production inputs.
"""
from copy import deepcopy
import json
import sys
from types import SimpleNamespace
import pytest
from metaclaw_solvers.rfic_array import control_decoder_rails_native as subject


def specimen(variant='positive', shared_gap_name=False):
    decoder=subject.decoder;rows=[];pins=[]
    for original,x in zip(decoder.INSTANCES,(0.,1.92,4.80)):
        row=dict(deepcopy(original),origin_dbu=[round(x*1000),0],orientation='N');rows.append(row)
        for name,rects in decoder.PINS[row['cell_type']].items():
            pins.append(dict(id=row['id']+'.'+name,terminal=name,instance_id=row['id'],intended_net=row['connections'][name],
                layer=[8,0],polygons_um=[[[x+a,0.0+b],[x+c,0.0+b],[x+c,0.0+d],[x+a,0.0+d]] for a,b,c,d in rects],
                source_full_metal_support=True,physical_net_verified=False))
    base=dict(component_id='control_decoder_ch_00',artifact_id='synthetic_original',source_binding=dict(project_id='synthetic',design_id='d',design_revision_id='r',architecture='a'),dbu_um=.001,instances=rows,terminals=pins)
    record=subject.routes._record(base,'SYNTHETIC_NOT_EXECUTED','synthetic_'+variant,dict(variant=variant))
    expected=[[p['id']] for p in pins if p['terminal'] not in ('VDD','VSS')]
    expected.append(['INV_BIT.VSS','AND_SEL.VSS','AND_SEL_N.VSS'])
    expected += [['INV_BIT.VDD','AND_SEL.VDD','AND_SEL_N.VDD']] if variant=='positive' else [['INV_BIT.VDD'],['AND_SEL.VDD','AND_SEL_N.VDD']]
    expected=sorted(sorted(group) for group in expected)
    record['rail_plan'].update(expected_pin_partition=deepcopy(expected),source_geometry_partition=deepcopy(expected))
    support={p['id']:[('power_'+p['terminal'] if p['terminal'] in ('VDD','VSS') else p['id'])] for p in pins}
    if variant!='positive' and not shared_gap_name:support['INV_BIT.VDD']=['power_VDD_isolated']
    devices=[];units=subject.extraction_profile.FAMILIES['sg13_lv_nmos']['parameter_units']
    for row in rows:
        for d in decoder.oracle(row['cell_type'])['source_devices']:
            terminals=[]
            for role,local in d['terminals'].items():
                token=row['id']+'.'+local
                terminals.append(dict(role=role,net_id=support[token][0] if token in support else token))
            devices.append(dict(id=row['id']+'.'+d['id'],family=d['family'],
                parameters=[dict(name=k,value=float(d['parameters'][k]) if k in ('W','L') else .25,unit=u) for k,u in units.items()],terminals=terminals))
    stage=dict(policy='source-grid-base-mos-wl-graph/v1',status='SOURCE_WL_GRAPH_AND_TERMINAL_SUPPORT_MATCH',issues=[],strict_inventory_replay_promoted=False)
    return record,devices,support,expected,stage


def evaluate(case):return subject.assess(*case[:4],stage=case[4])


@pytest.mark.parametrize('variant,shared',[('positive',False),('vdd_first_bridge_gap',False),('vdd_first_bridge_gap',True)])
def test_exact_source_graph_and_all_fourteen_pin_islands(variant,shared):
    case=specimen(variant,shared);before=deepcopy(case);result=evaluate(case)
    assert result['assertion']=='PASS' and result['issues']==[] and case==before
    assert [len(g['device_ids']) for g in result['occurrence_graphs']]==[2,6,6]
    assert result['hard_rails_connected'] is (variant=='positive')
    assert result['gap_observed'] is (None if variant=='positive' else True)
    for k in ('strict_inventory_replay_promoted','complete_decoder_signal_graph_verified','body_access_qualified','body_domain_qualified','diffusion_parameters_qualified','driver_timing_qualified','external_supply_connected','physical_qualified','rf_qualified','parent_adopted'):assert result[k] is False


def test_sd_permutation_with_exact_source_topology():
    case=specimen();terms=case[1][2]['terminals'];s=next(t for t in terms if t['role']=='S');d=next(t for t in terms if t['role']=='D')
    s['net_id'],d['net_id']=d['net_id'],s['net_id']
    assert evaluate(case)['assertion']=='PASS'


@pytest.mark.parametrize('fault',['missing','extra','duplicate','family','width','unit','nonfinite','bool_value','rfmode','role','body','signal_short','internal_alias','pin_missing','pin_empty','pin_partial','pin_ambiguous','island_join','island_split','stage','stage_issue','promotion'])
def test_independent_mutations_cannot_pass(fault):
    case=specimen();record,devices,pins,partition,stage=case
    assert evaluate(deepcopy(case))['assertion']=='PASS'
    if fault=='missing':devices.pop()
    elif fault=='extra':devices.append(deepcopy(devices[0]))
    elif fault=='duplicate':devices[1]['id']=devices[0]['id']
    elif fault=='family':devices[0]['family']='rfnmos'
    elif fault in ('width','unit','nonfinite','bool_value'):
        p=next(p for p in devices[0]['parameters'] if p['name']=='W')
        if fault=='width':p['value']+=.001
        elif fault=='unit':p['unit']='m'
        elif fault=='nonfinite':p['value']=float('nan')
        else:p['value']=True
    elif fault=='rfmode':devices[0]['parameters'].append(dict(name='rfmode',value=0,unit='unknown'))
    elif fault=='role':devices[0]['terminals'][0]['role']='UNKNOWN'
    elif fault=='body':next(t for t in devices[0]['terminals'] if t['role']=='B')['net_id']='foreign_body'
    elif fault=='signal_short':pins['AND_SEL.A']=pins['INV_BIT.A'][:]
    elif fault=='internal_alias':
        for d in devices:
            for t in d['terminals']:
                if t['net_id']=='AND_SEL_N.net4':t['net_id']='AND_SEL.net4'
    elif fault=='pin_missing':pins.pop('INV_BIT.A')
    elif fault in ('pin_empty','pin_partial'):pins['INV_BIT.A']=[]
    elif fault=='pin_ambiguous':pins['INV_BIT.A'].append('another')
    elif fault=='island_join':partition[0]+=partition.pop(1)
    elif fault=='island_split':partition[:]=[[p] for group in partition for p in group]
    elif fault=='stage':stage['status']='NOT_ESTABLISHED'
    elif fault=='stage_issue':stage['issues']=['SOURCE_WL_GRAPH_OR_TERMINAL_SUPPORT_CHANGED']
    elif fault=='promotion':stage['strict_inventory_replay_promoted']=True
    assert evaluate(case)['assertion']=='FAIL'


def test_gap_cannot_be_established_by_saved_net_names():
    case=specimen('vdd_first_bridge_gap',True)
    case[3][:]=specimen()[3]
    result=evaluate(case)
    assert result['assertion']=='FAIL' and 'SAVED_METAL1_PIN_ISLAND_PARTITION_MISMATCH' in result['issues']


@pytest.mark.parametrize('fault',['pin','partition','variant','claim','source_cell'])
def test_frozen_source_expectation_cannot_be_rewritten(fault):
    case=specimen();record=case[0]
    if fault=='pin':record['terminals'][0]['polygons_um'][0][0][0]+=.001
    elif fault=='partition':record['rail_plan']['expected_pin_partition']=[]
    elif fault=='variant':record['rail_plan']['variant']='unreviewed'
    elif fault=='claim':record['physical_qualified']=True
    else:record['instances'][0]['cell_type']='sg13g2_buf_1'
    with pytest.raises(ValueError):evaluate(case)


def receipt():
    request={k:'synthetic_'+k for k in subject.database.IDENTITY}
    return request,dict(request,status='COLLECTED',process_release='owned context closed',exit_code=0,
        process_tree=dict(scope='windows_job_including_descendants',active_processes=0,terminated_by_limit=0,root_exit_code=0))


def test_exact_owned_stop_receipt():
    request,record=receipt();subject._receipt(record,request)


@pytest.mark.parametrize('fault',['identity','status','release','exit','exit_bool','scope','active','active_bool','limit','root_exit','unknown'])
def test_unowned_or_unstopped_receipts_rejected(fault):
    request,record=receipt()
    if fault=='identity':record[next(iter(subject.database.IDENTITY))]='wrong'
    elif fault=='status':record['status']='FAILED'
    elif fault=='release':record['process_release']='unknown'
    elif fault in ('exit','exit_bool'):record['exit_code']=False if fault=='exit_bool' else 1
    elif fault=='scope':record['process_tree']['scope']='pid_only'
    elif fault in ('active','active_bool'):record['process_tree']['active_processes']=False if fault=='active_bool' else 1
    elif fault=='limit':record['process_tree']['terminated_by_limit']=1
    elif fault=='root_exit':record['process_tree']['root_exit_code']=None
    else:record['process_tree']={}
    with pytest.raises(ValueError):subject._receipt(record,request)


def test_operation_local_witness_rejects_same_size_source_mutation(tmp_path):
    path=tmp_path/'rails.json';path.write_bytes(b'old');witness=subject.decoder._capture([path])
    path.write_bytes(b'new')
    with pytest.raises(ValueError):witness.current()


@pytest.mark.parametrize('fault',['none','partial_face','missing_lobe','other_net','gap_same_name','bridge'])
def test_saved_metal_queries_require_full_faces_and_geometric_islands(fault):
    api=pytest.importorskip('pya')
    pins=[dict(id='left',polygons_um=[[[0.,0.],[1.,0.],[1.,1.],[0.,1.]],[[0.,1.],[.5,1.],[.5,2.],[0.,2.]]]),
          dict(id='right',polygons_um=[[[3.,0.],[4.,0.],[4.,1.],[3.,1.]]])]
    left=api.Region(api.Box(0,0,1000,1000))+api.Region(api.Box(0,1000,500,2000));right=api.Region(api.Box(3000,0,4000,1000))
    regions={'n1':left,'n2':right}
    if fault=='partial_face':regions['n1']-=api.Region(api.Box(0,0,1,1))
    elif fault=='missing_lobe':regions['n1']=api.Region(api.Box(0,0,1000,1000))
    elif fault=='other_net':regions['n2']+=left
    elif fault in ('gap_same_name','bridge'):
        regions={'n1':left+right}
        if fault=='bridge':regions['n1']+=api.Region(api.Box(900,400,3100,600))
    support,partition=subject._metal_pin_evidence(regions,pins,.001,api)
    if fault in ('partial_face','missing_lobe'):assert support['left']==[] and partition==[]
    elif fault=='other_net':assert support['left']==['n1','n2']
    elif fault=='bridge':assert partition==[['left','right']]
    else:
        assert partition==[['left'],['right']]
        assert support['left']==['n1']
        assert support['right']==(['n1'] if fault=='gap_same_name' else ['n2'])


def test_inspect_cancellation_precedes_source_or_database_access(monkeypatch,tmp_path):
    monkeypatch.setitem(sys.modules,'pya',SimpleNamespace())
    monkeypatch.setattr(subject.decoder,'_capture',lambda *a:pytest.fail('cancelled collector accessed source'))
    with pytest.raises(InterruptedError):subject.inspect(tmp_path/'job',tmp_path/'source',pdk_source=tmp_path,cancelled=lambda:True)


def test_inspect_source_pointer_cannot_change_between_admission_and_queries(monkeypatch,tmp_path):
    monkeypatch.setitem(sys.modules,'pya',SimpleNamespace())
    witness=SimpleNamespace(_plain=lambda p:None,tree=lambda p:None,current=lambda:None)
    original=dict(source_root=str(tmp_path/'original'),artifact_id='before')
    monkeypatch.setattr(subject.decoder,'_capture',lambda *a:witness)
    monkeypatch.setattr(subject.decoder.driver,'_text',lambda p:json.dumps(original))
    monkeypatch.setattr(subject.routes,'_inputs',lambda *a:(None,None,None,witness))
    monkeypatch.setattr(subject.routes,'verify',lambda *a,**kw:dict(original,artifact_id='after'))
    with pytest.raises(ValueError,match='source changed'):
        subject.inspect(tmp_path/'job',tmp_path/'source',pdk_source=tmp_path)
