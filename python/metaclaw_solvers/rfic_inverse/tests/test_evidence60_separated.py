"""Synthetic original-artifact controls for separate bulk and local returns.

The resistor/MNA fixture is not a transistor simulation or scientific result.
It makes all node currents independently checkable without any native launch.
"""
from copy import deepcopy
import numpy as np
import pytest

from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_inverse import evidence60 as reader, dc_interface60
from metaclaw_solvers.rfic_inverse.tests.test_dc_interface60 import fixture as physical_fixture
from metaclaw_solvers.rfic_inverse.tests.test_evidence60 import synthetic_run, write_raw


@pytest.fixture(scope='module')
def physical():
    scene, ownership, inputs, _ = physical_fixture.__wrapped__()
    names = [row['id'] for row in inputs['metal']['electrodes']]
    branches = []
    for i, p in enumerate(names):
        for n in names[i+1:]:
            branches.append(dict(kind='R', p=p, n=n, value=1e12, method='qualified_static_conduction'))
    resistances = {frozenset((p,n)):r for p,n,r in (
        ('VCC','C',.25/.008), ('VBIAS','B',.19/.00008), ('E','RETURN_PAD',.001/.00808),
        *((f'LOCAL_RETURN_{p}','RETURN_PAD',.1) for p in ('RF_IN','RF_OUT','VBIAS','VCC')))}
    g = np.zeros((len(names),len(names)))
    for b in branches:
        b['value'] = resistances.get(frozenset((b['p'], b['n'])), b['value'])
        v = np.zeros(len(names)); v[names.index(b['p'])]=1; v[names.index(b['n'])]=-1
        g += np.outer(v,v)/b['value']
    metal = dict(geometry_input=deepcopy(inputs['metal']), terminals=names, G_S=g.tolist(), dc_branches=branches)
    bulk_names = [row['id'] for row in inputs['bulk']['electrodes']]
    bulk_branches = [dict(kind='R', p=p, n=n, value=1000., method='qualified_static_conduction')
                     for i,p in enumerate(bulk_names) for n in bulk_names[i+1:]]
    bulk = dict(geometry_input=deepcopy(inputs['bulk']), terminals=bulk_names,
                G_S=((3*np.eye(3)-np.ones((3,3)))/1000).tolist(), dc_branches=bulk_branches,
                coverage=dict(region_scope='exterior_bulk', physical_interface_qualified=False))
    reduction = dc_interface60.bind_reductions(scene,ownership,metal,bulk)
    index = {n:i for i,n in enumerate(names)}; ports={p['id']:p for p in scene['ports']}
    # Independently solve the declared synthetic resistor graph and ideal supplies.
    matrix = np.zeros((len(names)+3,len(names)+3)); matrix[:len(names),:len(names)] = g
    rhs = np.zeros(len(names)+3)
    for node,current in (('C',.008),('B',.00008),('E',-.00808)): rhs[index[node]] -= current
    for name in ('RF_IN','RF_OUT'):
        p=ports[name]; v=np.zeros(len(names)); v[index[p['positive_node']]]=1; v[index[p['negative_node']]]=-1
        matrix[:len(names),:len(names)] += np.outer(v,v)/50.
    for k,(name,voltage) in enumerate((('VCC',1.2),('VBIAS',1.05),('RETURN_PAD',0.))):
        v=np.zeros(len(names)); v[index[name]]=1
        if name!='RETURN_PAD': v[index[ports[name]['negative_node']]]=-1
        matrix[:len(names),len(names)+k]=v; matrix[len(names)+k,:len(names)]=v
        rhs[len(names)+k]=voltage
    solution=np.linalg.solve(matrix,rhs); potentials=dict(zip(names,solution[:len(names)]))
    potentials.update({n:.03 for n in bulk_names})
    raw={f'v({n.lower()})':np.array([v+0j]) for n,v in potentials.items()}
    for d in scene['partition']['devices']:
        for t,n in d['terminals'].items():
            raw[f'v(i_{d["id"]}_{t})'.lower()]=np.array([potentials[n]+0j])
            current={'C':.008,'B':.00008,'E':-.00808,'BN':0.}[t] if d['id']=='Q1' else 0.
            raw[f'i(vs_{d["id"]}_{t})'.lower()]=np.array([current+0j])
    for k,name in enumerate(('vvcc','vvbias','vreturn')): raw[f'i({name})']=np.array([solution[len(names)+k]+0j])
    raw['v(xq1.t)']=np.array([0j])
    return scene,reduction,raw


def retained(tmp_path, monkeypatch, physical):
    # Reuse only synthetic model-source and receipt setup from the legacy controls.
    _,_,legacy,_,_=synthetic_run(tmp_path,monkeypatch)
    scene,reduction,original=physical; raw=deepcopy(original)
    root=tmp_path/'separated'; root.mkdir(); (root/'models').mkdir()
    for path in (legacy/'models').iterdir(): (root/'models'/path.name).write_bytes(path.read_bytes())
    (root/'circuit.cir').write_text(dc_interface60.compile_dc_deck(scene,reduction),encoding='ascii')
    write_raw(root/'op.raw',raw)
    receipt=yaml_io.read_yaml(legacy/'native-receipt.yaml'); receipt.update(id='synthetic-separated-not-native',case='physical60_separated_bulk_DC')
    yaml_io.write_yaml(root/'native-receipt.yaml',receipt)
    (root/'native.log').write_text('Synthetic parser control only.\nngspice-47 done\n')
    solver=dict(engine='ngspice',version='ngspice-47',receipt_id=receipt['id'],native_executed=True)
    result=dc_interface60.readback_native_bias(scene,reduction,root,solver=solver)
    yaml_io.write_yaml(root/'result.yaml',result)
    return scene,reduction,root,result,raw


def test_replays_every_local_return_and_separate_bulk_without_promotion(tmp_path,monkeypatch,physical):
    scene,reduction,root,_,_=retained(tmp_path,monkeypatch,physical)
    result=reader.read_dc(scene,reduction,root); observed=result['observed']
    assert result['scope']=='separated_bulk_and_metal_dc' and result['raw_data_reproduced']
    assert len(observed['node_voltages_V'])==27
    assert observed['maximum_node_KCL_residual_A']<1e-13
    assert observed['supplies']['VCC']['negative_node']=='LOCAL_RETURN_VCC'
    assert abs(observed['node_voltages_V']['LOCAL_RETURN_VCC'])>1e-5
    assert set(observed['power_W'])=={'supplied','metal','exterior_bulk','compact','loads'}
    assert not result['physical_eligibility'] and not result['external_substrate_qualified']


@pytest.mark.parametrize('change',['return_identity','bulk_voltage','bulk_current','gauge_current',
    'gauge_voltage','source_current','reported_power','qualification','legacy_schema','model','deck','receipt'])
def test_rejects_corrupt_separated_originals(tmp_path,monkeypatch,physical,change):
    scene,reduction,root,result,raw=retained(tmp_path,monkeypatch,physical)
    if change=='return_identity': result['supplies']['VCC']['negative_node']='RETURN_PAD'
    if change=='reported_power': result['total_supply_power_W']*=2
    if change=='qualification': result['physical_eligibility']=True
    if change=='legacy_schema': result['schema']='metahz.rfic60-conditional-physical-dc/1'
    if change=='bulk_voltage': raw['v(q1_bn)'][0]+=.01
    if change=='bulk_current': raw['i(vs_q1_bn)'][0]+=.001
    if change=='gauge_current': raw['i(vreturn)'][0]+=.001
    if change=='gauge_voltage': raw['v(return_pad)'][0]=.1
    if change=='source_current': raw['i(vvcc)'][0]-=.001
    if change=='model': (root/'models/sg13g2_hbt_mod.lib').write_text('changed')
    if change=='deck': (root/'circuit.cir').write_text('different circuit')
    if change=='receipt':
        receipt=yaml_io.read_yaml(root/'native-receipt.yaml'); receipt['case']='physical60_candidate_DC'
        yaml_io.write_yaml(root/'native-receipt.yaml',receipt,overwrite=True)
    write_raw(root/'op.raw',raw); yaml_io.write_yaml(root/'result.yaml',result,overwrite=True)
    with pytest.raises(ValueError): reader.read_dc(scene,reduction,root)


def test_labels_recomputed_from_corrupt_bulk_still_fail_KCL(tmp_path,monkeypatch,physical):
    scene,reduction,root,result,raw=retained(tmp_path,monkeypatch,physical)
    raw['v(q1_bn)'][0]+=.01; write_raw(root/'op.raw',raw)
    result=dc_interface60.readback_native_bias(scene,reduction,root,solver=result['solver'])
    yaml_io.write_yaml(root/'result.yaml',result,overwrite=True)
    with pytest.raises(ValueError,match='sensor|KCL'): reader.read_dc(scene,reduction,root)
