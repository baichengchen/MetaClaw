"""Synthetic raw-file corruption controls; no native execution or RF claim."""
from copy import deepcopy

import numpy as np
import pytest

from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_inverse import evidence60 as reader
from metaclaw_solvers.rfic_inverse.dc60 import physical_electrodes, compile_dc_deck
from metaclaw_solvers.rfic_inverse.design60 import compile_candidate60


def fixture():
    scene = compile_candidate60()
    names = [x['id'] for x in physical_electrodes(scene)]
    values = {name: 0. for name in names + ['BN']}
    values.update(VCC=1.2, VBIAS=1.05, C=.95, B=.86, E=.001)
    branches = [dict(kind='R', p=p, n=n, value=r, method='qualified_static_conduction')
                for p,n,r in [('VCC','C',(.25/.008)), ('VBIAS','B',(.19/.00008)),
                              ('E','RETURN_PAD',.001/.00808)]]
    g = np.zeros((len(names),len(names)))
    for b in branches:
        t = np.zeros(len(names)); t[names.index(b['p'])]=1; t[names.index(b['n'])]=-1
        g += np.outer(t,t)/b['value']
    reduction = dict(geometry_input=dict(conductors=deepcopy(scene['numerical_geometry']['conductors']),
        electrodes=physical_electrodes(scene)), terminals=names, G_S=g.tolist(), dc_branches=branches)
    raw = {f'v({n.lower()})':np.array([v+0j]) for n,v in values.items()}
    for d in scene['partition']['devices']:
        for t,n in d['terminals'].items():
            raw[f'v(i_{d["id"]}_{t})'.lower()] = np.array([values[n]+0j])
            current = {'C':.008,'B':.00008,'E':-.00808,'BN':0}[t] if d['id']=='Q1' else 0.
            raw[f'i(vs_{d["id"]}_{t})'.lower()] = np.array([current+0j])
    raw.update({'v(xq1.t)':np.array([0j]), 'i(vvcc)':np.array([-.008+0j]),
                'i(vvbias)':np.array([-.00008+0j]), 'i(vreturn)':np.array([0j])})
    return scene,reduction,raw


def write_raw(path, data, *, plot='Operating Point'):
    lines = ['Title: synthetic artifact parser test', 'Date: synthetic', 'Plotname: '+plot,
             'Flags: real', f'No. Variables: {len(data)}', 'No. Points: 1', 'Variables:']
    lines += [f'{i}\t{name}\tvoltage' for i,name in enumerate(data)]
    lines += ['Values:']
    lines += [(f'0\t{value[0].real:.17g}' if i==0 else f'\t{value[0].real:.17g}')
              for i,value in enumerate(data.values())]
    path.write_text('\n'.join(lines)+'\n', encoding='ascii')


def synthetic_run(tmp_path, monkeypatch):
    scene,reduction,raw=fixture()
    observed=reader._dc_observations(scene,reduction,raw)
    root=tmp_path/'run'; root.mkdir()
    (root/'circuit.cir').write_text(compile_dc_deck(scene,reduction), encoding='ascii')
    write_raw(root/'op.raw',raw)
    receipt=dict(id='synthetic-control-not-execution', engine='ngspice', engine_version='ngspice-47',
        status='process_completed', exit_code=0, case='physical60_candidate_DC',
        started_at='2026-09-25T07:00:00.000Z',finished_at='2026-09-25T07:00:00.001Z')
    yaml_io.write_yaml(root/'native-receipt.yaml',receipt)
    (root/'native.log').write_text('Synthetic parser control.\nngspice-47 done\n')
    result=dict(schema='metahz.rfic60-conditional-physical-dc/1', candidate_id=scene['candidate_id'],
        geometry_input=reduction['geometry_input'], parameters=scene['parameters'], bias=scene['bias'],
        solver=dict(engine='ngspice',version='ngspice-47',receipt_id=receipt['id'],native_executed=True),
        operating_point_violations=[], **{k:observed[k] for k in
            ('node_voltages_V','devices','supplies','total_supply_power_W','operating_point')})
    yaml_io.write_yaml(root/'result.yaml',result)
    source=tmp_path/'sources'; source.mkdir()
    active=[]
    for name in ('cornerHBT.lib','sg13g2_hbt_mod.lib','sg13g2_hbt_mod_mismatch.lib','sg13g2_hbt_stat.lib'):
        p=source/name; p.write_text('synthetic model-input binding control '+name); active.append(p)
    passive=source/'ihp-20260921/ngspice'; passive.mkdir(parents=True)
    for name in ('cornerRES.lib','resistors_mod.lib','cornerCAP.lib','capacitors_mod.lib','r3_cmc.osdi'):
        (passive/name).write_text('synthetic non-executable model-binding control '+name)
    monkeypatch.setattr(reader.source_model,'admitted_models',lambda:tuple(active))
    monkeypatch.setenv('METACLAW_RFIC_INVERSE_DEPENDENCIES',str(source))
    (root/'models').mkdir()
    for p in active+list(passive.iterdir()): (root/'models'/p.name).write_bytes(p.read_bytes())
    return scene,reduction,root,result,raw


def test_original_artifact_arithmetic_never_promotes_substrate(tmp_path,monkeypatch):
    scene,reduction,root,_,_=synthetic_run(tmp_path,monkeypatch)
    result=reader.read_dc(scene,reduction,root)
    assert result['raw_data_reproduced']
    assert result['observed']['maximum_node_KCL_residual_A'] < 1e-15
    assert result['observed']['total_supply_power_W']==pytest.approx(.009684)
    assert not result['physical_eligibility'] and not result['external_substrate_qualified']


@pytest.mark.parametrize('change', ['deck','model','receipt','version','log','candidate','reported_power',
                                   'reported_voltage','missing_terminal','nonfinite','raw_current','raw_voltage'])
def test_labels_cannot_hide_corrupted_original_data(tmp_path,monkeypatch,change):
    scene,reduction,root,result,raw=synthetic_run(tmp_path,monkeypatch)
    if change=='deck': (root/'circuit.cir').write_text('other physical circuit')
    if change=='model': (root/'models/resistors_mod.lib').write_text('modified')
    if change in ('receipt','version'):
        receipt=yaml_io.read_yaml(root/'native-receipt.yaml')
        receipt['id' if change=='receipt' else 'engine_version']='wrong'
        yaml_io.write_yaml(root/'native-receipt.yaml',receipt,overwrite=True)
    if change=='log': (root/'native.log').write_text('interrupted')
    if change=='candidate': result['candidate_id']='another'
    if change=='reported_power': result['total_supply_power_W']*=2
    if change=='reported_voltage': result['node_voltages_V']['C']+=.01
    if change=='missing_terminal': del result['devices']['Q1']['terminal_currents_into_A']['BN']
    if change=='nonfinite': raw['v(c)'][0]=complex(float('nan'))
    if change=='raw_current': raw['i(vs_q1_c)'][0]+=.001
    if change=='raw_voltage': raw['v(i_q1_c)'][0]+=.01
    yaml_io.write_yaml(root/'result.yaml',result,overwrite=True)
    write_raw(root/'op.raw',raw)
    with pytest.raises(ValueError): reader.read_dc(scene,reduction,root)


@pytest.mark.parametrize('change',['complex','multiple','device_kcl','node_kcl','voltage_sensor'])
def test_independent_DC_observation_checks(change):
    scene,reduction,raw=fixture()
    if change=='complex': raw['v(c)'][0]+=.1j
    if change=='multiple': raw['v(c)']=np.array([.95,.95])
    if change=='device_kcl': raw['i(vs_q1_bn)'][0]=.001
    if change=='node_kcl': raw['i(vvcc)'][0]-=.001
    if change=='voltage_sensor': raw['v(i_q1_e)'][0]+=.01
    with pytest.raises(ValueError): reader._dc_observations(scene,reduction,raw)


def test_raw_rejects_duplicate_case_insensitive_variables_and_wrong_plot(tmp_path):
    data={'v(c)':np.array([1.]),'v(b)':np.array([2.])}
    write_raw(tmp_path/'op.raw',data,plot='AC Analysis')
    with pytest.raises(ValueError,match='plot'): reader._raw(tmp_path,'op.raw',plot='Operating Point',points=1)
    write_raw(tmp_path/'op.raw',data)
    text=(tmp_path/'op.raw').read_text().replace('v(b)','v(c)')
    (tmp_path/'op.raw').write_text(text)
    with pytest.raises(ValueError,match='distinct'): reader._raw(tmp_path,'op.raw',plot='Operating Point',points=1)


def test_artifact_path_cannot_escape_root(tmp_path):
    root=tmp_path/'run'; root.mkdir(); (tmp_path/'external').write_text('outside')
    with pytest.raises(ValueError,match='inside'): reader._file(root,'../external')


@pytest.mark.parametrize('value',[None,True,'1',float('nan')])
def test_invalid_report_scalar_is_not_numerical_evidence(value):
    with pytest.raises(ValueError): reader._close(value,1.,'invalid')


def compact_run(tmp_path, monkeypatch):
    scene,reduction,dc_root,dc,dc_raw=synthetic_run(tmp_path,monkeypatch)
    root=tmp_path/'compact'; root.mkdir(); (root/'models').mkdir()
    for p in (dc_root/'models').iterdir(): (root/'models'/p.name).write_bytes(p.read_bytes())
    frequency=np.array([58e9,60e9,62e9])
    deck,_=reader.native60.compile_deck(scene,reduction,dc,frequency)
    (root/'circuit.cir').write_text(deck,encoding='ascii')
    receipt=yaml_io.read_yaml(dc_root/'native-receipt.yaml')
    receipt.update(id='synthetic-AC-not-execution',case='physical60_all_native_compacts_at_actual_DC')
    yaml_io.write_yaml(root/'native-receipt.yaml',receipt)
    (root/'native.log').write_text('Synthetic parser control.\nngspice-47 done\n')
    solver=dict(dc['solver'],receipt_id=receipt['id'])
    yaml_io.write_yaml(root/'summary.yaml',dict(source_dc=dc,candidate_id=scene['candidate_id'],
        solver=solver,frequencies_hz=frequency.tolist(),frequency_count=3,source_columns=18))
    op={'v(xq1.t)':np.array([0j])}
    for device in scene['partition']['devices']:
        identifier=device['id']; order=reader.native60.ORDERS[device['model']]; n=len(order)
        y=(np.eye(n)*n-np.ones((n,n)))*.001*(1+.1j)
        for terminal in order:
            op[f'v(i_{identifier}_{terminal})'.lower()]=dc_raw[f'v(i_{identifier}_{terminal})'.lower()]
            op[f'i(vc_{identifier}_{terminal})'.lower()]=-dc_raw[f'i(vs_{identifier}_{terminal})'.lower()]
        for col in range(n):
            names=['frequency']+[f'v(i_{identifier}_{t})'.lower() for t in order]+[
                f'i(vc_{identifier}_{t})'.lower() for t in order]
            rows=np.column_stack((frequency,np.tile(np.eye(n)[:,col],(3,1)),np.tile(-y[:,col],(3,1))))
            lines=['Title: synthetic AC reader control','Plotname: AC Analysis','Flags: complex',
                   f'No. Variables: {len(names)}','No. Points: 3','Variables:']
            lines.extend(f'{i}\t{name}\tvoltage' for i,name in enumerate(names))
            lines.append('Values:')
            for point,values in enumerate(rows):
                lines.extend((f'{point}\t' if i==0 else '\t')+f'{value.real:.17g},{value.imag:.17g}'
                             for i,value in enumerate(values))
            (root/f'ac_{identifier}_{col}.raw').write_text('\n'.join(lines)+'\n',encoding='ascii')
    write_raw(root/'op.raw',op)
    return scene,reduction,dc_root,root,frequency


def test_compact_import_recomputes_DC_then_all_raw_columns(tmp_path,monkeypatch):
    scene,reduction,dc_root,root,f=compact_run(tmp_path,monkeypatch)
    result=reader.read_compacts(scene,reduction,dc_root,f,root)
    assert len(result['responses'])==6 and not result['physical_eligibility']
    assert result['source_dc_receipt_id']=='synthetic-control-not-execution'
    for item in result['responses']:
        assert item['model_unchanged']
        assert item['Y_S'].shape[0]==3
        assert item['checks']['maximum_relative_KCL']<1e-14


@pytest.mark.parametrize('change',['dc_power','column_missing','frequency','deck','model','source_count'])
def test_compact_import_rejects_corrupt_bound_input(tmp_path,monkeypatch,change):
    scene,reduction,dc_root,root,f=compact_run(tmp_path,monkeypatch)
    if change=='dc_power':
        result=yaml_io.read_yaml(dc_root/'result.yaml'); result['total_supply_power_W']=.001
        yaml_io.write_yaml(dc_root/'result.yaml',result,overwrite=True)
    if change=='column_missing': (root/'ac_Q1_3.raw').unlink()
    if change=='frequency':
        p=root/'ac_Q1_3.raw'; p.write_text(p.read_text().replace('60000000000','60500000000'))
    if change=='deck':
        p=root/'circuit.cir'; p.write_text(p.read_text().replace('Nx=10','Nx=9'))
    if change=='model': (root/'models/sg13g2_hbt_mod.lib').write_text('changed model')
    if change=='source_count':
        result=yaml_io.read_yaml(root/'summary.yaml'); result['source_columns']=17
        yaml_io.write_yaml(root/'summary.yaml',result,overwrite=True)
    with pytest.raises((ValueError,FileNotFoundError)):
        reader.read_compacts(scene,reduction,dc_root,f,root)
