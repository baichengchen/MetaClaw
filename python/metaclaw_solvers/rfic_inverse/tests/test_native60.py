"""Native-deck and independent raw-array contracts, without solver execution."""
from copy import deepcopy
import numpy as np
import pytest

from metaclaw_solvers.rfic_inverse.design60 import compile_candidate60
from metaclaw_solvers.rfic_inverse.dc60 import physical_electrodes
from metaclaw_solvers.rfic_inverse.native60 import compile_deck, verify_basis, readback, ORDERS


def inputs():
    scene = compile_candidate60()
    names = [r['id'] for r in physical_electrodes(scene)]
    t = np.zeros(len(names)); t[names.index('C')] = 1; t[names.index('VCC')] = -1
    geometry = dict(conductors=deepcopy(scene['numerical_geometry']['conductors']), electrodes=physical_electrodes(scene))
    reduction = dict(geometry_input=geometry, terminals=names, G_S=(np.outer(t,t)/2).tolist(),
        dc_branches=[dict(kind='R', p='C', n='VCC', value=2., method='qualified_static_conduction')])
    # Synthetic contract fixture; it is never dispatched or reported as native.
    dc = dict(schema='metahz.rfic60-conditional-physical-dc/1', geometry_input=geometry,
        candidate_id=scene['candidate_id'], parameters=scene['parameters'], bias=scene['bias'],
        operating_point_violations=[], solver=dict(native_executed=True), devices={},
        node_voltages_V={name: 0. for name in names + ['BN']},
        operating_point=dict(vbe_V=.85, vce_V=1., collector_current_A=.008, temperature_C=27.))
    dc['node_voltages_V'].update(B=.85, C=1., VCC=1.2, VBIAS=1.05)
    for d in scene['partition']['devices']:
        dc['devices'][d['id']] = dict(terminal_voltages_V={t: dc['node_voltages_V'][node] for t,node in d['terminals'].items()},
            terminal_currents_into_A={t: 0. for t in d['terminals']}, temperature_C=27.)
    dc['devices']['Q1']['terminal_currents_into_A'].update(C=.008, B=.00008, E=-.00808)
    return scene, reduction, dc


def test_closed_models_complete_distinct_terminals_and_exact_grid():
    scene, reduction, dc = inputs()
    deck, regular = compile_deck(scene, reduction, dc, [58e9,59e9,60e9,61e9,62e9])
    assert regular and deck.count('\nac lin 5 ') == 18
    assert 'npn13G2 Nx=10 Ny=1 selft=1 dtemp=0' in deck
    assert 'VC_Q1_BN I_Q1_BN 0' in deck and 'VC_TAP_SUB I_TAP_SUB 0' in deck
    assert ' R=81.666666666666' in deck
    assert 'RDC' not in deck and 'RPORT' not in deck
    assert 'write ac_Q1_3.raw v(I_Q1_C) i(VC_Q1_C)' in deck
    irregular, regular = compile_deck(scene,reduction,dc,[58e9,60e9,61e9])
    assert not regular and irregular.count('\nac lin 1 ') == 54


@pytest.mark.parametrize('change', ['bias','terminal','geometry','model','frequency'])
def test_native_inputs_reject_mismatch_before_dispatch(change):
    scene,reduction,dc = inputs(); freq=[60e9]
    if change=='bias': dc['bias']=dict(scene['bias'],collector_supply_V=1.4)
    if change=='terminal': del dc['devices']['Q1']['terminal_voltages_V']['BN']
    if change=='geometry': dc['geometry_input']={}
    if change=='model': scene['partition']['devices'][0]['parameters']['Nx']=8
    if change=='frequency': freq=[66e9]
    with pytest.raises(ValueError): compile_deck(scene,reduction,dc,freq)


@pytest.mark.parametrize('change', ['vbe', 'vce', 'current', 'temperature', 'KCL',
                                   'shared_node', 'missing_node', 'nonfinite_node',
                                   'supply', 'summary', 'missing_summary', 'nonfinite_summary'])
def test_declared_clean_metadata_cannot_bypass_actual_DC_admission(change):
    scene, reduction, dc = inputs()
    q = dc['devices']['Q1']
    if change == 'vbe':
        q['terminal_voltages_V']['B'] = dc['node_voltages_V']['B'] = .5
        dc['operating_point']['vbe_V'] = .5
    if change == 'vce':
        q['terminal_voltages_V']['C'] = dc['node_voltages_V']['C'] = 1.7
        dc['operating_point']['vce_V'] = 1.7
    if change == 'current':
        q['terminal_currents_into_A'].update(C=.031, E=-.03108)
        dc['operating_point']['collector_current_A'] = .031
    if change == 'temperature':
        q['temperature_C'] = dc['operating_point']['temperature_C'] = 126.
    if change == 'KCL': q['terminal_currents_into_A']['BN'] = .001
    if change == 'shared_node': dc['devices']['TAP']['terminal_voltages_V']['SUB'] = .1
    if change == 'missing_node': del dc['node_voltages_V']['BN']
    if change == 'nonfinite_node': dc['node_voltages_V']['C'] = float('nan')
    if change == 'supply': dc['node_voltages_V']['VCC'] = 1.3
    if change == 'summary': dc['operating_point']['vbe_V'] = .9
    if change == 'missing_summary': del dc['operating_point']
    if change == 'nonfinite_summary': dc['operating_point']['collector_current_A'] = float('nan')
    assert dc['operating_point_violations'] == []
    with pytest.raises(ValueError):
        compile_deck(scene, reduction, dc, [60e9])


def test_full_native_nonreciprocal_conservation_and_missing_return_fail():
    # Independent three-node current-transfer model, including nonreciprocal gm.
    y=np.array([[2,-1,-1],[-4,5,-1],[2,-4,2]],complex)[None]
    v=np.eye(3)[None]
    assert verify_basis(v,y)['maximum_relative_KCL']==0
    bad=y.copy(); bad[0,2,0]+=.01
    with pytest.raises(ValueError,match='KCL'): verify_basis(v,bad)
    with pytest.raises(ValueError,match='independent'): verify_basis(v*.9,y)


def test_independent_raw_readback_refuses_wrong_dc_and_frequency(monkeypatch,tmp_path):
    scene,reduction,dc=inputs(); op={}; samples={}
    deck, _ = compile_deck(scene,reduction,dc,[60e9])
    (tmp_path/'circuit.cir').write_text(deck, encoding='ascii')
    for d in scene['partition']['devices']:
        name,order=d['id'],ORDERS[d['model']]; n=len(order)
        y=np.eye(n)*n-np.ones((n,n))
        for t in order:
            op[f'v(i_{name}_{t})'.lower()]=np.array([dc['devices'][name]['terminal_voltages_V'][t]])
            op[f'i(vc_{name}_{t})'.lower()]=np.array([-dc['devices'][name]['terminal_currents_into_A'][t]])
        for col in range(n):
            sample={'frequency':np.array([60e9])}
            for row,t in enumerate(order):
                sample[f'v(i_{name}_{t})'.lower()]=np.array([float(row==col)])
                sample[f'i(vc_{name}_{t})'.lower()]=np.array([-y[row,col]])
            samples[f'ac_{name}_{col}_0.raw']=sample
    op['v(xq1.t)']=np.array([0.]); samples['op.raw']=op
    def save_op():
        names=list(op)
        lines=['Title: synthetic native reader control','Plotname: Operating Point',
            'Flags: real',f'No. Variables: {len(names)}','No. Points: 1','Variables:']
        lines += [f'{i}\t{name}\tvoltage' for i,name in enumerate(names)]
        lines += ['Values:']+[('0\t' if i==0 else '\t')+f'{op[name][0]:.17g}' for i,name in enumerate(names)]
        (tmp_path/'op.raw').write_text('\n'.join(lines)+'\n',encoding='ascii')
    save_op()
    def save_ac():
        for filename, sample in samples.items():
            if filename=='op.raw':continue
            names=list(sample)
            lines=['Title: synthetic native reader control','Plotname: AC Analysis',
                'Flags: complex',f'No. Variables: {len(names)}','No. Points: 1','Variables:']
            lines += [f'{i}\t{name}\tvoltage' for i,name in enumerate(names)]
            lines += ['Values:']
            for i,name in enumerate(names):
                z=complex(sample[name][0]);lines.append(('0\t' if i==0 else '\t')+f'{z.real:.17g},{z.imag:.17g}')
            (tmp_path/filename).write_text('\n'.join(lines)+'\n',encoding='ascii')
    save_ac()
    result=readback(scene,reduction,dc,[60e9],tmp_path,regular=False)
    assert len(result)==6 and result[0]['terminal_order']==['c','b','e','bn']
    assert all('model_unchanged' not in r for r in result)
    assert all(r['eligible_for_physical_RF_search'] is False for r in result)
    (tmp_path/'circuit.cir').write_text(deck.replace('Nx=10','Nx=8'), encoding='ascii')
    with pytest.raises(ValueError,match='Retained native deck'): readback(scene,reduction,dc,[60e9],tmp_path,regular=False)
    (tmp_path/'circuit.cir').write_text(deck, encoding='ascii')
    samples['ac_Q1_0_0.raw']['frequency']=np.array([59e9])
    save_ac()
    with pytest.raises(ValueError,match='frequency'): readback(scene,reduction,dc,[60e9],tmp_path,regular=False)
    samples['ac_Q1_0_0.raw']['frequency']=np.array([60e9])
    save_ac()
    op['i(vc_q1_c)']=np.array([.001])
    save_op()
    with pytest.raises(ValueError,match='operating point'): readback(scene,reduction,dc,[60e9],tmp_path,regular=False)
