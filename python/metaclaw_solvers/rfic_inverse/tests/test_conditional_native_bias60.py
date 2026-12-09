"""Manufactured electrical/raw controls; none are actual native evidence."""
from copy import deepcopy
from pathlib import Path
import gzip,json
import numpy as np
import pytest
from metaclaw_solvers.rfic_inverse import conditional_native_bias60 as native
from metaclaw_solvers.rfic_inverse import conditional_interface60 as interface


@pytest.fixture(scope='module')
def control():
    with gzip.open(Path(__file__).parent/'fixtures/conditional_s1_source.json.gz','rt') as f:scene=json.load(f)
    descriptor=interface.compile_conditional_interface(scene);names=tuple(descriptor['unique_caps'])
    index={n:i for i,n in enumerate(names)};g=np.zeros((26,26))
    def branch(a,b,value):
        v=np.zeros(26);v[index[a]]=1;v[index[b]]=-1
        g[:]+=value*np.outer(v,v)
    # Independently chosen exact resistor/DC control. This is not the actual
    # S1 static matrix, transistor model evaluation, or a proposed amplifier.
    branch('VCC','C',.001/.3)
    branch('E','LOCAL_RETURN_VCC',.00101/.01)
    branch('VBIAS','B',.00001/.04)
    branch('LOCAL_RETURN_VBIAS','LOCAL_RETURN_VCC',.00001/.2)
    reduction=native.bind_reduction(scene,descriptor,names,g,g.copy())
    potential=dict.fromkeys(names,0.)
    potential.update(C=.9,E=.01,B=.81,VCC=1.2,VBIAS=.85,LOCAL_RETURN_VBIAS=-.2,
                     RF_OUT=.3,LOCAL_RETURN_RF_OUT=.3)
    raw={f'v({n})'.lower():value for n,value in potential.items()}
    for device in scene['partition']['devices']:
        for terminal,node in device['terminals'].items():
            raw[f'v(I_{device["id"]}_{terminal})'.lower()]=potential[node]
            raw[f'i(VS_{device["id"]}_{terminal})'.lower()]=0.
    raw.update({'i(vs_q1_c)':.001,'i(vs_q1_b)':.00001,'i(vs_q1_e)':-.00101,
                'i(vvcc)':-.001,'i(vvbias)':-.00001,'i(vgauge)':0.,'v(xq1.t)':0.})
    return scene,reduction,raw


def write_raw(path,raw):
    lines=['Title: manufactured control only','Date: fixed source control','Plotname: Operating Point',
        'Flags: real',f'No. Variables: {len(raw)}','No. Points: 1','Variables:']
    lines += [f'{i}\t{name}\tvoltage' for i,name in enumerate(raw)]
    lines+=['Values:']+[f'{"0 " if i==0 else ""}{value:.17g}' for i,value in enumerate(raw.values())]
    path.write_text('\n'.join(lines)+'\n',encoding='ascii')


def case(tmp_path,control):
    scene,reduction,raw=control
    (tmp_path/'circuit.cir').write_text(native.compile_dc_deck(scene,reduction),encoding='ascii')
    write_raw(tmp_path/'op.raw',raw)
    return scene,reduction


def test_independent_full_contact_kcl_power_and_distinct_returns(control):
    scene,reduction,raw=control
    result=native._observe(scene,reduction,raw)
    assert result['metrics']['numerical_gates_passed']
    assert result['metrics']['original_contact_KCL_relative']<1e-14
    assert result['metrics']['original_power_balance_relative']<1e-14
    assert result['operating_point_violations']==[]
    assert result['node_voltages_V']['LOCAL_RETURN_VBIAS']==-.2
    assert result['node_voltages_V']['LOCAL_RETURN_RF_OUT']==.3
    assert result['supplies']['VBIAS']['voltage_V']==1.05
    assert result['total_supply_power_W']==pytest.approx(.0012105,abs=1e-18)
    assert len(result['devices'])==6
    assert sum(len(d['terminal_currents_into_A']) for d in result['devices'].values())==18


def test_actual_source_binding_and_bounded_raw_replay_preserve_evidence_layer(tmp_path,control):
    scene,reduction=case(tmp_path,control)
    point=native.readback_native_point(scene,reduction,tmp_path,solver_receipt={'native_executed':True})
    assert point['raw_operating_point_verified'] and not point['native_evidence_verified']
    assert not point['physical_eligibility'] and not point['physical_interface_qualified']
    assert native.validate_native_point(scene,reduction,point)==(tmp_path/'circuit.cir').read_text()


@pytest.mark.parametrize('kind',['supply_return','sensor_voltage','current_sign','gauge','model_limit'])
def test_observed_physical_quantities_cannot_be_inferred_or_repaired(control,kind):
    scene,reduction,original=control;raw=original.copy()
    if kind=='supply_return':raw['v(local_return_vbias)']=0.
    elif kind=='sensor_voltage':raw['v(i_q1_b)']+=.01
    elif kind=='current_sign':raw['i(vs_q1_c)']*=-1
    elif kind=='gauge':raw['i(vgauge)']=.001
    else:raw['v(xq1.t)']=1000.
    if kind=='supply_return':
        with pytest.raises(ValueError,match='local supply'):native._observe(scene,reduction,raw)
    else:
        result=native._observe(scene,reduction,raw)
        assert not result['metrics']['numerical_gates_passed'] or result['operating_point_violations']


@pytest.mark.parametrize('missing',['v(q1_bn)','v(rstab_bn)','v(tap_sub)','v(local_return_vcc)',
                                   'i(vs_cin_tie)','i(vs_q1_bn)','i(vvbias)'])
def test_every_original_bulk_return_and_sensor_is_required(control,missing):
    scene,reduction,original=control;raw=original.copy();raw.pop(missing)
    with pytest.raises(KeyError):native._observe(scene,reduction,raw)


def test_nonfinite_observations_refused(control):
    scene,reduction,raw=control;raw=dict(raw);raw['i(vs_q1_c)']=float('nan')
    with pytest.raises(ValueError,match='Finite'):native._observe(scene,reduction,raw)


def test_exact_original_G_and_parameter_refusals(control):
    scene,reduction,raw=control
    bad=deepcopy(reduction);bad['G_S'][0,0]+=1
    with pytest.raises(ValueError):native.compile_dc_deck(scene,bad)
    bad=deepcopy(reduction);bad['parameters']['not_original']=1
    with pytest.raises(ValueError,match='binding'):native.compile_dc_deck(scene,bad)
    bad=deepcopy(reduction);bad['contact_ids'].reverse()
    with pytest.raises(ValueError,match='caps'):native.compile_dc_deck(scene,bad)


@pytest.mark.parametrize('kind',['duplicate','complex','points','index','truncated','nan','extra','header_duplicate'])
def test_raw_corruption_refused_before_observation(tmp_path,control,kind):
    raw=control[2];p=tmp_path/'op.raw';write_raw(p,raw);text=p.read_text()
    if kind=='duplicate':
        names=list(raw);text=text.replace('\t'+names[1]+'\t','\t'+names[0]+'\t')
    elif kind=='complex':text=text.replace('Flags: real','Flags: complex')
    elif kind=='points':text=text.replace('No. Points: 1','No. Points: 2')
    elif kind=='index':text=text.replace('Values:\n0 ','Values:\n1 ')
    elif kind=='truncated':text='\n'.join(text.splitlines()[:-1])+'\n'
    elif kind=='nan':text=text[:text.index('Values:')]+text[text.index('Values:'):].replace('0 ', '0 nan\n',1)
    elif kind=='extra':text+='1\n'
    else:text=text.replace('No. Points: 1','No. Points: 1\nNo. Points: 1')
    p.write_text(text)
    with pytest.raises(ValueError):native.read_op_raw(p)


def test_raw_byte_cap_before_read(tmp_path,monkeypatch):
    p=tmp_path/'op.raw';p.write_text('oversize')
    def refused(*a,**k):raise AssertionError('Payload read before byte admission')
    monkeypatch.setattr(Path,'read_text',refused)
    with pytest.raises(MemoryError):native.read_op_raw(p,max_raw_bytes=1)


def test_changed_native_deck_and_mutated_point_refused(tmp_path,control):
    scene,reduction=case(tmp_path,control)
    point=native.readback_native_point(scene,reduction,tmp_path)
    point['node_voltages_V']['E']+=1e-4
    with pytest.raises(ValueError,match='raw'):native.validate_native_point(scene,reduction,point)
    with (tmp_path/'circuit.cir').open('a') as f:f.write('* altered\n')
    with pytest.raises(ValueError,match='deck'):native.readback_native_point(scene,reduction,tmp_path)
