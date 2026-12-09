"""Actual ASCII raw-file corruption reaches the characterization consumer."""
from copy import deepcopy
import numpy as np
import pytest
from metaclaw_solvers.rfic_inverse import native60
from metaclaw_solvers.rfic_inverse.tests.test_native60 import inputs


@pytest.fixture(scope='module')
def original():
    return inputs()


def write_raw(path,values,*,plot='AC Analysis',points=1,complex_values=False):
    names=list(values)
    lines=['Title: synthetic reader control',f'Plotname: {plot}',
           'Flags: '+('complex' if complex_values else 'real'),
           f'No. Variables: {len(names)}',f'No. Points: {points}','Variables:']
    lines += [f'{i}\t{name}\tvoltage' for i,name in enumerate(names)]
    lines += ['Values:']
    for p in range(points):
        for i,name in enumerate(names):
            z=complex(values[name])
            value=f'{z.real:.17g},{z.imag:.17g}' if complex_values else f'{z.real:.17g}'
            lines.append((f'{p}\t' if i==0 else '\t')+value)
    path.write_text('\n'.join(lines)+'\n',encoding='ascii')


def prepare(root,original):
    scene,reduction,dc=deepcopy(original);op={'v(xq1.t)':0.};samples={}
    deck,regular=native60.compile_deck(scene,reduction,dc,[60e9]);assert regular is False
    (root/'circuit.cir').write_text(deck,encoding='ascii')
    for device in scene['partition']['devices']:
        name=device['id'];order=native60.ORDERS[device['model']];n=len(order)
        y=np.eye(n)*n-np.ones((n,n))
        for t in order:
            op[f'v(i_{name}_{t})'.lower()]=dc['devices'][name]['terminal_voltages_V'][t]
            op[f'i(vc_{name}_{t})'.lower()]=-dc['devices'][name]['terminal_currents_into_A'][t]
        for column in range(n):
            values={'frequency':60e9}
            for row,t in enumerate(order):
                values[f'v(i_{name}_{t})'.lower()]=float(row==column)
                values[f'i(vc_{name}_{t})'.lower()]=-y[row,column]
            filename=f'ac_{name}_{column}_0.raw';samples[filename]=values
            write_raw(root/filename,values,complex_values=True)
    write_raw(root/'op.raw',op,plot='Operating Point')
    return scene,reduction,dc,op,samples


def test_actual_raw_unchanged_characterization_control(tmp_path,original):
    scene,reduction,dc,_,_=prepare(tmp_path,original)
    result=native60.readback(scene,reduction,dc,[60e9],tmp_path,regular=False)
    assert len(result)==6 and sum(len(r['terminal_order']) for r in result)==18
    assert all(r['eligible_for_physical_RF_search'] is False for r in result)


@pytest.mark.parametrize('change',['extra_point','imaginary_dc','wrong_plot','duplicate_vector','imaginary_frequency'])
def test_corrupt_raw_cannot_qualify_by_discarding_information(tmp_path,original,change):
    scene,reduction,dc,op,samples=prepare(tmp_path,original)
    if change=='extra_point':write_raw(tmp_path/'op.raw',op,plot='Operating Point',points=2)
    elif change=='imaginary_dc':
        op['v(i_q1_c)']+=.125j
        write_raw(tmp_path/'op.raw',op,plot='Operating Point',complex_values=True)
    elif change=='wrong_plot':write_raw(tmp_path/'op.raw',op,plot='Transient Analysis')
    elif change=='duplicate_vector':
        text=(tmp_path/'op.raw').read_text();count=len(op)
        text=text.replace(f'No. Variables: {count}',f'No. Variables: {count+1}')
        text=text.replace('Values:',f'{count}\tv(i_q1_c)\tvoltage\nValues:')
        (tmp_path/'op.raw').write_text(text+f'\t{op["v(i_q1_c)"]:.17g}\n')
    else:
        values=samples['ac_Q1_0_0.raw'];values['frequency']+=1j
        write_raw(tmp_path/'ac_Q1_0_0.raw',values,complex_values=True)
    with pytest.raises(ValueError):
        native60.readback(scene,reduction,dc,[60e9],tmp_path,regular=False)


@pytest.mark.parametrize('change',['plot','duplicate_vector','duplicate_header','point_index','triple_complex','missing_point'])
def test_ac_corruption_is_rejected_at_actual_consumer(tmp_path,original,change):
    scene,reduction,dc,_,samples=prepare(tmp_path,original)
    path=tmp_path/'ac_Q1_0_0.raw';text=path.read_text(encoding='ascii')
    if change=='plot':text=text.replace('AC Analysis','Transient Analysis')
    elif change=='duplicate_header':text=text.replace('No. Points: 1','No. Points: 9\nNo. Points: 1')
    elif change=='point_index':text=text.replace('0\t60000000000,0','8\t60000000000,0')
    elif change=='triple_complex':text=text.replace('60000000000,0','60000000000,0,99')
    elif change=='missing_point':text=text.replace('No. Points: 1','No. Points: 2')
    else:
        count=len(samples[path.name]);text=text.replace(f'No. Variables: {count}',f'No. Variables: {count+1}')
        text=text.replace('Values:',f'{count}\tv(i_q1_c)\tvoltage\nValues:')+'\t1,0\n'
    path.write_text(text,encoding='ascii')
    with pytest.raises(ValueError):native60.readback(scene,reduction,dc,[60e9],tmp_path,regular=False)
