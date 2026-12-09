from copy import deepcopy
import numpy as np
import pytest
from metaclaw_solvers.rfic_array import switch_native as native
from metaclaw_solvers.rfic_array.records import Blocked


def request():
    return dict(architecture='monolithic_on_die',design_revision_id='rev_0001',component_id='pc_ch_00.switch',
                kind='device',parameters=dict(width_um=20.,gate_length_um=.13,fingers=4,
                    gate_high_v=1.2,gate_resistance_ohm=1000.),frequencies_hz=[59e9,60e9,61e9],state=1)


def test_geometry_and_state_enter_actual_pdk_netlist():
    a=request(); b=deepcopy(a); b['parameters']['width_um']=40
    c=deepcopy(a); c['state']=0
    assert len({native.compile_deck(r) for r in (a,b,c)}) == 3
    assert 'sg13_lv_nmos' in native.compile_deck(a)
    assert 'rfmode=1 pre_layout=1' in native.compile_deck(a)
    assert 'pre_osdi models/psp103_nqs.osdi' in native.compile_deck(a)


def test_bounds_reject_illegal_finger_and_nonfinite():
    a=request(); a['parameters']['fingers']=1
    with pytest.raises(ValueError,match='finger width'): native.validate(a)
    a=request(); a['parameters']['gate_high_v']=float('nan')
    with pytest.raises(ValueError): native.validate(a)


def test_no_launch_without_family(tmp_path,monkeypatch):
    monkeypatch.setattr(native,'_snapshot_models',lambda *_:pytest.fail('must not resolve/start'))
    with pytest.raises(Blocked): native.evaluate(request(),tmp_path/'run',ledger=None)


def test_admittance_sign_asymmetric_fixture(tmp_path,monkeypatch):
    wanted=np.array([[.03+.01j,-.02],[-.019,.025+.02j]])
    def raw(path):
        source=int(path.stem.split('_')[-1]); fi=int(path.stem.split('_')[1])
        return {'frequency':np.array([request()['frequencies_hz'][fi]]),
                'i(vport0)':np.array([-wanted[0,source]]),'i(vport1)':np.array([-wanted[1,source]])}
    monkeypatch.setattr(native,'parse_raw',raw)
    y,s=native._read_network(request(),tmp_path)
    assert np.allclose(y,[wanted]*3)
    assert np.allclose((np.eye(2)-s[0])@np.linalg.inv(np.eye(2)+s[0])/50,wanted)


def test_phase_cell_keeps_both_branches_and_eight_devices():
    r=request(); r['kind']='phase_cell'; r['parameters']=dict(series_width_um=20.,shunt_width_um=10.,
        series_fingers=4,shunt_fingers=2,gate_length_um=.13,reference_length_um=200.,
        delay_extra_length_um=1249.13524,line_impedance_ohm=50.,line_eps_eff=4.,
        gate_high_v=1.2,gate_resistance_ohm=1000.)
    deck=native.compile_deck(r)
    assert deck.count('sg13_lv_nmos')==8
    assert 'T_tl_ref' in deck and 'T_tl_dly' in deck
    assert deck.count('R_m_')==8
