"""Independent output branch oracle and retained100fF actual phasors; no solve."""
from copy import deepcopy
import math
from pathlib import Path
import pytest
import numpy as np
from metaclaw_solvers.rfic_array import amplifier_output_block as output

REPO=Path(__file__).resolve().parents[4]
PDK=REPO/'tmp/rfic-amplifier-20260921/sources/IHP-Open-PDK/ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib'


def native_vectors():
    frequency=60e9;cap=100e-15;resistance=.055;current=.02-.01j;port=50*current
    internal=port+current/(2j*math.pi*frequency*cap);collector=internal+resistance*current
    return {k:np.asarray([v]) for k,v in {'frequency':frequency,'v(s2_collector)':collector,
        'v(xs2_c12.1)':internal,'v(rf_out)':port,'i(vp1)':current}.items()}


def test_output_loading_uses_internal_branch_and_peak_power_not_gain_inference():
    value=output.loading_sample(native_vectors(),frequency_hz=60e9,series_resistance_ohm=.055)
    assert value['intrinsic_capacitance_from_native_f']==pytest.approx(100e-15,rel=1e-12)
    assert value['series_impedance_ohm_ri']==pytest.approx([.055,-1/(2*math.pi*60e9*100e-15)],rel=1e-12)
    assert value['collector_branch_power_W']-value['external_branch_power_W']==pytest.approx(value['compact_series_loss_W'],rel=1e-10)
    assert value['compact_series_loss_W']==pytest.approx(.5*.055*(.02**2+.01**2))


@pytest.mark.parametrize('defect',['current_sign','internal','frequency','zero_current','nonfinite','missing','inductive'])
def test_changed_branch_or_unobservable_output_cannot_appear_valid(defect):
    raw=native_vectors()
    if defect=='current_sign':raw['i(vp1)'][0]*=-1
    elif defect=='internal':raw['v(xs2_c12.1)'][0]+=.1
    elif defect=='frequency':raw['frequency']=np.asarray([61e9])
    elif defect=='zero_current':raw['i(vp1)']=np.asarray([0j])
    elif defect=='nonfinite':raw['v(s2_collector)']=np.asarray([float('nan')])
    elif defect=='missing':raw.pop('v(xs2_c12.1)')
    elif defect=='inductive':
        i=raw['i(vp1)'][0];raw['v(xs2_c12.1)']=np.asarray([raw['v(rf_out)'][0]+20j*i])
        raw['v(s2_collector)']=np.asarray([raw['v(xs2_c12.1)'][0]+.055*i])
    with pytest.raises(ValueError):output.loading_sample(raw,frequency_hz=60e9,series_resistance_ohm=.055)


def test_actual_pdksizing_uses_upward_grid_when_coupling_bound_requires_it():
    value=output.reactance_recipe(PDK,minimum_frequency_hz=59e9,maximum_series_reactance_ohm=5.)
    assert value['required_capacitance_f']==pytest.approx(1/(2*math.pi*59e9*5.))
    assert value['recipe']['source_estimate_f']>=value['required_capacitance_f']
    assert value['nominal_estimated_reactance_ohm']<=5.
    assert value['recipe']['model_parameters']['w']>8.1e-6
    assert value['matched_gain_requirement_db']==20. and not value['rf_qualified'] and not value['adopted']
    # An impossible near-zero impedance cannot bypass maximum process size.
    with pytest.raises(ValueError):output.reactance_recipe(PDK,minimum_frequency_hz=59e9,maximum_series_reactance_ohm=1e-9)


@pytest.mark.parametrize('value',[True,0,-1,float('nan'),float('inf')])
def test_no_nonfinite_or_boolean_sizing(value):
    with pytest.raises(ValueError):output.reactance_recipe(PDK,minimum_frequency_hz=59e9,maximum_series_reactance_ohm=value)


def test_actual_rejected100ff_native_internal_phasors_preserve_rejection():
    task=Path((REPO/'tmp/rfic-codesign08/current-root.txt').read_text().strip())
    root=task/'pa-output-cmim-100ff-01'
    for index,frequency in enumerate(output.band.FREQUENCIES):
        observed=[output.loading_sample(output.single._analysis_raw(root/name),frequency_hz=frequency,series_resistance_ohm=.055)
                  for name in output.band.ac_names(index)]
        assert observed[0]['intrinsic_capacitance_from_native_f']==pytest.approx(observed[1]['intrinsic_capacitance_from_native_f'],rel=1e-8)
        assert 95e-15<observed[0]['intrinsic_capacitance_from_native_f']<105e-15
        assert observed[0]['series_impedance_ohm_ri'][1]<-25.
    # This reads raw evidence only and does not turn its matching into PASS.

