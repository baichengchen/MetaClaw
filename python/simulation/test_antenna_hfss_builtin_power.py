"""Independent native power observations preserve signed values and failures."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from simulation.adapters.hfss_construction import antenna_builtin_power as power
from simulation.simir.antenna_scene import validate_hfss_numerics
from simulation.adapters.hfss_construction.data_protocol import require_yaml_path, document_bytes


class Data:
    units_sweeps={'Freq':'GHz'}
    def __init__(self, expression, unit='W'):
        self.expression=expression;self.units_data={expression:unit}
    def get_expression_data(self, expression, **kwargs):
        assert expression==self.expression and kwargs['convert_to_SI'] is False
        return [[60.],[-.4 if kwargs['formula']=='real' else .01]]
    def export_data_to_csv(self, output):
        Path(output).write_text('Freq [GHz];'+self.expression+' [W]\n60;-0.4\n');return True


def test_native_units_complex_sign_and_exact_frequency():
    result=power.read_quantity(Data('AcceptedPower','mW'),'AcceptedPower',[60e9])
    assert result['complex_values_w']==[[-.0004,.00001]]
    with pytest.raises(ValueError,match='unit'):
        power.read_quantity(Data('AcceptedPower',''),'AcceptedPower',[60e9])
    with pytest.raises(ValueError,match='frequency'):
        power.read_quantity(Data('AcceptedPower'),'AcceptedPower',[59e9])


@pytest.mark.parametrize('missing_units',[False,True])
def test_native_reports_cleanup_and_failure_retention(tmp_path,missing_units):
    calls=[];sphere=SimpleNamespace(name='MC_IndependentPowerSphere',props={'ThetaStep':'2deg'})
    sphere.delete=lambda: calls.append('delete_owned_sphere') or True
    def insert(**kwargs):
        calls.append(kwargs);return sphere
    def report(expression,solution,name):
        assert solution=='study_design : DesignSweep' and name==sphere.name
        return SimpleNamespace(get_solution_data=lambda:Data(expression,'' if missing_units else 'W'))
    hfss=SimpleNamespace(modeler=SimpleNamespace(object_names=['copper','PLA','Region']),
        field_setups=[],insert_infinite_sphere=insert,
        oradfield=SimpleNamespace(GetAntennaParameters=lambda _:['IncidentPower','AcceptedPower','RadiatedPower']),
        post=SimpleNamespace(reports_by_category=SimpleNamespace(antenna_parameters=report)))
    def write(path,value):
        with require_yaml_path(path).open('xb') as stream:stream.write(document_bytes(value))
    rf={'solution':'study_design : DesignSweep','frequencies_hz':[60e9],'s11':[[.3,.1]]}
    result=power.export(hfss,rf,tmp_path/'export',SimpleNamespace(write_json_create_once=write))
    assert result['all_native_quantities_observed'] is not missing_units
    assert calls[-1]=='delete_owned_sphere'
    assert result['sphere_removed'] and not result['qualified']
    assert len(result['native_files'])==4 and all(Path(p).is_file() for p in result['native_files'])
    if missing_units:
        assert len(result['errors'])==3
        assert 'accepted_minus_incident_times_one_minus_s_abs_squared_w' not in result
    else:
        assert result['accepted_minus_incident_times_one_minus_s_abs_squared_w']==pytest.approx([-.04])


@pytest.mark.parametrize('value',[
    {'port_profile_offset_m':25e-6}, {'port_profile':False,'port_profile_offset_m':25e-6},
    {'port_profile':True,'port_profile_offset_m':-1}, {'builtin_power_diagnostic':1}])
def test_diagnostic_controls_do_not_accept_implicit_or_invalid_values(value):
    with pytest.raises(ValueError):validate_hfss_numerics(value)


def test_diagnostic_controls_preserve_explicit_offset_and_boolean():
    result=validate_hfss_numerics({'port_profile':True,'port_profile_offset_m':25e-6,
        'builtin_power_diagnostic':True})
    assert result['port_profile_offset_m']==25e-6 and result['builtin_power_diagnostic'] is True
