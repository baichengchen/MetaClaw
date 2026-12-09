"""Native report boundary tests: identity, units, frequency and reference waves."""
from types import SimpleNamespace
from copy import deepcopy
import numpy as np
import pytest
from metaclaw_solvers.rfic_array_em import readback


def native_report(*,frequency=60.,unit='GHz',impedance=50.,data_unit='ohm'):
    class Data:
        units_sweeps={'Freq':unit}
        def __init__(self,expressions):
            self.expressions=expressions
            self.units_data={e:(data_unit if e.startswith('Zo(') else '') for e in expressions}
        def get_expression_data(self,expression,*,formula,convert_to_SI,sweeps):
            assert not convert_to_SI and sweeps=='Freq'
            value=complex(impedance if expression.startswith('Zo(') else .1+.2j)
            return [frequency],[value.real if formula=='real' else value.imag]
    def get_solution_data(**kwargs):
        assert kwargs['setup_sweep_name']=='array_aperture : ArrayDiscrete'
        assert kwargs['variations']=={'Freq':['60000000000Hz']}
        return Data(kwargs['expressions'])
    return SimpleNamespace(post=SimpleNamespace(get_solution_data=get_solution_data))


def plan():
    return {'setup_sweep':'array_aperture : ArrayDiscrete','frequency_hz':60e9,
            'port_ids':['p0','p1'],'native_port_names':{'p0':'p0','p1':'p1'}}


def test_full_network_retains_complex_values_and_actual_references():
    matrix,z=readback.read_network(native_report(),plan())
    assert matrix.shape==(2,2) and np.all(matrix==.1+.2j) and z==[50.,50.]


@pytest.mark.parametrize('options,message',[
    ({'frequency':61.},'one-frequency'),({'unit':'invalid'},'frequency units'),
    ({'impedance':50.+.01j},'renormalization'),({'impedance':75.},'renormalization'),
    ({'data_unit':'V'},'units differ'),
])
def test_native_network_rejects_wrong_frequency_units_or_wave_reference(options,message):
    with pytest.raises(ValueError,match=message):readback.read_network(native_report(**options),plan())


def test_saved_power_sphere_rejects_missing_coverage_and_changed_origin(monkeypatch):
    assignments={'CSDefinition':'Theta-Phi','Polarization':'Linear',
        'UseCustomRadiationSurface':'false','UseLocalCS':'false',
        'ThetaStart':'0deg','ThetaStop':'180deg','ThetaStep':'5deg',
        'PhiStart':'0deg','PhiStop':'355deg','PhiStep':'5deg'}
    def node(name,children=(),assignments=None):return {'name':name,'children':list(children),'assignments':assignments or {}}
    tree=node('HFSSModel',[node('RadField',[node('FarFieldSetups',[node('RFIC_PowerSphere',assignments=assignments)])])])
    monkeypatch.setattr(readback,'saved_tree',lambda _:deepcopy(tree))
    native=SimpleNamespace(odesign=SimpleNamespace(GetChildObject=lambda _:SimpleNamespace(GetChildNames=lambda:['RFIC_PowerSphere'])))
    assert readback.readback_power_sphere(native)['verified']
    assignments['ThetaStop']='90deg'
    with pytest.raises(ValueError,match='angular domain'):readback.readback_power_sphere(native)
    assignments['ThetaStop']='180deg';assignments['UseLocalCS']='true'
    with pytest.raises(ValueError,match='origin'):readback.readback_power_sphere(native)


def test_retained_native_full_array_port_paths_reject_direction_and_impedance_changes():
    from pathlib import Path
    from metaclaw_core import yaml_io
    from simulation.adapters.hfss_construction.saved_planar import _model_tree,child
    root=Path(__file__).resolve().parents[4]/'research/artifacts/rfic-array4x4-assembly-20261002'
    source=root/'hfss-solve-full-source-v5.yaml';model=root/'full-array-constructed-unqualified.aedt'
    if not model.is_file():pytest.skip('Retained native construction artifact unavailable')
    simir=yaml_io.read_yaml(source,max_bytes=16*1024**2)
    tree=_model_tree(model.read_bytes(),'HFSSDesign1')
    assert len(readback.saved_port_paths(simir,tree))==16
    altered=deepcopy(simir)
    line=altered['excitations'][0]['waveform']['integration_line']
    line['start'],line['end']=line['end'],line['start']
    with pytest.raises(ValueError,match='endpoint'):readback.saved_port_paths(altered,tree)
    p=child(child(child(tree,'BoundarySetup'),'Boundaries'),simir['excitations'][0]['id'])
    p['assignments']['Impedance']='75ohm'
    with pytest.raises(ValueError,match='impedance'):readback.saved_port_paths(simir,tree)
