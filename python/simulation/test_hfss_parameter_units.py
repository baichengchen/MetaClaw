"""All declared independent-parameter dimensions, without launching AEDT."""
from pathlib import Path
from types import SimpleNamespace

import pytest

from simulation.adapters.hfss_adapter import render_hfss_pyaedt_script, _hfss_parameter_contract
from simulation.adapters.hfss_construction import parameter_units as units


@pytest.fixture(scope='module')
def backend():
    namespace = {'__name__': '__parameter_unit_test__', '__file__': __file__}
    exec(compile(render_hfss_pyaedt_script(), '<parameter-unit-helper>', 'exec'), namespace)
    return namespace


def source():
    return {'parameters': [dict(id=dimension, name=dimension, dimension=dimension, unit=unit,
        value=5.029999999999999, backend_names={'hfss': 'mc_'+dimension})
        for dimension,unit in units.HFSS_PARAMETER_UNITS.items()]}


class App:
    def __init__(self, backend, simir, *, changed=None):
        self.backend = backend
        self.declarations = {row['backend_name']: row for row in backend['parameter_contract_validation_payload'](simir)['contract']['declarations']}
        self.expressions = {}; self.changed = changed; self.descriptions = {}
        self.oproject = SimpleNamespace(GetName=lambda:'Project', GetVariableValue=lambda name:self.expressions[name])
        self.odesign = SimpleNamespace(GetName=lambda:'Model', GetVariableValue=lambda name:self.expressions[name])
        self.variable_manager = SimpleNamespace(variables={}, set_variable=self.set_variable)
    def set_variable(self, **kwargs):
        row = self.declarations[kwargs['name']]
        self.expressions[kwargs['name']] = kwargs['expression']
        self.descriptions[kwargs['name']] = kwargs['description']
        value, unit = row['value'], row['native_storage']['native_variable_unit']
        if self.changed:
            value, unit = self.changed(row, value, unit)
        self.variable_manager.variables[kwargs['name']] = SimpleNamespace(numeric_value=value, units=unit)
        return True
    def __getitem__(self, name): return self.expressions[name]


def test_one_shared_policy_covers_every_supported_emitted_dimension(backend):
    simir = source()
    assert backend['_NATIVE_PARAMETER_UNIT_SOURCE'] == Path(units.__file__).read_text(encoding='utf-8')
    assert _hfss_parameter_contract(simir) == backend['parameter_contract_validation_payload'](simir)['contract']
    result = backend['create_design_parameters'](App(backend, simir), simir)
    rows = {row['dimension']: row for row in result['readbacks']}
    assert len(rows) == 10 and all(row['evaluated_unit_verified'] for row in rows.values())
    for dimension in ('conductivity', 'density'):
        row = rows[dimension]
        assert row['initial_expression'] == '5.029999999999999'
        assert row['native_storage']['mode'] == 'material_si_scalar'
        assert row['native_storage']['physical_source_units_preserved']
        assert row['unit'] == units.HFSS_PARAMETER_UNITS[dimension]
        assert row['unit'] in row['native_variable_description']
    assert not rows['density']['native_storage']['material_property_context']['em_property_lowering_supported']


def test_all_native_quantity_suffixes_exist_in_installed_official_registry():
    from ansys.aedt.core.generic.constants import AEDT_UNITS
    from ansys.aedt.core.modules.material import MatProperties
    for dimension, system in units.PARAMETER_UNIT_SYSTEMS.items():
        assert units.HFSS_PARAMETER_BACKEND_UNITS[dimension] in AEDT_UNITS[system]
    for dimension, context in units.MATERIAL_SI_CONTEXTS.items():
        assert MatProperties.get_defaultunit(context['native_property']) == context['documented_default_unit']
    assert not any('S_per_meter' in table or 'kg_per_meter_cubed' in table for table in AEDT_UNITS.values())


def test_evaluated_quantity_converts_actual_units_to_declared_coordinates(backend):
    simir = source()
    def observed(row, value, unit):
        if row['dimension'] == 'length': return value/1000., 'meter'
        if row['dimension'] == 'frequency': return value*1e9, 'Hz'
        if row['dimension'] == 'time': return value*1e-9, 's'
        return value, unit
    result = backend['create_design_parameters'](App(backend, simir, changed=observed), simir)
    for row in result['readbacks']:
        assert abs(row['evaluated_value_in_source_unit']-row['value']) <= 1e-12


@pytest.mark.parametrize('dimension,wrong_unit', [('length','GHz'),('conductivity','S/m'),('density','kg/m^3'),('electric_field','mm')])
def test_wrong_evaluated_storage_units_are_rejected(backend, dimension, wrong_unit):
    simir = source()
    app = App(backend, simir, changed=lambda row,value,unit: (value,wrong_unit) if row['dimension'] == dimension else (value,unit))
    with pytest.raises(RuntimeError, match='evaluated readback'):
        backend['create_design_parameters'](app, simir)


def test_unknown_dimension_or_source_unit_never_uses_scalar_fallback():
    for dimension, unit in [('unknown','1'),('conductivity','S/cm'),('length','meter')]:
        with pytest.raises(ValueError): units.parameter_storage_spec(dimension, unit)


def test_material_consumer_retains_explicit_si_binding_and_reference(backend):
    simir = source()
    material = {'id': 'M', 'domains': {'em': {'conductivity': {'kind': 'constant',
                'value': {'parameter_id': 'conductivity'}, 'unit': 'S/m'}}}}
    setter = backend['material_definition_spec'](material, simir)['setters'][0]
    assert setter['expression'] == '$mc_conductivity'
    assert setter['native_property_unit'] == 'S/m'
    assert setter['unit_binding'] == 'documented_material_property_SI'
    assert setter['parameterized'] is True
    material['domains']['em']['conductivity']['value'] = 10.
    setter = backend['material_definition_spec'](material, simir)['setters'][0]
    assert setter['expression'] == '10'
    assert setter['nominal'] == 10.
