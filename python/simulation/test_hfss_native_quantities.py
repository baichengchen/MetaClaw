"""Native quantity boundary regression matrix; no native software is launched."""
from copy import deepcopy
import math
import json
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

import pytest

from simulation.adapters.hfss_construction import quantities as q, setups, mesh_operations
from simulation.adapters.hfss_construction.material_assignment import _same_native_conductivity
from simulation.adapters.hfss_construction.unit_sources import _quantity as source_quantity
from simulation.adapters.hfss_adapter import render_hfss_pyaedt_script
from simulation.canonical_project_pipeline import preview_tool, recompile, TOOL
from simulation.hfss_readback import _frequency_from_variables


@pytest.fixture(scope='module')
def generated():
    namespace = {'__name__': '__quantity_test__', '__file__': __file__}
    exec(compile(render_hfss_pyaedt_script(), '<quantity-generated-runner>', 'exec'), namespace)
    return namespace


@pytest.mark.parametrize('expected,actual', [
    ('5.029999999999999mm', '5.03mm'), ('5.0300000 mm', '5.03mm'),
    ('5.03e-3mm', '.005030mm'), ('"5.03mm"', "'5.030mm'"),
    ('-0mm', '0mm'), ('1meter', '1m'), ('1µm', '1um'),
    ('1S_per_meter', '1S/m'), ('1GHz', '1.000GHz'),
])
def test_equivalent_literal_serialization(expected, actual, generated):
    assert q.expressions_equal(expected, actual)
    assert generated['native_quantities'].expressions_equal(expected, actual)


@pytest.mark.parametrize('expected,actual', [
    ('5.03mm', '5.03cm'), ('5.03mm', '5.03000001mm'), ('1m', '1Mm'),
    ('1mW', '1MW'), ('1GHz', '1GHz+0Hz'), ('Height', 'OtherHeight'),
    ('Height', 'Height+0mm'), ('Height', ' Height '), ('5mm', '5'),
    ('1e-999mm', '0mm'), ('1e-999mm', '1e-999mm'),
    ('1e309mm', '1e309mm'), ('NaN', 'NaN'), ('NaNbogus', 'NaNbogus'),
    ('+ NaN mm', '+ NaN mm'), ('InfGHz', 'InfGHz'), ('Infinitybogus', 'Infinitybogus'),
    ('0mm', '1e-300mm'), (True, 1), (float('nan'), float('nan')),
])
def test_literal_changes_and_invalid_numbers_fail_closed(expected, actual, generated):
    assert not q.expressions_equal(expected, actual)
    assert not generated['native_quantities'].expressions_equal(expected, actual)


def test_conversion_opt_in_preserves_expected_unit_absolute_tolerance():
    assert not q.quantities_equal('1mm', '.001m')
    assert q.quantities_equal('1mm', '.001m', allow_unit_conversion=True)
    assert not q.quantities_equal('1mm', '1GHz', allow_unit_conversion=True)
    policy = dict(allow_unit_conversion=True, rel_tol=0, abs_tol=1e-9)
    assert q.quantities_equal('1mm', '.0010000000005m', **policy)
    assert not q.quantities_equal('1mm', '.001000000002m', **policy)
    assert not q.quantities_equal('1e-320m', '1e-320nm', allow_unit_conversion=True)
    assert not q.numeric_equal(Decimal('1e-999'), 0)


@pytest.mark.parametrize('expected,actual,accepted', [
    (2, '2.0', True), (2, '2e0', True), (2, 2.9, False), (2, True, False),
    ('9007199254740992', '9007199254740993', False),
    ('9007199254740993', '9007199254740993.0', True),
    ('-9007199254740993', '-9007199254740992', False),
    ('1e309', '1e309', False), ('NaN', 'NaN', False), ('2mm', '2mm', False),
])
def test_integer_policy_is_exact_decimal_not_float_coercion(expected, actual, accepted, generated):
    assert q.integer_equal(expected, actual) is accepted
    assert generated['native_quantities'].integer_equal(expected, actual) is accepted


def test_generated_helper_embeds_exact_reviewed_source(generated):
    source = Path(q.__file__).read_text(encoding='utf-8')
    assert generated['_NATIVE_QUANTITY_SOURCE'] == source
    for exponent in range(-300, 301, 15):
        for mantissa in (1.0300000000000002, 3.141592653589793, 5.029999999999999, 9.876543210987654):
            value = mantissa*10.**exponent
            expected, observed = format(value, '.17g')+'mm', format(value, '.15g')+'mm'
            assert q.expressions_equal(expected, observed)
            assert generated['parameter_expression_matches'](expected, observed)
    assert q.expressions_equal('NativeReference', 'NativeReference')
    assert not generated['parameter_expression_matches']('0', '1e-13')
    assert not generated['parameter_expression_matches']('5.03mm', '5.030000000001mm')
    assert not q.numeric_equal(1., math.nextafter(1., math.inf)+1e-10)


def test_shared_cross_language_conformance_fixture(generated):
    path = Path(__file__).resolve().parents[2]/'rust/metaclaw-contracts/tests/fixtures/native_quantity.json'
    fixture = json.loads(path.read_text(encoding='utf-8'))
    assert fixture['schema'] == 'metaclaw.native-quantity-conformance/1'
    for row in fixture['cases']:
        policy = {'allow_unit_conversion': row['convert']}
        assert row['context'] in {'literal', 'admitted_expression'}
        for implementation in (q, generated['native_quantities']):
            actual = (implementation.admitted_expression_equal(row['expected'], row['observed'])
                      if row['context'] == 'admitted_expression' else
                      implementation.quantities_equal(row['expected'], row['observed'], **policy))
            assert actual is row['equal'], row['name']


def test_existing_setup_mesh_tolerances_and_exact_count_properties(generated):
    assert setups._matches('80000.00000000001MHz', '80GHz')
    assert not setups._matches('80GHz', '80mm')
    assert not setups._matches('0.001m', '1mm')  # Frequency is the only opt-in conversion here.
    assert setups._property_matches('MaximumPasses', '12.0', 12)
    assert not setups._property_matches('MaximumPasses', 12.5, 12)
    assert mesh_operations._same_length('5.03mm', '5.029999999999999mm')
    assert not mesh_operations._same_length('NaNmm', 'NaNmm')
    assert not mesh_operations._same_length('1Mm', '1mm')
    with pytest.raises(RuntimeError, match='property readback mismatch'):
        generated['setup_policy_readback'](SimpleNamespace(props={'MaximumPasses': 12.1}), {'props': {'MaximumPasses': 12}})


def test_native_material_literals_and_symbolic_dependencies(generated):
    reader = generated['material_property_readback']
    material = SimpleNamespace(permittivity=SimpleNamespace(value='5.03'))
    assert reader(material, 'permittivity', '5.029999999999999', 5.029999999999999, False)['evaluated'] == 5.03
    material.permittivity.value = 'mc_eps'; material.permittivity.evaluated_value = '5.0300'
    assert reader(material, 'permittivity', 'mc_eps', 5.03, True)['expression'] == 'mc_eps'
    material.permittivity.value = 'mc_eps_other'
    with pytest.raises(RuntimeError, match='expression readback'):
        reader(material, 'permittivity', 'mc_eps', 5.03, True)
    assert _same_native_conductivity('5.029999999999999', '5.03')
    assert not _same_native_conductivity('99999.99999999999', '100000')
    assert not _same_native_conductivity('5.03', '5.030001')
    assert not q.material_arguments_equal(['NAME:M', 'conductivity:=', '99999.99999999999'],
                                          ['NAME:M', 'conductivity:=', '100000'])
    assert not q.material_arguments_equal(['NAME:M', 'conductivity:=', '99999.99999999999999999'],
                                          ['NAME:M', 'conductivity:=', '100000'])
    material.conductivity = SimpleNamespace(value='infill_sigma', evaluated_value=100000.)
    with pytest.raises(RuntimeError, match='conductor classification'):
        reader(material, 'conductivity', 'infill_sigma', 99999.99999999999, True)
    material.conductivity.value = '100000'
    with pytest.raises(RuntimeError, match='conductor classification'):
        reader(material, 'conductivity', '99999.99999999999', 99999.99999999999, False)
    assert not generated['parameter_expression_matches']('99999.99999999999S_per_meter', '100000S_per_meter', 'conductivity')
    assert not q.native_inventory_equal({'variables': {'sigma': '99999.99999999999S_per_meter'}},
                                        {'variables': {'sigma': '100000S_per_meter'}},
                                        literal_variable_names={'sigma'}, conductivity_variable_names={'sigma'})


def test_saved_inventory_only_relaxes_declared_quantity_fields():
    before = {'inventory': {'project_name': 'P', 'project_variables': {'x': '5.029999999999999mm'},
        'designs': [{'name': 'D', 'units': 'mm', 'variables': {'ref': 'x'},
                    'bounds': [0, 0, 0, 5.029999999999999, 1, 1],
                    'objects': {'body': {'object_id': 83, 'model': True, 'bounds': [0, 0, 0, 5.029999999999999, 1, 1]}},
                    'excitations': ['Top:1', 'Top:2']}]},
        'material_definitions': {'M': ['NAME:M', 'permittivity:=', '5.029999999999999', 'conductivity:=', '0']}}
    after = deepcopy(before)
    after['inventory']['project_variables']['x'] = '5.03mm'
    after['inventory']['designs'][0]['bounds'][3] = '5.030mm'
    after['material_definitions']['M'][2] = '5.03'
    assert q.native_inventory_equal(before, after, literal_variable_names={'x'})
    for mutation in ('reference', 'bounds', 'id', 'boolean', 'order', 'unit', 'material_name'):
        changed = deepcopy(after); design = changed['inventory']['designs'][0]
        if mutation == 'reference': design['variables']['ref'] = 'x+0mm'
        if mutation == 'bounds': design['bounds'][3] = 5.031
        if mutation == 'id': design['objects']['body']['object_id'] = 84
        if mutation == 'boolean': design['objects']['body']['model'] = 1
        if mutation == 'order': design['excitations'].reverse()
        if mutation == 'unit': design['units'] = 'cm'
        if mutation == 'material_name': changed['material_definitions']['M'][0] = 'NAME:Other'
        assert not q.native_inventory_equal(before, changed, literal_variable_names={'x'}), mutation


def test_prevalidated_expression_and_name_identity_has_an_explicit_seam():
    for expression in ['infill_height', 'influence', 'nan_prefix', '1mm/2', '2*width']:
        assert q.admitted_expression_equal(expression, expression)
        assert not q.admitted_expression_equal(expression, expression+' ')
        before = {'project_variables': {'formula': expression}}
        assert q.native_inventory_equal(before, deepcopy(before))
    left = ['NAME:M', 'permittivity:=', 'infill_height']
    assert q.material_arguments_equal(left, left, symbolic_properties={'permittivity:='})
    assert not q.material_arguments_equal(left, ['NAME:M', 'permittivity:=', 'other'],
                                           symbolic_properties={'permittivity:='})
    assert q.native_inventory_equal({'units': 'm', 'bounds': [0, 0, 0, 1, 1, 1]},
                                     {'units': 'meter', 'bounds': [0, 0, 0, 1, 1, 1]})
    assert not q.native_inventory_equal({'units': 'm'}, {'units': 'mm'})


def test_parameterized_mesh_expression_uses_declared_reference_seam(generated):
    spec = dict(name='mesh', maximum_length_expr='infill_height', maximum_length_parameterized=True,
                maximum_elements=None, inside_selection=True)
    props = dict(Type='LengthBased', RefineInside=True, Enabled=True, Objects=['body'],
                 RestrictElem=False, NumMaxElem='1000', RestrictLength=True, MaxLength='infill_height')
    operation = SimpleNamespace(name='mesh', props=props)
    assert generated['immediate_length_mesh_operation_readback'](operation, spec, ['body'])['verified']
    props['MaxLength'] = 'infill_width'
    with pytest.raises(RuntimeError, match='length-mesh'):
        generated['immediate_length_mesh_operation_readback'](operation, spec, ['body'])


def test_copied_source_binding_numeric_equivalence_is_exact_and_typed():
    assert q.source_values_equal({'n': [1, -0.]}, {'n': [1., 0]})
    assert not q.source_values_equal(9007199254740993, float(9007199254740993))
    for expected, observed in [(1, True), (1., 1.+1e-14), (float('nan'), float('nan')), (float('inf'), float('inf'))]:
        assert not q.source_values_equal(expected, observed)
    p = dict(aperture_mm=4.2, wall_mm=.8, thickness_mm=1.3, frequency_ghz=80.,
             sweep_start_ghz=77., sweep_stop_ghz=85., sweep_step_ghz=.1,
             eps_r=3., mu_r=1., conductivity_s_m=10., loss_tangent=0.)
    bound = preview_tool({'tool': TOOL, 'parameters': p})
    changed = deepcopy(bound)
    changed['native_launches'] = False
    with pytest.raises(ValueError, match='native_launches'):
        recompile(changed)
    bound['native_launches'] = 0.
    assert recompile(bound)['native_launches'] == 0


def test_metadata_frequency_readback_converts_units_and_refuses_nonfinite():
    assert _frequency_from_variables({'frequency': '80000MHz'}, None) == 80.
    assert _frequency_from_variables({'frequency': 'NaNGHz'}, None) is None
    assert _frequency_from_variables({'frequency': '1e-999GHz'}, None) is None
    assert _frequency_from_variables({'frequency': True}, None) is None
    assert _frequency_from_variables({'frequency': '1e308THz'}, None) is None
    assert _frequency_from_variables({'frequency': '1e-320Hz'}, None) is None
    assert _frequency_from_variables({'frequency': 'NaNGHz'}, 80.) is None
    assert _frequency_from_variables({}, 80.) == 80.


def test_source_quantity_parsers_reject_underflow_and_trailing_junk(generated):
    assert source_quantity('1.000W', 'W') == 1.
    assert generated['native_source_quantity_value']('1e0W', 'W') == 1.
    for raw in ['1e-999W', '1e309W', '1Wjunk', '1W+0W', 'NaNW', '1MW', '1mw']:
        with pytest.raises(RuntimeError):
            source_quantity(raw, 'W')
        assert generated['native_source_quantity_value'](raw, 'W') is None


def test_other_shared_saved_quantity_parsers_reject_underflow_and_nonfinite():
    from simulation.adapters.hfss_construction.model_preparation_em import _saved_quantity
    from simulation.adapters.hfss_construction.model_preparation_exports import _quantity as exported_quantity
    from simulation.adapters.hfss_construction.retained_field_native import _number as retained_number
    from simulation.adapters.hfss_construction.transformer_feed_native import literal
    readers = [lambda value: _saved_quantity(value+'mm', 'mm'),
               lambda value: exported_quantity(value+'mm', {'mm': 1.}, 'length'),
               retained_number, lambda value: literal(value+'mm', 'mm')]
    for reader in readers:
        assert reader('5.0300') == 5.03
        for value in ['1e-999', '1e309', 'NaN', '1garbage', '1+2']:
            with pytest.raises((ValueError, RuntimeError)):
                reader(value)
