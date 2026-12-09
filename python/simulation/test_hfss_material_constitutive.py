"""Native constitutive source checks cannot be satisfied by matching caches."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest

from simulation.adapters.hfss_adapter import render_hfss_pyaedt_script
from simulation.adapters.hfss_construction import material_constitutive as checks, quantities
from simulation.adapters.hfss_construction.parameter_units import parameter_storage_spec
from simulation.adapters.hfss_construction import parameter_units


@pytest.fixture(scope='module')
def backend():
    namespace = {'__name__': '__constitutive_test__', '__file__': __file__}
    exec(compile(render_hfss_pyaedt_script(), '<native-constitutive-helper>', 'exec'), namespace)
    return SimpleNamespace(**namespace)


def contract(parameterized=False):
    values = {'permittivity':3., 'permeability':1., 'conductivity':10., 'dielectric_loss_tangent':.02}
    record = {'native_name':'CondPLA', 'properties':values,
        'setters':[{'hfss_property':key, 'nominal':value, 'parameterized':parameterized,
                    'expression':'$mc_'+key if parameterized else str(value), 'parameter_id':key if parameterized else None}
                   for key,value in values.items()]}
    raw = ['NAME:CondPLA', *[item for key,value in values.items() for item in (key+':=', '$mc_'+key if parameterized else str(value))]]
    receipt = {'verified':True, 'readbacks':[]}; expressions = {}
    for key,value in values.items():
        dimension, unit = ('conductivity','S/m') if key == 'conductivity' else ('dimensionless','1')
        expressions['$mc_'+key] = str(value)
        receipt['readbacks'].append({'backend_name':'$mc_'+key, 'parameter_id':key,
            'dimension':dimension, 'unit':unit, 'value':value, 'verified':True, 'evaluated_unit_verified':True,
            'evaluated_value_in_source_unit':value, 'initial_expression':str(value),
            'native_storage':parameter_storage_spec(dimension, unit),
            'native_scope_binding':{'schema':'metaclaw.hfss-parameter-scope/1', 'parameter_id':key,
                'native_variable_count':1, 'native_owner':'project','resolved_backend_name':'$mc_'+key}})
    return raw, record, receipt, expressions


@pytest.mark.parametrize('parameterized', [False, True])
def test_all_declared_scalar_properties_require_native_source_agreement(parameterized):
    raw, record, receipt, expressions = contract(parameterized)
    proof = checks.verify_scalar_definition(raw, record, receipt, expressions, quantities)
    assert proof['verified'] and set(proof['properties']) == set(record['properties'])
    assert proof['cached_material_properties_used_as_evidence'] is False


@pytest.mark.parametrize('property_name', ['permittivity','permeability','conductivity','dielectric_loss_tangent'])
@pytest.mark.parametrize('parameterized', [False, True])
def test_wrong_native_scalar_or_reference_fails_while_source_and_cache_match(property_name, parameterized):
    raw, record, receipt, expressions = contract(parameterized)
    record['readback'] = {key:{'evaluated':value} for key,value in record['properties'].items()}  # Cache matches source.
    raw[raw.index(property_name+':=')+1] = 'different_parameter' if parameterized else '12.34'
    with pytest.raises(RuntimeError): checks.verify_scalar_definition(raw, record, receipt, expressions, quantities)


def test_material_reference_cannot_accidentally_remain_design_local():
    raw, record, receipt, expressions = contract(True)
    setter = record['setters'][0]
    old = setter['expression']; local = old[1:]
    setter['expression'] = local
    raw[raw.index('permittivity:=')+1] = local
    parameter = receipt['readbacks'][0]
    parameter['backend_name'] = local
    parameter['native_scope_binding'].update(native_owner='design', resolved_backend_name=local)
    expressions[local] = expressions.pop(old)
    with pytest.raises(RuntimeError, match='design-local'):
        checks.verify_scalar_definition(raw, record, receipt, expressions, quantities)


def test_changed_native_parameter_refuses_stale_verified_parameter_record():
    raw, record, receipt, expressions = contract(True)
    expressions['$mc_permittivity'] = '3.1'
    with pytest.raises(RuntimeError, match='Current native material parameter'):
        checks.verify_scalar_definition(raw, record, receipt, expressions, quantities)
    expressions['$mc_permittivity'] = '3'
    with pytest.raises(RuntimeError, match='verified source parameter'):
        checks.verify_scalar_definition(raw, record, None, expressions, quantities)


def test_existing_case_insensitive_source_id_lookup_has_explicit_resolved_binding():
    raw, record, receipt, expressions = contract(True)
    setter = record['setters'][0]
    setter['resolved_parameter_id'] = setter['parameter_id']
    setter['parameter_id'] = setter['parameter_id'].upper()
    assert checks.verify_scalar_definition(raw, record, receipt, expressions, quantities)['verified']
    setter['resolved_parameter_id'] = 'other'
    with pytest.raises(RuntimeError): checks.verify_scalar_definition(raw, record, receipt, expressions, quantities)


def test_internally_inconsistent_verified_receipt_cannot_replace_source_value():
    raw, record, receipt, expressions = contract(True)
    parameter = receipt['readbacks'][0]
    parameter['initial_expression'] = '4'
    parameter['evaluated_value_in_source_unit'] = 4.
    expressions[parameter['backend_name']] = '4'
    with pytest.raises(RuntimeError, match='directly from source'):
        checks.verify_scalar_definition(raw, record, receipt, expressions, quantities)
    parameter['initial_expression'] = '3'; expressions[parameter['backend_name']] = '3'
    with pytest.raises(RuntimeError, match='Normalized material parameter'):
        checks.verify_scalar_definition(raw, record, receipt, expressions, quantities)


def test_literal_formatting_passes_but_nonfinite_tensor_modifier_or_duplicate_fails():
    raw, record, receipt, expressions = contract()
    raw[2] = '3.0000000000000004'
    assert checks.verify_scalar_definition(raw, record, receipt, expressions, quantities)['verified']
    for replacement in ['NaN','1e-999',True, ['NAME:permittivity','property_type:=','AnisoProperty']]:
        changed = deepcopy(raw)
        if isinstance(replacement,list): changed = ['NAME:CondPLA', replacement, *raw[3:]]
        else: changed[2] = replacement
        with pytest.raises(RuntimeError): checks.verify_scalar_definition(changed, record, receipt, expressions, quantities)
    for suffix in [['permittivity:=','3'], [['NAME:ModifierData','law:=','frequency_dependent']]]:
        with pytest.raises(RuntimeError): checks.verify_scalar_definition(raw+suffix, record, receipt, expressions, quantities)


def test_fresh_reopen_rechecks_source_not_just_persistence():
    raw, record, receipt, expressions = contract(True)
    manager = SimpleNamespace(GetData=lambda _: raw)
    definition_manager = SimpleNamespace(GetManager=lambda _: manager)
    def wrong_owner(_): raise AssertionError('Project material variable must not be read from design')
    design = SimpleNamespace(GetVariableValue=wrong_owner, GetName=lambda:'Model')
    project = SimpleNamespace(GetDefinitionManager=lambda: definition_manager, GetDesigns=lambda:[design],
                              GetVariableValue=lambda name: expressions[name], GetName=lambda:'Project')
    assert checks.verify_reopened_constitutive(project, {'CondPLA':record}, receipt, quantities, parameter_units)['verified']
    expressions['$mc_dielectric_loss_tangent'] = '.03'
    with pytest.raises(RuntimeError): checks.verify_reopened_constitutive(project, {'CondPLA':record}, receipt, quantities, parameter_units)


def test_generated_verifier_is_identical_reviewed_source(backend):
    assert backend._NATIVE_MATERIAL_CONSTITUTIVE_SOURCE == Path(checks.__file__).read_text(encoding='utf-8')


def test_matching_material_cache_alone_cannot_verify_definition():
    from simulation.adapters.hfss_construction.materials import _verify_definition_record
    _, record, _, _ = contract()
    record['verified'] = True
    record['readback'] = {key:{'evaluated':value} for key,value in record['properties'].items()}
    with pytest.raises(RuntimeError, match='independent native constitutive'):
        _verify_definition_record(record, record)


@pytest.mark.parametrize('parameterized', [False, True])
def test_native_conductivity_must_preserve_threshold_side(parameterized):
    raw, record, receipt, expressions = contract(parameterized)
    value = 99999.99999999999
    record['properties']['conductivity'] = value
    next(row for row in record['setters'] if row['hfss_property'] == 'conductivity')['nominal'] = value
    if parameterized:
        parameter = next(row for row in receipt['readbacks'] if row['parameter_id'] == 'conductivity')
        parameter.update(value=value, evaluated_value_in_source_unit=value, initial_expression=str(value))
        expressions['$mc_conductivity'] = '100000'
    else:
        raw[raw.index('conductivity:=')+1] = '100000'
    with pytest.raises(RuntimeError, match='classification'):
        checks.verify_scalar_definition(raw, record, receipt, expressions, quantities)


@pytest.mark.parametrize('stale_initial', [False, True])
def test_inconsistent_parameter_receipt_cannot_cross_source_conductivity_threshold(stale_initial):
    raw, record, receipt, expressions = contract(True)
    expected = 99999.99999999999
    record['properties']['conductivity'] = expected
    next(row for row in record['setters'] if row['hfss_property'] == 'conductivity')['nominal'] = expected
    parameter = next(row for row in receipt['readbacks'] if row['parameter_id'] == 'conductivity')
    current = '100000' if stale_initial else str(expected)
    parameter.update(value=expected, initial_expression=current, evaluated_value_in_source_unit=100000.)
    expressions['$mc_conductivity'] = current
    with pytest.raises(RuntimeError, match='classification'):
        checks.verify_scalar_definition(raw, record, receipt, expressions, quantities)
