"""Protocol-only fixtures; these are not native circuit evidence."""
from copy import deepcopy
import pytest

from metaclaw_core.rfic_amplifier_contract import PROJECT_SCHEMA, PROJECT_ID, validate_project, validate_result, physics_inputs


@pytest.fixture
def reference():
    return {'project': {'schema':PROJECT_SCHEMA,'project_id':PROJECT_ID,'revision':1,
        'model_revision':'source-model-v1','layout_revision':'source-layout-v1','technology_revision':'source-tech-v1',
        'analysis':{'kind':'dc_ac','frequency_Hz':50e9,'temperature_C':27.},
        'parameters':{'collector_supply_V':1.5,'base_bias_supply_V':1.1},
        'physical_parameters':{'access_widening_um':0.},
        'source':{'enabled':True,'available_power_dBm':-30.,'reference_resistance_ohm':50.}},
        'admitted_settings':{'parameters.collector_supply_V':{'min':1.2,'max':1.5},
            'parameters.base_bias_supply_V':{'min':1.05,'max':1.15},
            'physical_parameters.access_widening_um':{'min':0.,'max':.4},
            'analysis.frequency_Hz':{'min':45e9,'max':55e9}}}


@pytest.mark.parametrize('field,value', [('collector_supply_V',1.65),('base_bias_supply_V',float('nan')),
                                      ('base_bias_supply_V',True)])
def test_rejects_unadmitted_bias_and_nonfinite(reference,field,value):
    project = deepcopy(reference['project'])
    project['parameters'][field] = value
    with pytest.raises(ValueError):
        validate_project(project,reference)


def test_rejects_model_injection_units_and_source_identity(reference):
    for section,key,value in [('analysis','frequency_Hz',50.),('source','reference_resistance_ohm',0.)]:
        project = deepcopy(reference['project'])
        project[section][key] = value
        with pytest.raises(ValueError):
            validate_project(project,reference)
    project = deepcopy(reference['project'])
    project['model_revision'] = 'unrelated-model'
    with pytest.raises(ValueError,match='identity'):
        validate_project(project,reference)
    project = deepcopy(reference['project'])
    project['include'] = '../../unknown.cir'
    with pytest.raises(ValueError,match='fields'):
        validate_project(project,reference)


def test_physical_change_and_revision_have_distinct_meaning(reference):
    baseline = reference['project']
    changed = deepcopy(baseline)
    changed['revision'] += 1
    assert physics_inputs(changed) == physics_inputs(baseline)
    changed['physical_parameters']['access_widening_um'] = .2
    assert validate_project(changed,reference) == changed
    assert physics_inputs(changed) != physics_inputs(baseline)


def test_result_requires_native_execution_and_exact_input(reference):
    project = reference['project']
    value = dict(schema='metahz.rfic-amplifier-result/v1',project=project,
        run_id='001122334455',input_id='aabbccddeeff',solver={'engine':'protocol_fixture','version':'test'},
        dc={'protocol_fixture':True},small_signal={},validation={'native_executed':False})
    with pytest.raises(ValueError,match='execution'):
        validate_result(value,project,value['run_id'],value['input_id'])
    value['validation']['native_executed'] = True
    with pytest.raises(ValueError,match='immutable'):
        validate_result(value,project,value['run_id'],'112233445566')
    value['dc']['nonfinite'] = float('inf')
    with pytest.raises(ValueError,match='nonfinite'):
        validate_result(value,project,value['run_id'],value['input_id'])


def test_nonlinear_admission_rejects_missing_sweep_and_contradictory_validity(reference):
    project = deepcopy(reference['project'])
    project['analysis']['kind'] = 'nonlinear'
    zero = {'re':0., 'im':0.}
    point = dict(available_source_power_dBm=-30., output_harmonics=[{'order':n} for n in range(1,6)],
                 model_limits_passed=True, settling_passed=True, performance_valid=True, model_limit_violations=[])
    result = dict(schema='metahz.rfic-amplifier-result/v1', project=project,
        run_id='001122334455', input_id='aabbccddeeff', solver={'engine':'protocol_fixture','version':'test'},
        dc={'devices':[{'terminal_nodes':dict(c='C',b='B',e='E',bn='BN')}]}, validation={'native_executed':True},
        small_signal={'frequencies_Hz':[50e9], 's_matrix':[[[zero,zero],[zero,zero]]],
            'reference_resistances_ohm':[50.,50.], 'carrier':{'frequency_Hz':50e9}},
        nonlinear={'carrier_frequency_Hz':50e9,'harmonic_orders':[1,2,3,4,5],'points':[point]})
    validate_result(result,project,result['run_id'],result['input_id'])
    for update, error in [(None,'sweep'), ({**result['nonlinear'],'points':[]},'sweep'),
        ({**result['nonlinear'],'points':[{**point,'model_limits_passed':False}]},'contradicts'),
        ({**result['nonlinear'],'points':[{**point,'available_source_power_dBm':-20.}]},'drive maximum')]:
        with pytest.raises(ValueError,match=error):
            validate_result({**result,'nonlinear':update},project,result['run_id'],result['input_id'])
    project['source']['enabled'] = False
    result['nonlinear']['points'] = [{**point,'available_source_power_dBm':None,'available_source_power_W':0.}]
    validate_result(result,project,result['run_id'],result['input_id'])
