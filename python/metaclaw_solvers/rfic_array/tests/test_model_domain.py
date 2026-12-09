"""Source-only model-domain admission; never invokes a native process."""
from copy import deepcopy
import pytest
from metaclaw_solvers.rfic_array import nonlinear,technology


@pytest.fixture
def power_request(amplifier_request):
    value=deepcopy(amplifier_request)
    value['analysis']={'kind':'nonlinear_power','frequencies_hz':[60e9],
        'available_powers_dbm':[-50,-47],'load_gamma':{'re':0.,'im':0.},'cycles':512,'steps_per_cycle':64}
    return value


def test_actual_plan_has_no_scientific_harmonic_admission_without_model_validity(power_request,fake_ledger):
    before=deepcopy(power_request)
    plan=nonlinear.analysis_plan(power_request,ledger_allocation=fake_ledger({nonlinear.FAMILY:3}).allocation)
    assert plan['admission']=='admitted_exploratory'
    assert plan.get('qualification_readiness')=='BLOCKED_DEPENDENCY'
    assert plan['model_domain']['declared_validity']['frequency_hz'] is None
    assert len(plan['model_domain']['frequency_cases'])==nonlinear.HARMONICS
    assert all(c['readiness']=='BLOCKED_DEPENDENCY' for c in plan['model_domain']['frequency_cases'])
    assert power_request==before


def test_completed_numerical_result_remains_domain_unqualified(power_request):
    point={'transfer_phase_rad':0.,'available_source_power_dbm':-50.,'output_fundamental_w':1e-6,
        'fundamental_pae':.01,'dc_power_w':.001,'transducer_gain_db':10.,'performance_valid':True}
    result=nonlinear.assemble_result(power_request,[point],{})
    assert result['job_state']=='succeeded'
    assert result['evidence'].get('qualification_readiness')=='BLOCKED_DEPENDENCY'
    assert result['evidence']['physical_qualified'] is False
    assert any(b['code']=='MODEL_FREQUENCY_DOMAIN_UNRESOLVED' for b in result['evidence']['model_domain']['blockers'])


def test_current_manifest_cannot_treat_measured_coverage_as_model_validity(power_request):
    plan=nonlinear.analysis_plan(power_request)
    assert plan.get('model_domain',{}).get('readiness')=='BLOCKED_DEPENDENCY'
    assert plan['model_domain']['measured_coverage_is_accuracy_qualification'] is False
    assert plan['model_domain']['frequency_cases'][0]['readiness']=='BLOCKED_DEPENDENCY'


def synthetic_model():
    return {'model_id':'synthetic_domain_math_only','supported_corners':['test_typ'],
        'declared_validity':{'source':'software_fixture_only','frequency_hz':[1e9,180e9],
                            'temperature_C':[-40.,125.]}}


def check(model=None,**changes):
    args=dict(fundamental_hz=60e9,harmonic_orders=[1,2,3],corner='test_typ',temperature_c=27.)
    args.update(changes)
    return technology._declared_domain_check(synthetic_model() if model is None else model,**args)


def test_synthetic_mathematical_domain_match_is_never_physical_admission():
    result=check()
    assert result['readiness']=='READY' and len(result['frequency_cases'])==3
    assert result['physical_qualified'] is False and result['model_authenticity_verified'] is False
    assert 'source_binding' not in result


def test_required_harmonic_outside_declared_domain_is_retained_and_blocked():
    result=check(harmonic_orders=[1,2,3,4])
    assert result['readiness']=='BLOCKED_DEPENDENCY'
    assert len(result['frequency_cases'])==4
    assert result['frequency_cases'][-1]['frequency_hz']==240e9
    assert result['frequency_cases'][-1]['reason_code']=='MODEL_HARMONIC_OUT_OF_DOMAIN'


@pytest.mark.parametrize('changes,code',[
    ({'corner':'unknown_corner'},'MODEL_CORNER_OUT_OF_DOMAIN'),
    ({'temperature_c':126},'MODEL_TEMPERATURE_OUT_OF_DOMAIN')])
def test_wrong_corner_and_temperature_block(changes,code):
    result=check(**changes)
    assert result['readiness']=='BLOCKED_DEPENDENCY' and code in {b['code'] for b in result['blockers']}


@pytest.mark.parametrize('changes',[{'fundamental_hz':True},{'fundamental_hz':float('nan')},
    {'fundamental_hz':float('inf')},{'harmonic_orders':[]},{'harmonic_orders':[True]},
    {'harmonic_orders':[1,1]},{'harmonic_orders':[1.5]},{'temperature_c':True}])
def test_malformed_domain_coordinates_rejected(changes):
    with pytest.raises(ValueError):check(**changes)


def test_unknown_validity_is_not_replaced_by_measurement_or_nominal_temperature():
    model=synthetic_model();model['declared_validity']={'frequency_hz':None,
        'measured_coverage_hz':[1.,1e15],'measured_coverage_is_accuracy_qualification':True,
        'nominal_temperature_C':27.}
    result=check(model)
    assert {b['code'] for b in result['blockers']}=={'MODEL_FREQUENCY_DOMAIN_UNRESOLVED','MODEL_TEMPERATURE_DOMAIN_UNRESOLVED'}
    assert result['measured_coverage_is_accuracy_qualification'] is False


def test_public_binding_uses_original_manifest_and_refuses_caller_replacement(power_request):
    before=technology._models()
    result=nonlinear.analysis_plan(power_request)['model_domain']
    assert technology._models()==before
    assert result['source_binding']['model_id']=='rf_gain_device'
    assert result['source_binding']['device']=='npn13G2'
    with pytest.raises(ValueError,match='Unknown retained model'):
        technology.model_domain_readiness('other_model',fundamental_hz=60e9,harmonic_orders=[1],corner='hbt_typ',temperature_c=27.)
    altered=deepcopy(power_request);altered['analysis']['declared_validity']=synthetic_model()['declared_validity']
    with pytest.raises(ValueError):nonlinear.analysis_plan(altered)


def test_sampled_harmonics_retain_numerical_values_but_block_model_qualification(power_request):
    from test_nonlinear import waveform
    point=nonlinear.summarize_waveform(waveform(power_request),power_request,-50)
    assert point['performance_valid'] and point['output_fundamental_w']>0
    assert point['qualification_readiness']=='BLOCKED_DEPENDENCY'
    assert point['harmonics'][0]['frequency_within_retained_measured_coverage'] is True
    assert all(h['model_domain_readiness']=='BLOCKED_DEPENDENCY' for h in point['harmonics'])
