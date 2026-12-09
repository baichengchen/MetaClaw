"""Adversarial adapter evaluations; all networks are declared software fixtures."""
from copy import deepcopy
import pytest
from metaclaw_solvers.rfic_array import records, phase_cell, amplifier, nonlinear


def test_metric_rejects_boolean_before_numeric_conversion():
    with pytest.raises(ValueError):
        records.metric('gain',True,'dB','log_power_ratio',evidence_domain='surrogate',conditions={})


def test_case_identity_preserves_adjacent_frequency_and_other_axes():
    assert records.coverage_ref({'frequency_hz':60e9}) != records.coverage_ref({'frequency_hz':60e9+1})
    assert records.coverage_ref({'frequency_hz':60e9,'corner':'tt'}) != records.coverage_ref({'frequency_hz':60e9,'corner':'ff'})
    assert records.coverage_ref({'available_source_power_dbm':-50}) != records.coverage_ref({'available_source_power_dbm':-47})


def test_actual_phase_adapter_cannot_pass_when_one_state_is_missing(monkeypatch,phase_request,requirement):
    original=phase_cell.metrics_from_states
    def missing(*args,**kwargs):
        return [m for m in original(*args,**kwargs) if m['conditions'].get('bit')!=1]
    monkeypatch.setattr(phase_cell,'metrics_from_states',missing)
    rule=requirement('phase_cell.insertion_loss_db','le',{'value':100.,'unit':'dB','quantity_kind':'log_power_ratio'})
    result=phase_cell.evaluate(dict(phase_request,requirements=[rule]))['requirement_evaluations'][0]
    assert result['outcome']=='inconclusive'
    assert result['coverage_complete'] is False


def test_semantic_kind_mismatch_rejected(requirement):
    rule=requirement('gain','ge',{'value':1.,'unit':'dB','quantity_kind':'log_power_ratio'})
    metric=records.metric('gain',2.,'dB','log_amplitude_ratio',evidence_domain='surrogate',conditions={'frequency_hz':60e9})
    with pytest.raises(ValueError):
        records.requirement_evaluation(rule,[metric],expected_cases=[{'frequency_hz':60e9}])


def test_unfrozen_or_legacy_coverage_cannot_pass(requirement):
    rule=requirement('gain','ge',{'value':1.,'unit':'dB','quantity_kind':'log_power_ratio'})
    metric=records.metric('gain',2.,'dB','log_power_ratio',evidence_domain='surrogate',conditions={'frequency_hz':60e9})
    assert records.requirement_evaluation(rule,[metric])['outcome']=='not_evaluated'
    legacy=deepcopy(metric);legacy['coverage_ref']='f6.000000000e+10'
    assert records.requirement_evaluation(rule,[legacy],expected_cases=[{'frequency_hz':60e9}])['outcome']=='not_evaluated'


def test_finite_samples_cannot_close_continuous_band(phase_request,requirement):
    rule=requirement('phase_cell.insertion_loss_db','le',{'value':100.,'unit':'dB','quantity_kind':'log_power_ratio'},frequency_band_hz=[58e9,62e9])
    result=phase_cell.evaluate(dict(phase_request,requirements=[rule]))['requirement_evaluations'][0]
    assert result['outcome']=='inconclusive' and result['coverage_complete'] is False


def test_frozen_corners_duplicates_empty_and_unknown_cases(requirement):
    rule=requirement('gain','ge',{'value':1.,'unit':'dB','quantity_kind':'log_power_ratio'})
    expected=[{'frequency_hz':60e9,'corner':c} for c in ('tt','ff')]
    m=records.metric('gain',2.,'dB','log_power_ratio',evidence_domain='surrogate',conditions=expected[0])
    assert records.requirement_evaluation(rule,[m],expected_cases=expected)['outcome']=='inconclusive'
    for cases,metrics in [([],[]),(expected,[m,m]),([expected[1]],[m])]:
        with pytest.raises(ValueError):records.requirement_evaluation(rule,metrics,expected_cases=cases)


def test_actual_amplifier_result_keeps_requested_missing_frequency(amplifier_request,requirement):
    request=deepcopy(amplifier_request)
    request['requirements']=[requirement('amplifier.transducer_gain_db','ge',{'value':0.,'unit':'dB','quantity_kind':'log_power_ratio'})]
    dc={'model_limit_violations':[],'Pdc_total_W':.024,'collector_current_A':.017,'VBE_V':.9,'VCE_V':1.3,'self_heating_rise_K':4.}
    result=amplifier._result(request,[60e9],{'S':[[[.2,.02],[3.,.3]]]},dc,native=False,launched=False,model_binding='synthetic_test_only')
    verdict=result['requirement_evaluations'][0]
    assert verdict['outcome']=='inconclusive' and len(verdict['missing_case_ids'])==4


def test_actual_partial_nonlinear_result_keeps_all_requested_powers(amplifier_request,requirement):
    request=deepcopy(amplifier_request)
    request['analysis']={'kind':'nonlinear_power','frequencies_hz':[60e9],'available_powers_dbm':[-50,-47],
                         'load_gamma':{'re':0.,'im':0.},'cycles':512,'steps_per_cycle':64}
    request['requirements']=[requirement('amplifier.output_power_w','ge',{'value':1e-9,'unit':'W','quantity_kind':'power'})]
    point={'available_source_power_dbm':-50.,'transfer_phase_rad':0.,'output_fundamental_w':1e-7,
           'fundamental_pae':.001,'dc_power_w':.02,'transducer_gain_db':10.,'performance_valid':True}
    result=nonlinear.assemble_result(request,[point],{},stop_reason='fixture_interruption')
    verdict=result['requirement_evaluations'][0]
    assert verdict['outcome']=='inconclusive' and len(verdict['missing_case_ids'])==1


def test_scope_corner_cannot_be_inferred_from_observed_metrics(requirement):
    rule=requirement('gain','ge',{'value':1.,'unit':'dB','quantity_kind':'log_power_ratio'},corner_ids=['tt','ff'])
    conditions={'frequency_hz':60e9,'corner':'tt'}
    metric=records.metric('gain',2.,'dB','log_power_ratio',evidence_domain='surrogate',conditions=conditions)
    result=records.requirement_evaluation(rule,[metric],expected_cases=[conditions])
    assert result['outcome']=='inconclusive' and len(result['missing_case_ids'])==1


def test_wrong_case_identity_or_quantity_metadata_is_rejected(requirement):
    rule=requirement('gain','ge',{'value':1.,'unit':'dB','quantity_kind':'log_power_ratio'})
    conditions={'frequency_hz':60e9}
    m=records.metric('gain',2.,'dB','log_power_ratio',evidence_domain='surrogate',conditions=conditions)
    wrong=deepcopy(m);wrong['conditions']['frequency_hz']=60e9+1
    with pytest.raises(ValueError):records.requirement_evaluation(rule,[wrong],expected_cases=[conditions])
    wrong=deepcopy(m);wrong['value']['quantity_kind']='log_amplitude_ratio'
    with pytest.raises(ValueError):records.requirement_evaluation(rule,[wrong],expected_cases=[conditions])


def test_noncanonical_imported_quantity_cannot_compare_unscaled_number(requirement):
    rule=requirement('power','ge',{'value':.5,'unit':'W','quantity_kind':'power'},evidence=('device_circuit',))
    case={'frequency_hz':60e9}
    row=records.metric('power',1.,'W','power',evidence_domain='device_circuit',conditions=case)
    row['value']={'value':1.,'unit':'mW','quantity_kind':'power'}
    with pytest.raises(ValueError,match='canonical'):
        records.requirement_evaluation(rule,[row],expected_cases=[case])


@pytest.mark.parametrize('required',[('device_circuit','em_extracted'),('external_proof',),('device_circuit','external_proof')])
def test_required_evidence_is_conjunctive_and_unknown_labels_fail_closed(requirement,required):
    rule=requirement('power','ge',{'value':.5,'unit':'W','quantity_kind':'power'},evidence=required)
    case={'frequency_hz':60e9}
    row=records.metric('power',1.,'W','power',evidence_domain='device_circuit',conditions=case)
    result=records.requirement_evaluation(rule,[row],expected_cases=[case])
    assert result['outcome']=='not_evaluated'
    assert result['coverage_complete'] is False
    assert result['evaluation_policy']=='rfic-sampled-cases/v3'


def test_evidence_from_different_cases_cannot_fill_conjunctive_requirement(requirement):
    rule=requirement('power','ge',{'value':.5,'unit':'W','quantity_kind':'power'},
                     evidence=('device_circuit','em_extracted'))
    cases=[{'frequency_hz':f} for f in (60e9,61e9)]
    rows=[records.metric('power',1.,'W','power',evidence_domain=domain,conditions=case)
          for domain,case in zip(('device_circuit','em_extracted'),cases)]
    assert records.requirement_evaluation(rule,rows,expected_cases=cases)['outcome']=='not_evaluated'
