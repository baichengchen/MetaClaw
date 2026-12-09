"""Software fault injection at the production claim boundary; no physical claims."""
from copy import deepcopy
import pytest
from metaclaw_core.rfdesign.claims import freeze_requirement,evaluate_claim
from test_rigorous_evaluation import requirement


def q(value):return {'value':float(value),'unit':'1','quantity_kind':'linear_amplitude_ratio'}


def fixture(policy='sampled_point'):
    r=requirement()
    r['required_evidence']=['software_fixture']
    frozen=freeze_requirement(r,contract_revision_id='contract_1',analysis_plan_revision_id='plan_1',
        binding={'design_revision_id':'rev_0001','architecture':'monolithic_on_die','model_id':'software_fixture'},
        reference_plane_id='plane_1',case_axes={'phase_state':[0,1]},evidence_classes=['SYNTHETIC'],
        uncertainty_policy=policy,quality_check_ids=['algebraic'],prerequisite_ids=[])
    rows=[{'case_id':c['case_id'],'artifact_id':'artifact_'+str(i)} for i,c in enumerate(frozen['cases'])]
    def adapter(artifact_id,*,case,frozen):
        return {'artifact_id':artifact_id,'case_id':case['case_id'],'coordinates':deepcopy(case['coordinates']),
            'metric_id':frozen['requirement']['metric'],'binding':deepcopy(frozen['binding']),
            'reference_plane_id':frozen['reference_plane_id'],'evidence_class':'SYNTHETIC',
            'execution_state':'succeeded','numerical_readiness':'READY','value':q(1),
            'uncertainty':{'kind':policy,'lower':q(1),'upper':q(1),'source_ref':'fixture_uncertainty'},
            'raw_refs':['software_fixture_only'],'quality_checks':{'algebraic':{'verdict':'PASS','evidence_refs':['fixture_check']}},
            'prerequisites':{},'evidence_domains':list(frozen['requirement']['required_evidence'])}
    return frozen,rows,adapter


def evaluate(frozen,rows,adapter):
    return evaluate_claim(frozen,rows,expected_binding=frozen['binding'],expected_frozen=deepcopy(frozen),validate_evidence=adapter)


def test_no_metadata_or_callback_can_admit_physical_pass():
    f,rows,adapter=fixture()
    assert evaluate_claim(f,rows,expected_binding=f['binding'])['verdict']=='UNKNOWN'
    assert evaluate_claim(f,rows,expected_binding=f['binding'],validate_evidence=adapter)['verdict']=='UNKNOWN'
    result=evaluate(f,rows,adapter)
    assert result['verdict']=='PASS' and result['physical_qualified'] is False
    rows[0]['value']=q(1)
    with pytest.raises(ValueError):evaluate(f,rows,adapter)


def test_partial_coverage_unknown_but_one_qualified_counterexample_fails():
    f,rows,adapter=fixture()
    assert evaluate(f,rows[:1],adapter)['verdict']=='UNKNOWN'
    def violating(*args,**kwargs):
        d=adapter(*args,**kwargs);d['value']=q(10);d['uncertainty'].update(lower=q(10),upper=q(10));return d
    result=evaluate(f,rows[:1],violating)
    assert result['verdict']=='FAIL' and result['coverage_complete'] is False


@pytest.mark.parametrize('field,value',[
    ('binding',{'design_revision_id':'rev_0002'}),('reference_plane_id','wrong_plane'),
    ('evidence_class','NUMERICAL_SIMULATION'),('value',{'value':True,'unit':'1','quantity_kind':'linear_amplitude_ratio'}),
    ('value',{'value':float('nan'),'unit':'1','quantity_kind':'linear_amplitude_ratio'}),
    ('value',{'value':1.,'unit':'1','quantity_kind':'linear_power_ratio'}),
    ('raw_refs',[]),('quality_checks',{}),('evidence_domains',[]),('artifact_id','wrong_artifact'),
    ('metric_id','wrong_metric'),('coordinates',{'phase_state':True})])
def test_trusted_adapter_still_must_match_closed_evidence_contract(field,value):
    f,rows,adapter=fixture()
    def bad(*args,**kwargs):
        d=adapter(*args,**kwargs);d[field]=value;return d
    assert evaluate(f,rows,bad)['verdict']=='UNKNOWN'


def test_same_identity_changed_threshold_is_stale():
    f,rows,adapter=fixture();original=deepcopy(f);f['requirement']['target']=q(100)
    result=evaluate_claim(f,rows,expected_binding=f['binding'],expected_frozen=original,validate_evidence=adapter)
    assert result['readiness']=='STALE'


def test_empirical_interval_overlap_and_certified_policy_are_distinct():
    f,rows,adapter=fixture('empirical_interval')
    def overlap(*args,**kwargs):
        d=adapter(*args,**kwargs);d['value']=q(6);d['uncertainty'].update(lower=q(5),upper=q(7));return d
    assert evaluate(f,rows,overlap)['reason_code']=='THRESHOLD_INTERVAL_OVERLAP'
    f['uncertainty_policy']='certified_enclosure'
    assert evaluate(f,rows,adapter)['verdict']=='UNKNOWN'


def test_finite_case_pass_cannot_claim_continuous_band():
    f,rows,adapter=fixture();r=deepcopy(f['requirement']);r['scope']['frequency_band_hz']=[1.,2.]
    f=freeze_requirement(**{k:v for k,v in f.items() if k not in ('schema','policy_version','cases','requirement','case_axes')},
        requirement=r,case_axes={'frequency_hz':['1','2']})
    assert evaluate(f,rows,adapter)['reason_code']=='CONTINUOUS_BAND_UNQUALIFIED'


@pytest.mark.parametrize('axes',[{}, {'phase_state':[]},{'phase_state':[True]},{'phase_state':[0,0]},{'frequency_hz':[60e9]}])
def test_frozen_cases_are_nonempty_exact_independent(axes):
    f,_,_=fixture()
    with pytest.raises(ValueError):freeze_requirement(**{k:v for k,v in f.items() if k not in ('schema','policy_version','cases','case_axes')},case_axes=axes)


def test_tampered_frozen_domain_rejected():
    f,rows,adapter=fixture();f['cases'].pop()
    with pytest.raises(ValueError):evaluate(f,rows[:1],adapter)


@pytest.mark.parametrize('domain',['device_circuit','em_extracted','integrated_cosim','measured'])
def test_synthetic_domain_labels_cannot_close_physical_requirement(domain):
    f,rows,adapter=fixture();f['requirement']['required_evidence']=[domain]
    assert evaluate(f,rows,adapter)['verdict']=='UNKNOWN'


def test_formal_proof_rows_cannot_close_sampled_numerical_requirement():
    f,rows,adapter=fixture();f['evidence_classes']=['FORMAL_PROOF']
    def proof(*args,**kwargs):
        d=adapter(*args,**kwargs);d['evidence_class']='FORMAL_PROOF';return d
    assert evaluate(f,rows,proof)['verdict']=='UNKNOWN'


def test_case_identity_contains_requirement_contract_and_plan():
    f,_,_=fixture()
    for c in f['cases']:
        assert c['case_id'].startswith(':'.join(f'{len(v)}:{v}' for v in [f['requirement']['id'],f['contract_revision_id'],f['analysis_plan_revision_id']])+':')


def test_certified_mean_does_not_round_a_threshold_adjacent_violation_to_pass():
    f,_,adapter=fixture('certified_enclosure')
    r=deepcopy(f['requirement']);r['scope']={'statistic':'mean'};r['target']=q(1/3)
    f=freeze_requirement(**{k:v for k,v in f.items() if k not in
        ('schema','policy_version','cases','requirement','case_axes','quality_check_ids')},requirement=r,
        case_axes={'phase_state':[0,1,2]},quality_check_ids=['algebraic','enclosure_certificate'])
    rows=[{'case_id':c['case_id'],'artifact_id':'a_'+str(i)} for i,c in enumerate(f['cases'])]
    def exact(*args,**kwargs):
        d=adapter(*args,**kwargs);value=1. if kwargs['case']['coordinates']['phase_state']==2 else 0.
        d['value']=q(value);d['uncertainty'].update(lower=q(value),upper=q(value))
        d['quality_checks']['enclosure_certificate']={'verdict':'PASS','evidence_refs':['software_certificate_fixture']}
        return d
    result=evaluate(f,rows,exact)
    assert result['verdict']=='FAIL' and result['physical_qualified'] is False
