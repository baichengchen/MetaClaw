from copy import deepcopy
import pytest
from metaclaw_core.rfdesign import budget,create_project
from metaclaw_core.rfdesign.dataset_metrics import evaluate_dataset_metric,evaluate_dataset_requirement


def requirement():
    r=deepcopy(next(x for x in create_project()['system_spec']['requirements'] if x['metric']=='phase_cell_insertion_loss'))
    r['scope']={'statistic':'pointwise'}
    r['target']={'value':6.,'unit':'1','quantity_kind':'linear_amplitude_ratio'}
    return r


def dataset_fixture():
    binding={'architecture':'monolithic_on_die','design_revision_id':'rev_0001'}
    request={'version':'1.0.0','metric_id':requirement()['metric'],'required_axes':{'frequency':[1,2]},
        'operation':'identity','reductions':[],'output_unit':'1','output_kind':'linear_amplitude_ratio'}
    dataset={'artifact_id':'actual_boundary_fixture','binding':binding,'axis_order':['frequency'],
        'axes':{'frequency':[1,2]},'unit':'1','quantity_kind':'linear_amplitude_ratio',
        'samples':[{'coordinates':{'frequency':f},'value':v,'validity':'valid'} for f,v in [(1,0.),(2,10.)]]}
    return binding,request,dataset


@pytest.mark.parametrize('tolerance',[float('nan'),float('inf'),-1.,True])
def test_requirement_rejects_nonfinite_negative_or_boolean_tolerance(tolerance):
    with pytest.raises(ValueError):budget.evaluate_requirement(requirement(),
        [{'coverage_id':'f1','value':10.,'validity':'valid'}],['f1'],numerical_tolerance=tolerance)


def test_requirement_rejects_unknown_or_nonstring_required_cases():
    with pytest.raises(ValueError):budget.evaluate_requirement(requirement(),
        [{'coverage_id':'unexpected','value':1.,'validity':'valid'}],['required'])
    with pytest.raises(ValueError):budget.evaluate_requirement(requirement(),[],[True])


@pytest.mark.parametrize('scope',[{'statistic':'pointwise','frequencies_hz':[]},
    {'statistic':'pointwise','frequencies_hz':[60e9,60e9]},
    {'statistic':'pointwise','frequencies_hz':[True]},
    {'statistic':'percentile','percentile':True}])
def test_requirement_scope_is_strict_before_results_exist(scope):
    r=requirement();r['scope']=scope
    with pytest.raises(ValueError):budget.validate_requirement(r)


def test_dataset_sample_boolean_coordinate_cannot_alias_integer_frequency():
    b,r,d=dataset_fixture();d['samples'][0]['coordinates']['frequency']=True
    with pytest.raises(ValueError):evaluate_dataset_metric(r,dataset=d,expected_binding=b)


def test_abs2_semantic_output_kind_cannot_remain_amplitude_ratio():
    b,r,d=dataset_fixture();r['operation']='abs2'
    with pytest.raises(ValueError):evaluate_dataset_metric(r,dataset=d,expected_binding=b)


def test_pre_reduction_cannot_hide_pointwise_requirement_violation():
    b,r,d=dataset_fixture();r['reductions']=[{'axis':'frequency','op':'mean'}]
    e=evaluate_dataset_metric(r,dataset=d,expected_binding=b)
    assert evaluate_dataset_requirement(requirement(),e)['outcome']!='pass'


def test_returned_coverage_cannot_shrink_independent_requested_axes():
    b,r,d=dataset_fixture();d['samples'][1]['value']=1.
    e=evaluate_dataset_metric(r,dataset=d,expected_binding=b)
    e['metrics'].pop();e['required_coverage'].pop()
    with pytest.raises(ValueError):evaluate_dataset_requirement(requirement(),e)


def test_finite_operands_cannot_emit_infinite_budget_results():
    with pytest.raises(ValueError):budget.normalized_violation('le',1e308,-1e308,1.)
    with pytest.raises(ValueError):budget.dc_power_w([{'id':'rail','voltage_v':1e308,'current_a':2.}])
    with pytest.raises(ValueError):budget.branch_power_budget(-1e308,distribution_excess_loss_db=1e308,
        phase_cell_loss_db=0.,amplifier_gain_db=0.,transition_loss_db=0.)
