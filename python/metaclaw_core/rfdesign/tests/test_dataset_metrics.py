from copy import deepcopy
import cmath
import math
from pathlib import Path
import pytest
from metaclaw_core import yaml_io
from metaclaw_core.rfdesign import create_project
from metaclaw_core.rfdesign.dataset_metrics import evaluate_dataset_metric,evaluate_dataset_requirement


BIND={'architecture':'monolithic_on_die','design_revision_id':'rev_0001'}


def fixture(axes, rows, kind='linear_amplitude_ratio'):
    order=list(axes)
    dataset={'artifact_id':'fixture','binding':dict(BIND),'axis_order':order,'axes':deepcopy(axes),
        'unit':'1','quantity_kind':kind,'samples':[{'coordinates':dict(zip(order,key)),
            'value':{'re':v.real,'im':v.imag} if isinstance(v,complex) else v,'validity':'valid'} for key,v in rows]}
    request={'version':'1.0.0','metric_id':'test_metric','required_axes':deepcopy(axes),
        'operation':'amplitude_db','reductions':[],'output_unit':'dB','output_kind':'log_amplitude_ratio'}
    return dataset,request


def evaluate(data,request):return evaluate_dataset_metric(request,dataset=data,expected_binding=BIND)


def test_real_native_adapter_asymmetric_s_uses_named_matrix_axes_and_missing_coverage():
    path=Path(__file__).resolve().parents[4]/'research/artifacts/rfic-array4x4-native-pilot-20261002/nominal-replay.yaml'
    if not path.is_file():pytest.skip('Retained native adapter evidence is outside this portable package')
    result=yaml_io.read_yaml(path,max_bytes=2*1024**2);network=result['network']
    axes={'frequency':network['frequencies_hz'],'outgoing_port':network['port_order'],'incident_port':network['port_order']}
    rows=[]
    for fi,f in enumerate(axes['frequency']):
        for out,o in enumerate(axes['outgoing_port']):
            for inc,i in enumerate(axes['incident_port']):
                z=network['s'][fi][out][inc]
                if fi==2 and out==1 and inc==0:continue
                rows.append(((f,o,i),complex(z['re'],z['im'])))
    data,request=fixture(axes,rows);answer=evaluate(data,request)
    forward=answer['metrics'][2]['value']['value'];reverse=answer['metrics'][1]['value']['value']
    assert forward>10 and reverse < -15 and forward!=reverse
    assert answer['metrics'][10]['validity']=='unavailable'
    request['reductions']=[{'axis':'frequency','op':'mean'}]
    reduced=evaluate(data,request)
    assert reduced['metrics'][2]['validity']=='invalid' and reduced['metrics'][2]['value'] is None


def test_reduction_order_and_named_axis_permutation_are_explicit():
    data,req=fixture({'frequency':[1,2],'channel':['a','b']},[((1,'a'),1.),((1,'b'),4.),((2,'a'),3.),((2,'b'),2.)])
    req.update(operation='identity',output_unit='1',output_kind='linear_amplitude_ratio')
    req['reductions']=[{'axis':'channel','op':'max'},{'axis':'frequency','op':'mean'}]
    assert evaluate(data,req)['metrics'][0]['value']['value']==3.5
    req['reductions'].reverse()
    assert evaluate(data,req)['metrics'][0]['value']['value']==3.
    data['axis_order'].reverse()
    assert evaluate(data,req)['metrics'][0]['value']['value']==3.


def test_missing_coverage_does_not_hide_pointwise_violation_or_pass_mean():
    data,req=fixture({'frequency':[59e9,60e9]},[((59e9,),7.)])
    req.update(operation='identity',output_unit='1',output_kind='linear_amplitude_ratio')
    requirement=next(x for x in create_project()['system_spec']['requirements'] if x['metric']=='phase_cell_insertion_loss')
    requirement=deepcopy(requirement);requirement['target']={'value':6.,'unit':'1','quantity_kind':'linear_amplitude_ratio'}
    requirement['scope']={'statistic':'pointwise'}
    req['metric_id']=requirement['metric']
    answer=evaluate(data,req)
    assert evaluate_dataset_requirement(requirement,answer)['outcome']=='fail'
    requirement['scope']['statistic']='mean'
    assert evaluate_dataset_requirement(requirement,answer)['outcome']=='inconclusive'


def delay_fixture():
    freq=[59e9,59.4e9,60e9,60.7e9,61e9];delay=80e-12
    data,req=fixture({'frequency':freq},[((f,),cmath.exp(-2j*math.pi*f*delay)) for f in freq])
    req.update(operation='group_delay',output_unit='s',output_kind='time',group_delay_policy={
        'unwrap':'nearest_continuous','stencil':'quadratic_three_point','magnitude_floor':1e-9,
        'max_abs_delay_s':100e-12,'max_phase_step_rad':2.5})
    return data,req,delay


def test_group_delay_irregular_frequencies_branch_cut_and_missing_stencil():
    data,req,delay=delay_fixture()
    answer=evaluate(data,req)
    assert all(r['value']['value']==pytest.approx(delay,abs=1e-22) for r in answer['metrics'])
    data['samples'].pop(2)
    assert all(r['validity']=='invalid' for r in evaluate(data,req)['metrics'])


def test_group_delay_rejects_unresolved_unwrap_and_zero_transfer():
    data,req,_=delay_fixture();req['group_delay_policy']['max_abs_delay_s']=10e-9
    with pytest.raises(ValueError,match='sampling'):evaluate(data,req)
    data,req,_=delay_fixture();data['samples'][2]['value']={'re':0.,'im':0.}
    assert all(r['reason_code']=='TRANSFER_NEAR_ZERO' for r in evaluate(data,req)['metrics'])
    data,req,_=delay_fixture();req['required_axes']['frequency']=[60e9];data['axes']['frequency']=[60e9];data['samples']=[data['samples'][2]]
    with pytest.raises(ValueError,match='three strictly'):evaluate(data,req)


def test_binding_coordinates_units_and_complex_scalar_are_fail_closed():
    data,req=fixture({'frequency':[60e9]},[((60e9,),1+2j)])
    wrong=deepcopy(data);wrong['binding']['design_revision_id']='rev_0002'
    with pytest.raises(ValueError,match='binding'):evaluate(wrong,req)
    wrong=deepcopy(data);wrong['samples']*=2
    with pytest.raises(ValueError,match='Duplicate'):evaluate(wrong,req)
    req.update(operation='identity',output_unit='1',output_kind='linear_amplitude_ratio')
    assert evaluate(data,req)['metrics'][0]['validity']=='invalid'
    req.update(operation='abs2',output_unit='W',output_kind='power')
    with pytest.raises(ValueError,match='dimension'):evaluate(data,req)


def test_overflow_and_typed_coordinates_preserve_invalid_and_unique_coverage():
    data,req=fixture({'channel':[1,'1']},[((1,),1e308),(('1',),2.)])
    req.update(operation='abs2',output_unit='1',output_kind='linear_power_ratio')
    result=evaluate(data,req)
    assert result['metrics'][0]['validity']=='invalid'
    assert len(set(result['required_coverage']))==2
    assert result['metrics'][1]['value']['value']==4.


def test_finite_grid_cannot_pass_continuous_band_and_metric_binding_is_required():
    data,req=fixture({'frequency':[59e9,60e9,61e9]},[((f,),1.) for f in (59e9,60e9,61e9)])
    requirement=deepcopy(next(x for x in create_project()['system_spec']['requirements'] if x['metric']=='phase_cell_insertion_loss'))
    requirement['scope']={'statistic':'pointwise'}
    req['metric_id']=requirement['metric'];req['output_kind']='log_amplitude_ratio'
    requirement['target']={'value':6.,'unit':'dB','quantity_kind':'log_amplitude_ratio'}
    requirement['scope']['frequency_band_hz']=[59e9,61e9]
    result=evaluate(data,req)
    assert evaluate_dataset_requirement(requirement,result)['reason_code']=='CONTINUOUS_BAND_UNQUALIFIED'
    requirement['metric']='other'
    with pytest.raises(ValueError,match='metric binding'):evaluate_dataset_requirement(requirement,result)


def test_requirement_scope_cannot_silently_include_other_frequencies_or_conditions():
    data,req=fixture({'frequency':[59e9,60e9,61e9]},[((f,),100.) for f in (59e9,60e9,61e9)])
    requirement=deepcopy(next(x for x in create_project()['system_spec']['requirements'] if x['metric']=='phase_cell_insertion_loss'))
    requirement['scope']={'statistic':'pointwise'}
    req['metric_id']=requirement['metric']
    requirement['target']={'value':6.,'unit':'dB','quantity_kind':'log_amplitude_ratio'}
    result=evaluate(data,req)
    requirement['scope']['frequencies_hz']=[60e9]
    with pytest.raises(ValueError,match='frequency coverage'):evaluate_dataset_requirement(requirement,result)
    requirement['scope'].pop('frequencies_hz');requirement['scope']['frequency_band_hz']=[59.5e9,60.5e9]
    with pytest.raises(ValueError,match='outside requirement'):evaluate_dataset_requirement(requirement,result)
    requirement['scope']['frequency_band_hz']=[59e9,61e9]
    assert evaluate_dataset_requirement(requirement,result)['outcome']=='fail'
    requirement['scope']['corner_ids']=['slow']
    with pytest.raises(ValueError,match='scope filter'):evaluate_dataset_requirement(requirement,result)
