import pytest
from metaclaw_core.harp_contract import validate_case


def case():
    return dict(schema='metahz.harp-case/1',id='small',mesh=dict(shape=[3,4,5],spacing_m=[.01]*3),dt_s=1e-12,steps=20)


def test_admission_rejects_unsupported_physics_and_excess_work():
    value=case();value['mesh']['boundary']='cpml'
    with pytest.raises(ValueError,match='absorbing'):validate_case(value)
    value=case();value['mesh']['conductivity_s_m']=-1
    with pytest.raises(ValueError,match='Negative'):validate_case(value)
    value=case();value['steps']=200001
    with pytest.raises(ValueError,match='finite'):validate_case(value)
    value=case();value['dt_s']=float('nan')
    with pytest.raises(ValueError):validate_case(value)


def test_frozen_project_and_metric_arrays():
    value=case();value['mesh']['spacing_m']=[[.01]*3,.02,.03]
    frozen=validate_case(value);value['mesh']['shape'][0]=10
    assert frozen['mesh']['shape']==[3,4,5]
    value=case();value['sources']=[dict(electric_index=0,amplitude=1.)]
    with pytest.raises(ValueError,match='waveform'):validate_case(value)


@pytest.mark.parametrize('field,value', [('materials',{'copper':{'sigma_s_m':5.8e7}}),
                                      ('observations',{'point_m':[.01,.02,.03]})])
def test_unimplemented_physical_fields_cannot_be_silently_ignored(field,value):
    project=case();project[field]=value
    with pytest.raises(ValueError,match='not implemented'):validate_case(project)


def test_empty_proposal_placeholders_do_not_invent_physics():
    project=case();project['materials']=None;project['observations']=[]
    assert validate_case(project)['mesh']==case()['mesh']


@pytest.mark.parametrize('sources', [None, 5, 'source', {}, [dict(electric_index=0,amplitude=1.)]*33])
def test_source_container_and_lane_budget_rejected(sources):
    project=case();project['sources']=sources
    with pytest.raises(ValueError,match='at most 32'):validate_case(project)


def test_initial_arrays_and_indices_are_validated_without_native_imports():
    project=case();project['initialization']=dict(kind='arrays',e=[[0.]],h=[[0.]])
    with pytest.raises(ValueError,match='staggered state'):validate_case(project)
    project=case();project['monitor_e_indices']=[10**9]
    with pytest.raises(ValueError,match='bounded independent'):validate_case(project)
    project=case();project['mesh']['epsilon_r']=[]
    with pytest.raises(ValueError,match='staggered states'):validate_case(project)


def test_production_fp32_default_and_bounded_execution_options():
    frozen=validate_case(case())
    assert frozen['execution']['precision']=='float32'
    assert frozen['execution']['spectral_precision']=='complex64'
    assert frozen['execution']['output_format']=='arrays'
    for option,value in [('chunk_size',257),('cuda_graph','yes'),('spectral_precision','float32'),
                         ('output_format','silently_drop'),('memory_limits',{'host_bytes':9*1024**3})]:
        project=case();project['execution']=dict(device='cpu',precision='float32',**{option:value})
        with pytest.raises(ValueError):validate_case(project)
