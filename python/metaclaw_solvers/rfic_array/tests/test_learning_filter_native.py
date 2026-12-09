"""Synthetic assertion-boundary controls, never native execution evidence."""
from copy import deepcopy
import pytest
from metaclaw_solvers.rfic_array.learning_filter_native import assess


def example():
    source={'scene':{'terminals':[]},'source_expectation':{'devices':[]}}
    devices=[];observations=[]
    specifications=[('L1','inductor',{'LA':'n0','LB':'n1'},{'w':2.,'s':2.1,'d':45.,'nr_r':1}),
        ('C1','cap_cmim',{'PLUS':'n1','MINUS':'RETURN'},{'w':8.,'l':8.,'m':1}),
        ('L2','inductor',{'LA':'n1','LB':'n2'},{'w':2.,'s':2.1,'d':45.,'nr_r':1})]
    for cid,family,ends,params in specifications:
        ids=[]
        for role,net in ends.items():
            tid='lp3.'+cid+'.'+role;ids.append(tid)
            source['scene']['terminals'].append({'id':tid,'circuit_binding':{'model_terminal':role,'net':net}})
            observations.append({'terminal_id':tid,'status':'STRICT_INTERIOR_ONE_NATIVE_NET','net_ids':['actual_'+net]})
        source['source_expectation']['devices'].append({'component_id':cid,'family':family,
            'source_terminal_ids':ids,'expected_native_parameters':{k:str(v) for k,v in params.items()}})
        native_roles=({'mim_top':'actual_n1','mim_btm':'actual_RETURN'} if family=='cap_cmim' else
            {'inductor_1':'actual_'+ends['LA'],'inductor_2':'actual_'+ends['LB'],'inductor_sub':'actual_body'})
        devices.append({'id':'native_'+cid,'family':family,
            'parameters':[{'name':k,'value':v,'unit':'1' if k in ('m','nr_r') else 'um'} for k,v in params.items()],
            'terminals':[{'role':k,'net_id':v} for k,v in native_roles.items()]})
    comparison={'inventory_relation':'EXACT_OBSERVED_INVENTORY_MATCH',
        'terminal_support_relation':'EXACT_NAMED_LAYER_DBU_POLYGONS'}
    return source,{'devices':devices},observations,comparison


def test_three_component_four_net_partition_accepts_only_scoped_assertion():
    result=assess(*example())
    assert result['assertion']=='PASS' and len(result['source_to_native_devices'])==3
    assert result['physical_qualified'] is False and result['rf_qualified'] is False
    assert result['body_access_qualified'] is False and result['full_lvs_passed'] is False


@pytest.mark.parametrize('defect',['open','short','missing','parameter','body_merge','replay','role','extra_pin'])
def test_independent_mutations_do_not_redefine_expectations(defect):
    source,saved,observed,comparison=example();frozen=deepcopy(source)
    if defect=='open':observed[3]['net_ids']=['isolated']
    elif defect=='short':observed[0]['net_ids']=['actual_n1']
    elif defect=='missing':saved['devices'].pop()
    elif defect=='parameter':saved['devices'][0]['parameters'][0]['value']+=.005
    elif defect=='body_merge':saved['devices'][0]['terminals'][2]['net_id']='actual_RETURN'
    elif defect=='replay':comparison['inventory_relation']='NOT_ESTABLISHED'
    elif defect=='role':saved['devices'][0]['terminals'][0]['role']='made_up_role'
    else:observed.append({'terminal_id':'not_source','status':'STRICT_INTERIOR_ONE_NATIVE_NET','net_ids':['actual_n0']})
    assert assess(source,saved,observed,comparison)['assertion']=='FAIL'
    assert source==frozen


def test_inductor_terminal_permutation_is_allowed_but_net_partition_preserved():
    source,saved,observed,comparison=example()
    terms=saved['devices'][0]['terminals'];terms[0]['net_id'],terms[1]['net_id']=terms[1]['net_id'],terms[0]['net_id']
    assert assess(source,saved,observed,comparison)['assertion']=='PASS'


def test_missing_all_anchors_is_a_failure_not_an_empty_success():
    source,saved,_,comparison=example()
    result=assess(source,saved,[],comparison)
    assert result['assertion']=='FAIL'
    assert 'INTENDED_NET_PARTITION_UNAVAILABLE' in result['issues']
    assert 'INTENDED_NET_OPEN' not in result['issues']


def test_unavailable_semantic_port_is_not_a_physical_open():
    source,saved,observations,comparison=example()
    observations[0].update(status='SEMANTIC_PORT_SUPPORT_UNAVAILABLE',net_ids=[])
    result=assess(source,saved,observations,comparison)
    assert result['assertion']=='FAIL'
    assert 'INTENDED_NET_PARTITION_UNAVAILABLE' in result['issues']
    assert 'INTENDED_NET_OPEN' not in result['issues']
