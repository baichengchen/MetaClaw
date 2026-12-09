"""Independent assertion tests, synthetic observations; no native database reads."""
from copy import deepcopy
from fractions import Fraction
import math
import pytest
from metaclaw_solvers.rfic_array import learning_native as subject


def component():
    return {'sizing':{'width_m':8e-6,'length_m':8e-6},'component_id':'C1','artifact_id':'learning_1',
        'top_cell':'learning_cmim','scene':{'source':{'precision_m':5e-9},
            'process_stack':{'layers':[{'name':'MIM','gds_layer':36,'datatype':0}]},
            'flattened_shapes':[{'layer_id':'gds:36:0','outer_um':[[0,0],[8,0],[8,8],[0,8]],'holes_um':[]}]},
        'design_binding':{'design_revision_id':'rev_0001'},'terminals':[
            {'id':'C1.cmim.PLUS','device_id':'C1.cmim','terminal':'PLUS','layer':'TopMetal1',
             'polygon_um':[[0,0],[8,0],[8,8],[0,8]],'anchor_um':[4,4]},
            {'id':'C1.cmim.MINUS','device_id':'C1.cmim','terminal':'MINUS','layer':'Metal5',
             'polygon_um':[[-1,-1],[9,-1],[9,9],[-1,9]],'anchor_um':[4,4]}]}


def observation(monkeypatch):
    source=component();monkeypatch.setattr(subject,'_component',lambda root:deepcopy(source))
    oracle=subject.expected('unused')
    saved={'devices':[{'family':'cap_cmim','parameters':[
        {'name':'w','value':8.0,'unit':'um'},{'name':'l','value':8.0,'unit':'um'},
        {'name':'m','value':1.0,'unit':'1'}],
        'terminals':[{'role':'mim_top','net_id':'nativeA'},{'role':'mim_btm','net_id':'nativeB'}]}]}
    anchors=[{'terminal_id':row['terminal']['id'],'status':'STRICT_INTERIOR_ONE_NATIVE_NET',
        'net_ids':[net]} for row,net in zip(oracle['pins'],['nativeA','nativeB'])]
    coverage=[{'terminal_id':row['terminal']['id'],'covered_net_ids':[net]}
        for row,net in zip(oracle['pins'],['nativeA','nativeB'])]
    comparison={'inventory_relation':'EXACT_OBSERVED_INVENTORY_MATCH',
        'terminal_support_relation':'EXACT_NAMED_LAYER_DBU_POLYGONS'}
    return oracle,saved,anchors,coverage,comparison


def test_frozen_dimensions_derive_only_from_source_and_remain_independent(monkeypatch):
    oracle,saved,anchors,coverage,comparison=observation(monkeypatch)
    assert oracle['parameters']['w']=={'value':8.0,'unit':'um'}
    assert subject.assess(oracle,saved,anchors,coverage,comparison)['assertion']=='PASS'
    saved['devices'][0]['parameters'][0]['value']=9
    report=subject.assess(oracle,saved,anchors,coverage,comparison)
    assert report['assertion']=='FAIL' and 'PARAMETER_MISMATCH:w' in report['issues']
    assert oracle['parameters']['w']['value']==8


@pytest.mark.parametrize('defect',['missing_device','extra_device','wrong_family','unit','bool','multiplier',
    'short','open','wrong_anchor','ambiguous_anchor','partial_polygon','ambiguous_polygon','replay','support'])
def test_missing_or_conflicting_native_evidence_cannot_pass(monkeypatch,defect):
    oracle,saved,anchors,coverage,comparison=observation(monkeypatch)
    if defect=='missing_device':saved['devices']=[]
    elif defect=='extra_device':saved['devices']*=2
    elif defect=='wrong_family':saved['devices'][0]['family']='rfcmim'
    elif defect=='unit':saved['devices'][0]['parameters'][0]['unit']='m'
    elif defect=='bool':saved['devices'][0]['parameters'][2]['value']=True
    elif defect=='multiplier':saved['devices'][0]['parameters'][2]['value']=1.0000000001
    elif defect=='short':saved['devices'][0]['terminals'][1]['net_id']='nativeA'
    elif defect=='open':saved['devices'][0]['terminals'][1]['net_id']=None
    elif defect=='wrong_anchor':anchors[0]['net_ids']=['nativeB']
    elif defect=='ambiguous_anchor':anchors[0]['net_ids']=['nativeA','nativeB']
    elif defect=='partial_polygon':coverage[0]['covered_net_ids']=[]
    elif defect=='ambiguous_polygon':coverage[0]['covered_net_ids']=['nativeA','nativeB']
    elif defect=='replay':comparison['inventory_relation']='NOT_ESTABLISHED'
    else:comparison['terminal_support_relation']='NOT_ESTABLISHED'
    report=subject.assess(oracle,saved,anchors,coverage,comparison)
    assert report['assertion']=='FAIL'
    assert report['physical_qualified'] is report['rf_qualified'] is report['full_lvs_passed'] is report['drc_passed'] is False


def test_same_xy_pin_anchors_are_associated_by_actual_conductor_layer():
    source=component();regions=[]
    for name,net in [('topmetal1_con','n1'),('metal5_con','n2')]:
        regions.append({'id':name,'native_layer_symbol':name,'net_id':net,'dbu_um':1.,
            'coordinate_frame':'NATIVE_NET_CIRCUIT_LOCAL',
            'polygons':[{'outer_dbu':[[-1,-1],[9,-1],[9,9],[-1,9]],'holes_dbu':[]}]})
    rows=[subject.observe_anchor(pin,regions,dbu_um=1.) for pin in source['terminals']]
    assert rows[0]['net_ids']==['n1'] and rows[1]['net_ids']==['n2']


@pytest.mark.parametrize('defect',['wrong_layer','nonfinite','rectangle'])
def test_unsupported_source_expectations_block_before_native_observation(monkeypatch,defect):
    source=component()
    if defect=='wrong_layer':source['terminals'][0]['layer']='Metal5'
    elif defect=='nonfinite':source['terminals'][0]['polygon_um'][0][0]=float('nan')
    else:source['sizing']['length_m']=9e-6
    monkeypatch.setattr(subject,'_component',lambda root:source)
    with pytest.raises(ValueError):subject.expected('unused')


@pytest.mark.parametrize('defect',[None,'subject','operation','command','unknown','live','bool_exit','memory'])
def test_actual_controller_scope_and_owned_completion_required(tmp_path,defect):
    record={'status':'COLLECTED','process_release':'owned context closed','exit_code':0,'command':['native'],
        'memory':{'scope':'windows_job_committed_memory_including_descendants'},
        'process_tree':{'scope':'windows_job_including_descendants','active_processes':0,
            'terminated_by_limit':0,'root_exit_code':0},
        'ledger_receipt':{'family':'static_device_extraction','status':'process_completed',
            'worker_completion_status':'stopped','resources':{'operation':'static_device_extraction',
                'subject':'learning_component','job_dir':str(tmp_path),'command':['native']}}}
    resources=record['ledger_receipt']['resources']
    if defect=='subject':resources['subject']='process_fixture'
    elif defect=='operation':resources['operation']='arbitrary'
    elif defect=='command':resources['command']=['other']
    elif defect=='unknown':record['ledger_receipt']['worker_completion_status']='unknown'
    elif defect=='live':record['process_tree']['active_processes']=1
    elif defect=='bool_exit':record['exit_code']=False
    elif defect=='memory':record['memory']={}
    if defect is None:subject.validate_execution(record,tmp_path)
    else:
        with pytest.raises(ValueError):subject.validate_execution(record,tmp_path)


@pytest.mark.parametrize('defect',[None,'area_three_ulps','width_one_dbu','missing_terminal','extra_terminal','net_partition'])
def test_area_serialization_is_narrow_and_never_relabels_exact_replay(monkeypatch,defect):
    import math
    oracle,_,_,_,_=observation(monkeypatch)
    def record(prefix):
        return {'top_cell':'learning_cmim','dbu_um':.001,'circuits':[{'id':prefix+'c','name':'learning_cmim'}],
            'nets':[{'id':prefix+'a','circuit_id':prefix+'c','name':''},{'id':prefix+'b','circuit_id':prefix+'c','name':''}],
            'devices':[{'id':prefix+'d','name':'$1','family':'cap_cmim','raw_locator':{'circuit_name':'learning_cmim'},
                'parameters':[{'name':'A','value':64.,'unit':'um^2'},{'name':'w','value':8.,'unit':'um'},
                    {'name':'l','value':8.,'unit':'um'},{'name':'P','value':32.,'unit':'um'},{'name':'m','value':1.,'unit':'1'}],
                'terminals':[{'role':'mim_top','net_id':prefix+'a'},{'role':'mim_btm','net_id':prefix+'b'}]}]}
    raw=record('r');saved=record('s');raw['devices'][0]['parameters'][0]['value']=math.nextafter(64.,math.inf)
    comparison={'inventory_relation':'NOT_ESTABLISHED','terminal_support_relation':'EXACT_NAMED_LAYER_DBU_POLYGONS'}
    if defect=='area_three_ulps':raw['devices'][0]['parameters'][0]['value']=64.+3*math.ulp(64.)
    elif defect=='width_one_dbu':saved['devices'][0]['parameters'][1]['value']=8.001
    elif defect=='missing_terminal':saved['devices'][0]['terminals'].pop()
    elif defect=='extra_terminal':saved['devices'][0]['terminals'].append({'role':'extra','net_id':'sa'})
    elif defect=='net_partition':saved['devices'][0]['terminals'][1]['net_id']='sa'
    report=subject.area_serialization_relation(oracle,raw,saved,comparison)
    assert report['status']==('AREA_SERIALIZATION_COMPATIBLE' if defect is None else 'NOT_ESTABLISHED')
    assert report['exact_replay_preserved']['inventory_relation']=='NOT_ESTABLISHED'


def filter_area_example():
    """Independent L-C-L graph; oracle is derived before observed A is supplied."""
    source=component();source['sizing']={'width_m':8.345e-6,'length_m':8.345e-6}
    source['scene']['flattened_shapes'][0]['outer_um']=[[0,0],[8.345,0],[8.345,8.345],[0,8.345]]
    oracle=subject.source_area_expectation(source['scene'],source['sizing'])
    assert Fraction(**oracle['exact_core_area_um2'])==Fraction(2785561,40000)
    def record(prefix):
        circuit=prefix+'c'
        rows={'top_cell':'filter','dbu_um':.001,'circuits':[{'id':circuit,'name':'filter'}],
            'nets':[{'id':prefix+net,'name':'','circuit_id':circuit} for net in ('in','mid','out','return','body')],
            'devices':[]}
        for index,(family,parameters,terminals) in enumerate([
            ('inductor',[('w',2.,'um'),('s',2.1,'um'),('d',45.,'um'),('nr_r',1.,'1')],
                [('inductor_1','in'),('inductor_2','mid'),('inductor_sub','body')]),
            ('cap_cmim',[('w',8.345,'um'),('l',8.345,'um'),('m',1.,'1'),('P',33.38,'um'),('A',69.639025,'um^2')],
                [('mim_top','mid'),('mim_btm','return')]),
            ('inductor',[('w',2.,'um'),('s',2.1,'um'),('d',45.,'um'),('nr_r',1.,'1')],
                [('inductor_1','mid'),('inductor_2','out'),('inductor_sub','body')])]):
            rows['devices'].append({'id':prefix+'d'+str(index),'name':'$'+str(index+1),
                'family':family,'raw_locator':{'circuit_name':'filter'},
                'parameters':[{'name':name,'value':value,'unit':unit} for name,value,unit in parameters],
                'terminals':[{'role':role,'net_id':prefix+net} for role,net in terminals]})
        return rows
    raw=record('r');saved=record('s')
    raw['devices'][1]['parameters'][-1]['value']=69.63902499999999
    comparison={'inventory_relation':'NOT_ESTABLISHED','terminal_support_relation':'EXACT_NAMED_LAYER_DBU_POLYGONS'}
    return oracle,raw,saved,comparison


def test_multidevice_area_relation_preserves_all_original_records_and_exact_replay_status():
    oracle,raw,saved,comparison=filter_area_example();frozen=deepcopy((oracle,raw,saved,comparison))
    assert subject.area_serialization_relation(oracle,raw,saved,comparison)['status']=='NOT_ESTABLISHED'
    report=subject.area_serialization_relation(oracle,raw,saved,comparison,allow_other_devices=True)
    assert report['status']=='AREA_SERIALIZATION_COMPATIBLE'
    assert report['policy']=='source-grid-derived-area-two-binary64-ulps/v1'
    assert report['exact_replay_preserved']==comparison and report['physical_qualified'] is False
    assert (oracle,raw,saved,comparison)==frozen


@pytest.mark.parametrize('defect',['width','inductor_parameter','net','role','two_capacitors',
    'area_nan','area_infinite','beyond_two_ulps','inductor_nan_both','inductor_infinite_both',
    'inductor_bool','missing_device','extra_terminal','missing_terminal','support','top','dbu'])
def test_multidevice_allowance_never_changes_other_physics_or_graph(defect):
    oracle,raw,saved,comparison=filter_area_example()
    if defect=='width':saved['devices'][1]['parameters'][0]['value']+=.005
    elif defect=='inductor_parameter':saved['devices'][0]['parameters'][2]['value']+=.005
    elif defect=='net':saved['devices'][2]['terminals'][0]['net_id']='sin'
    elif defect=='role':saved['devices'][2]['terminals'][0]['role']='invented_role'
    elif defect=='two_capacitors':
        for record in (raw,saved):
            second=deepcopy(record['devices'][1]);second['id']+='second';second['name']='$4';record['devices'].append(second)
    elif defect=='area_nan':saved['devices'][1]['parameters'][-1]['value']=float('nan')
    elif defect=='area_infinite':saved['devices'][1]['parameters'][-1]['value']=float('inf')
    elif defect=='beyond_two_ulps':saved['devices'][1]['parameters'][-1]['value']+=3*math.ulp(69.639025)
    elif defect in ('inductor_nan_both','inductor_infinite_both'):
        for record in (raw,saved):record['devices'][0]['parameters'][0]['value']=float('nan' if defect=='inductor_nan_both' else 'inf')
    elif defect=='inductor_bool':saved['devices'][0]['parameters'][-1]['value']=True
    elif defect=='missing_device':saved['devices'].pop()
    elif defect=='extra_terminal':saved['devices'][0]['terminals'].append({'role':'extra','net_id':'sbody'})
    elif defect=='missing_terminal':saved['devices'][0]['terminals'].pop()
    elif defect=='support':comparison['terminal_support_relation']='NOT_ESTABLISHED'
    elif defect=='top':saved['top_cell']='other'
    else:saved['dbu_um']=.005
    report=subject.area_serialization_relation(oracle,raw,saved,comparison,allow_other_devices=True)
    assert report['status']=='NOT_ESTABLISHED'
    assert report['exact_replay_preserved']['inventory_relation']=='NOT_ESTABLISHED'


@pytest.mark.parametrize('value',[1,'true',None,[]])
def test_multidevice_policy_requires_explicit_boolean(value):
    with pytest.raises(ValueError):subject.area_serialization_relation(*filter_area_example(),allow_other_devices=value)


@pytest.mark.parametrize('defect',['two_masks','two_layers','hole','slanted','mask_one_dbu','offgrid',
    'width_bool','width_nan','width_infinite','width_zero','precision_bool','precision_zero'])
def test_source_area_uses_unique_finite_actual_grid_rectangle(defect):
    source=component();scene=source['scene'];sizing=source['sizing']
    if defect=='two_masks':scene['flattened_shapes'].append(deepcopy(scene['flattened_shapes'][0]))
    elif defect=='two_layers':scene['process_stack']['layers'].append(deepcopy(scene['process_stack']['layers'][0]))
    elif defect=='hole':scene['flattened_shapes'][0]['holes_um']=[[[1,1],[2,1],[2,2],[1,2]]]
    elif defect=='slanted':scene['flattened_shapes'][0]['outer_um'][1][1]=.005
    elif defect=='mask_one_dbu':
        for point in scene['flattened_shapes'][0]['outer_um']:
            if point[0]==8:point[0]=8.005
    elif defect=='offgrid':scene['flattened_shapes'][0]['outer_um'][1][0]=8.0025
    elif defect.startswith('width_'):
        value={'width_bool':True,'width_nan':float('nan'),'width_infinite':float('inf'),'width_zero':0}[defect]
        sizing['width_m']=sizing['length_m']=value
    else:scene['source']['precision_m']=True if defect=='precision_bool' else 0
    with pytest.raises(ValueError):subject.source_area_expectation(scene,sizing)
