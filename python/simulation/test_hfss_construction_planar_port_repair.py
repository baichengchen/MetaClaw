import copy
import pytest
from simulation.adapters.hfss_construction.planar_port_repair import propose
from simulation.test_hfss_construction_planar_step import extract,source as step_source


def fixture():
    plans={}
    for name,low,high in [('signal',0,1),('reference',1.1,1.2)]:
        plans[name]=extract(step_source([[(-1,low,0),(1,low,0),(1,high,0),(-1,high,0)]],plane_z=0))
    scene={'units':{'length':'mm'},'frames':[{'id':'world','parent':None,'transform':{'translation':[0,0,0]}}],
        'nodes':[],'boundaries':[],'excitations':[],'materials':[{'unchanged':True}],'setups':[{'frequency':6,'unchanged':True}]}
    for name,plan in plans.items():
        scene['nodes'].append({'id':name,'frame':'world','geometry':{'kind':'imported_asset','asset_sha256':plan['asset_sha256']}})
        scene['boundaries'].append({'id':'pec_'+name,'kind':'pec','target':name,'properties':{'assignment':'object'}})
    for i,x in enumerate([-1,1]):
        frame='f'+str(i);target='port_sheet_'+str(i)
        scene['frames'].append({'id':frame,'parent':'world','transform':{'translation':[x,1.5,0]}})
        scene['nodes'].append({'id':target,'frame':frame,'geometry':{'kind':'plane','parameters':{'orientation':'XY','size':[.2,.2]}}})
        scene['excitations'].append({'id':'port'+str(i),'kind':'lumped_port','frame':'world','target_node':target,
            'waveform':{'reference_node':'reference','signal_node':'signal','impedance':{'value':50,'unit':'ohm'},
                'integration_line':{'start':[x,1.4,0],'end':[x,1.6,0]}}})
    return scene,plans


def test_correct_contact_direction_full_width_and_unchanged_source_physics():
    scene,plans=fixture();before=copy.deepcopy(scene)
    fixed,receipt=propose(scene,plans)
    assert scene==before and fixed['materials']==scene['materials'] and fixed['setups']==scene['setups']
    assert fixed['boundaries']==scene['boundaries'] and fixed['nodes'][:2]==scene['nodes'][:2]
    assert fixed['excitations'][0]['waveform']['integration_line']=={'start':[-.9,1.1,0.0],'end':[-.9,1.0,0.0]}
    assert fixed['excitations'][1]['waveform']['integration_line']=={'start':[.9,1.1,0.0],'end':[.9,1.0,0.0]}
    assert fixed['nodes'][2]['geometry']['parameters']['size']==[.2,.1]
    assert receipt['port_fixtures_changed'] and not receipt['native_contact_verified'] and not receipt['training_admitted']


@pytest.mark.parametrize('change',['rotation','wide_port','shared_frame','bad_hash','forged_bounds','third_conductor'])
def test_refuse_unverified_placements(change):
    scene,plans=fixture()
    if change=='rotation':scene['frames'][1]['transform']['rotation']={'kind':'euler_xyz','value':[0,0,90]}
    elif change=='wide_port':scene['nodes'][2]['geometry']['parameters']['size'][0]=3
    elif change=='shared_frame':scene['nodes'][3]['frame']=scene['nodes'][2]['frame']
    elif change=='bad_hash':scene['nodes'][0]['geometry']['asset_sha256']='0'*64
    elif change=='forged_bounds':plans['reference']['bounds_model_decimal'][2]='.1'
    elif change=='third_conductor':
        plans['third']=extract(step_source([[(-1,1.02,0),(1,1.02,0),(1,1.08,0),(-1,1.08,0)]],plane_z=0))
        scene['nodes'].append({'id':'third','frame':'world','geometry':{'kind':'imported_asset','asset_sha256':plans['third']['asset_sha256']}})
        scene['boundaries'].append({'id':'pec_third','kind':'pec','target':'third','properties':{'assignment':'object'}})
    with pytest.raises(ValueError):propose(scene,plans)
