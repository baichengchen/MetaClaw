"""Body intent changes must preserve finite returns and exact old geometry."""
from copy import deepcopy
from pathlib import Path

import pytest
from metaclaw_core import rfdesign
from metaclaw_solvers.rfic_array import physical_components as physical, phase_cell
from metaclaw_solvers.rfic_array import whitebox_sources

ROOT=Path(__file__).resolve().parents[4]
PDK=ROOT/'tmp/rfic-amplifier-20260921/sources/IHP-Open-PDK/ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib'


def manifest():
    devices=[];pins=[]
    for name,_,_,drain,source,gate in phase_cell.DEVICES:
        ident='pc_ch_00.'+name
        devices.append(dict(id=ident,name=name,model='sg13_lv_nmos',
            terminal_nets={'D':drain,'S':source,'G':'g_'+name,'TIE':'0'}))
        pins.append(dict(id=ident+'.TIE',device_id=ident,terminal='TIE',
            circuit_binding={'device':name,'pin':'b','net':'0','physical_net_verified':False},
            polygon_um=[[0,0],[1,0],[1,1],[0,1]],contact_check='source_support_only'))
    return dict(devices=devices,terminals=pins,variant='retained',generator_revision='retained',
        gate_metal3_bridge={'previously_connected_pairs_preserved':7,'geometrically_connected_gate_pairs':8},
        qualification={'physical_rf':False},geometry_sentinel={'holes':[[1,2],[3,4]]})


def test_body_intent_does_not_change_geometry_or_returns():
    old=manifest();before=deepcopy(old)
    new=physical.bind_common_phase_body(old,pdk_source=PDK)
    assert old==before
    for a,b in zip(old['devices'],new['devices']):
        assert b['terminal_nets']==dict(a['terminal_nets'],TIE='SUBSTRATE')
    for a,b in zip(old['terminals'],new['terminals']):
        assert b==dict(a,circuit_binding=dict(a['circuit_binding'],net='SUBSTRATE'))
    for key in ('gate_metal3_bridge','qualification','geometry_sentinel'):
        assert new[key]==old[key]
    contract=new['body_contract']
    assert contract['native_domain_id'] is None
    assert contract['physical_access_verified'] is False
    assert contract['rf_zero_impedance_assumed'] is False
    assert contract['hard_return_net']=='0' and contract['body_net']=='SUBSTRATE'


@pytest.mark.parametrize('bad',['missing','duplicate','swapped','prior_qualification'])
def test_wrong_body_identity_rejected(bad):
    value=manifest()
    if bad=='missing':value['terminals'].pop()
    elif bad=='duplicate':value['devices'][0]=deepcopy(value['devices'][1])
    elif bad=='swapped':value['terminals'][0]['circuit_binding']['pin']='s'
    else:value['terminals'][0]['circuit_binding']['physical_net_verified']=True
    with pytest.raises(ValueError):physical.bind_common_phase_body(value,pdk_source=PDK)


def test_actual_source_variant_retains_finite_pa_return_and_shunt_sources():
    project=rfdesign.create_project()
    project=rfdesign.apply_transaction(project,{'expected_revision_id':project['revision']['design_revision_id'],
        'idempotency_key':'bodyvariant','operations':[{'op':'bind_component_model','entity_id':m,
        'model_variant':'ihp_sg13g2_compact_fixture'} for m in ('master_amplifier_placeholder','master_phase_cell_placeholder')]})['project']
    kwargs=dict(pdk_source=PDK,component_ids=['pa_ch_00','pc_ch_00'])
    old=whitebox_sources.build_sources(project,**kwargs)
    new=whitebox_sources.build_sources(project,recipe_variant='process_common_substrate',**kwargs)
    pa,phase=new['cells']
    rsub=next(d for d in pa['devices'] if d['id']=='RSUB')
    assert rsub['connections']=={'p':'SUBSTRATE','n':'0'}
    assert rsub['parameters']['value']['value']==10
    assert pa['devices']==old['cells'][0]['devices']
    mos=[d for d in phase['devices'] if d['primitive_id']=='ihp_rfnmos']
    assert len(mos)==8 and all(d['connections']['b']=='SUBSTRATE' for d in mos)
    assert all(d['connections']['s']=='0' for d in mos if '_sh' in d['id'])
    assert [d['connections']['b'] for d in old['cells'][1]['devices'] if d['primitive_id']=='ihp_rfnmos']==['0']*8
    assert whitebox_sources.validate_source_agreement(project,new,pdk_source=PDK)['source_agreement']
    phase['devices'][0]['connections']['b']='0'
    with pytest.raises(ValueError):whitebox_sources.validate_source_agreement(project,new,pdk_source=PDK)
