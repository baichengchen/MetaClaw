from pathlib import Path
from copy import deepcopy
import pytest
from metaclaw_core import rfdesign
from metaclaw_solvers.rfic_array import whitebox_sources as sources

ROOT=Path(__file__).resolve().parents[4]
PDK=ROOT/'tmp/rfic-amplifier-20260921/sources/IHP-Open-PDK/ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib'

@pytest.fixture
def project():
    p=rfdesign.create_project()
    return rfdesign.apply_transaction(p,{'expected_revision_id':p['revision']['design_revision_id'],'idempotency_key':'bindboth',
        'operations':[{'op':'bind_component_model','entity_id':m,'model_variant':'ihp_sg13g2_compact_fixture'}
        for m in ('master_amplifier_placeholder','master_phase_cell_placeholder')]})['project']


def test_real_local_leaf_graph_keeps_gate_resistors_and_body(project):
    if not PDK.exists():pytest.skip('Retained local source absent')
    result=sources.build_sources(project,pdk_source=PDK,component_ids=['pa_ch_00','pc_ch_00'],recipe_variant='historical_fixture')
    pa,phase=result['cells'];assert len(pa['devices'])==12 and len(phase['devices'])==18
    hbt=pa['devices'][0];assert hbt['connections']['bn']=='SUBSTRATE'
    assert 'bn' not in hbt['layout_ref']['terminal_map']
    mos=phase['devices'][0];res=phase['devices'][1]
    assert mos['connections']['g']=='g_m_in_ref_ser'
    assert res['connections']=={'p':'SEL_N','n':'g_m_in_ref_ser'}
    assert len(phase['state_biases'])==2
    assert sources.validate_source_agreement(project,result,pdk_source=PDK)['source_agreement']
    inventory=sources.local_source_inventory(PDK)
    assert all(r['signature_verified'] for r in inventory['models'])
    assert inventory['parameter_semantics'][0]['status'].endswith('unresolved')


def test_new_external_access_is_not_assigned_to_compact_model_effects(project):
    if not PDK.exists():pytest.skip('Retained local source absent')
    initial=sources.build_sources(project,pdk_source=PDK,component_ids=['pc_ch_00'])
    device=initial['cells'][0]['devices'][0]['id']
    projection={'instances':[{'component_id':'pc_ch_00','master_id':'m','terminals':[]}],
        'masters':{'m':{'source_component_id':'pc_ch_00','polygons':[
            {'id':'new_access','source_instance_id':'pc_ch_00.'+device,
             'ownership':'compact_intrinsic_plus_external_access_partition_pending'}]}}}
    result=sources.build_sources(project,pdk_source=PDK,component_ids=['pc_ch_00'],layout_projection=projection)
    cell=result['cells'][0]
    assert cell['devices'][0]['layout_ref']['object_ids']==['new_access']
    assert cell['devices'][0]['layout_ref']['status']=='unresolved'
    assert not any(row['device_id']==device for row in cell['ownership'])
    assert sources.validate_source_agreement(project,result,pdk_source=PDK)['source_agreement']

@pytest.mark.parametrize('mutation',['short','gate_value','model','missing_body','state'])
def test_source_tampering_fails(project,mutation):
    if not PDK.exists():pytest.skip('Retained local source absent')
    result=sources.build_sources(project,pdk_source=PDK,component_ids=['pc_ch_00'],recipe_variant='historical_fixture')
    cell=result['cells'][0]
    if mutation=='short':cell['devices'][0]['connections']['d']=cell['devices'][0]['connections']['s']
    elif mutation=='gate_value':cell['devices'][1]['parameters']['value']['value']*=2
    elif mutation=='model':result['primitive_bindings'][1]['spice']['model']='fabricated_model'
    elif mutation=='missing_body':del cell['devices'][0]['connections']['b']
    else:cell['state_biases'][1]['biases']=deepcopy(cell['state_biases'][0]['biases'])
    with pytest.raises(ValueError):sources.validate_source_agreement(project,result,pdk_source=PDK)


def test_actual_primitive_generation_missing_resistors_now_present(tmp_path):
    pytest.importorskip('pya');pytest.importorskip('cni.dlo')
    from metaclaw_solvers.rfic_array import physical_components,records
    from metaclaw_core.rfdesign.component_models import catalog
    values={r['worker_parameter']:r['default']['value']*r['worker_per_canonical_scale'] for r in catalog('phase_cell')['parameters']}
    from metaclaw_solvers.rfic_array import phase_cell
    params={k:values[k] for k in set(phase_cell.GEOMETRY)|set(phase_cell.LENGTHS)}
    for key in ('series_fingers','shunt_fingers'):params[key]=int(params[key])
    request=dict(schema=records.REQUEST_SCHEMA,component='phase_cell',architecture='monolithic_on_die',
        design_revision_id='rev_0001',component_id='pc_ch_00',channel_id='ch_00',parameters=params,
        analysis={'kind':'geometry_only','frequencies_hz':[60e9]})
    manifest=physical_components.build_phase_cell(request,tmp_path/'physical',pdk_source=PDK,gate_resistance_ohm=1000.)
    assert len(manifest['gate_resistors'])==8 and len(manifest['terminals'])==48
    gates=[t for t in manifest['terminals'] if t['terminal']=='G']
    assert all(t['circuit_binding']['net'].startswith('g_m_') for t in gates)
    resistorpins=[t for t in manifest['terminals'] if t['terminal'] in ('PLUS0','MINUS0')]
    assert len(resistorpins)==16 and all(t['contact_check']=='pin_subset_of_named_drawing_conductor' for t in resistorpins)
    assert all(abs(r['estimated_ohm']-1000.)/1000.<.01 for r in manifest['gate_resistors'])
    with pytest.raises(ValueError,match='outside this physical'):
        physical_components.resistor_parameters(PDK,1.)


def test_process_models_use_dimensions_and_do_not_double_count_cmim_series_loss(project):
    pytest.importorskip('cni.dlo')
    result=sources.build_sources(project,pdk_source=PDK,component_ids=['pa_ch_00','pc_ch_00'])
    pa,phase=result['cells'];parts={d['id']:d for d in pa['devices']}
    assert len(parts)==11 and 'RCQ' not in parts
    assert parts['CQ']['primitive_id']=='ihp_cmim'
    assert parts['CQ']['connections']=={'PLUS':'RF_IN','MINUS':'MATCH'}
    assert parts['R1']['primitive_id']=='ihp_rhigh' and parts['R1']['connections']['bn']=='SUBSTRATE'
    assert all(d['primitive_id']=='ihp_rhigh' for d in phase['devices'] if d['id'].endswith('_gate'))
    assert sources.validate_source_agreement(project,result,pdk_source=PDK)['source_agreement']
