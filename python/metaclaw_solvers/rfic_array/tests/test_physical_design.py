from copy import deepcopy
import pytest
from metaclaw_core import rfdesign
from metaclaw_solvers.rfic_array import physical_design
from metaclaw_solvers.rfic_array.records import Blocked


def test_unbound_project_never_creates_process_artifact(tmp_path):
    with pytest.raises(Blocked):physical_design.build(rfdesign.create_project(),tmp_path/'out',pdk_source=tmp_path)
    assert not (tmp_path/'out').exists()


def test_component_transform_preserves_exact_polygon_and_identity():
    candidate={'technology_ref':'ihp','components':[{'component_id':'pc_ch_15','master_id':'m','translation_um':[100,200]}],
        'masters':{'m':{'source_component_id':'pc_ch_00','scene':{'flattened_shapes':[
            {'id':'shape0','outer_um':[[0,0],[1,0],[1,2],[0,2]],'holes_um':[],
             'instance_id':'pc_ch_00.m_in_series','ownership':'compact_model','external_em_included':False}]},
            'manifest':{'terminals':[{'id':'pc_ch_00.m.G','device_id':'pc_ch_00.m',
                'position_m':[1e-6,2e-6],'anchor_um':[1,2],'position_3d_m':[1e-6,2e-6,3e-6],
                'polygon_um':[[0,0],[1,0],[1,2],[0,2]]}]}}}}
    original=deepcopy(candidate)
    shape=list(physical_design.component_shapes(candidate,'pc_ch_15'))[0]
    terminal=list(physical_design.component_terminals(candidate,'pc_ch_15'))[0]
    assert shape['outer_um']==[[100,200],[101,200],[101,202],[100,202]]
    assert shape['instance_id']=='pc_ch_15.m_in_series' and not shape['external_em_included']
    assert terminal['id']=='pc_ch_15.m.G' and terminal['position_m']==pytest.approx([101e-6,202e-6])
    assert terminal['anchor_um']==[101,202] and terminal['source_anchor_um']==[1,2]
    assert terminal['position_3d_m']==pytest.approx([101e-6,202e-6,3e-6])
    assert candidate==original


def test_rectangle_fit_collision_boundary_is_not_overlap():
    assert not physical_design._intersects([0,0,1,1],[1,0,2,1])
    assert physical_design._intersects([0,0,1.1,1],[1,0,2,1])


def test_actual_instance_capacitor_edit_regenerates_only_its_process_master(tmp_path):
    from pathlib import Path
    pytest.importorskip('pya');pytest.importorskip('cni.dlo')
    root=Path(__file__).resolve().parents[4]
    source=root/'tmp/rfic-amplifier-20260921/sources/IHP-Open-PDK/ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib'
    if not source.is_dir():pytest.skip('Pinned process geometry source absent')
    project=rfdesign.create_project()
    project=rfdesign.apply_transaction(project,{'expected_revision_id':project['revision']['design_revision_id'],
        'idempotency_key':'bind','operations':[{'op':'bind_component_model','entity_id':'master_amplifier_placeholder',
        'model_variant':'ihp_sg13g2_compact_fixture'}]})['project']
    from metaclaw_solvers.rfic_array.component_mapping import candidate_transaction
    project=rfdesign.apply_transaction(project,candidate_transaction(project,'pa_ch_01',{'cq_ff':45.},idempotency_key='cq45'))['project']
    project=rfdesign.apply_transaction(project,candidate_transaction(project,'pa_ch_02',{'vbias_v':1.11},idempotency_key='bias_only'))['project']
    result=physical_design.build(project,tmp_path/'geometry',pdk_source=source,component_ids=['pa_ch_00','pa_ch_01','pa_ch_02'])
    assert len(result['masters'])==2 and not result['fit_issues']
    components=result['components']
    values=[result['masters'][c['master_id']]['manifest']['matching_cells'][0] for c in components[:2]]
    assert components[0]['master_id']==components[2]['master_id']
    assert components[2]['parameter_binding']['vbias_v']==1.11
    assert [v['desired_value'] for v in values]==pytest.approx([40e-15,45e-15])
    assert values[0]['parameters']['w']!=values[1]['parameters']['w']
    manifest=result['masters'][components[0]['master_id']]['manifest']
    assert len(manifest['terminals'])==11
    assert {p['terminal'] for p in manifest['terminals']}=={'C','B','E','PLUS','MINUS','PLUS0','MINUS0','LA','LB'}
    assert all(p['contact_check']=='pin_subset_of_named_drawing_conductor' for p in manifest['terminals'])
    assert manifest['unresolved_terminals'][0]['terminal']=='bn'
    projection=physical_design.geometry_projection(result,artifact_id='test_geometry',z_translation_m=153.75e-6)
    assert projection['fit_passed'] and projection['solver_admission']=='blocked'
    assert all(p['external_em_included'] is False for m in projection['masters'].values() for p in m['polygons'])
    assert {'process:MIM','process:MIM_dielectric','process:Vmim'}<={p['layer_id'] for m in projection['masters'].values() for p in m['polygons']}

    assert manifest['device']['imported_macro'] is False
    assert manifest['device']['parameter_identity']=='locally_generated_primitive'
    assert {v['circuit_instance_id'] for v in manifest['matching_cells']}=={'CQ1','LQ1','R1','C13'}
    masks=[p for m in projection['masters'].values() for p in m['mask_polygons_2d']]
    assert masks and all(p['z_min_m'] is None and p['thickness_m'] is None for p in masks)
    assert all(p['source_instance_id'] and p['source_cell_path'] for p in masks)
    assert projection['source_input']['architecture']==project['architecture']

    repair=manifest['local_route_repairs'][0]
    assert repair['status']=='generated_endpoint_connection'
    assert repair['before_base_partition_count']==3 and repair['after_base_partition_count']==2
    assert repair['after_unexpected_join_count']==0 and repair['remaining_base_open']
    assert repair['proposal']['geometric_screen_passed'] and not repair['physical_qualified']
