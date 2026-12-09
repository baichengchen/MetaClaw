"""Actual retained geometry/white-box integration, without an RF dispatch."""
from copy import deepcopy
import json
from pathlib import Path
import pytest

from metaclaw_core import yaml_io
from metaclaw_solvers.rfic_array import channel_capsule

ROOT=Path(__file__).resolve().parents[4]
RETAINED=ROOT/'research/artifacts/rfic-whitebox-v2-20261002/worker-06/geometry'
PDK=ROOT/'tmp/rfic-amplifier-20260921/sources/IHP-Open-PDK/ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib'


@pytest.fixture(scope='module')
def original():
    pytest.importorskip('cni.dlo')
    if not RETAINED.is_dir() or not PDK.is_dir():pytest.skip('Retained local process inputs absent')
    return (json.loads((RETAINED/'project.json').read_text()),
            json.loads((RETAINED/'geometry-projection.json').read_text()))


@pytest.fixture(scope='module')
def capsule(original):
    return channel_capsule.prepare(*original,pdk_source=PDK)


def test_actual_body_and_inactive_devices_survive_both_states(capsule):
    assert capsule['channel_id']=='ch_00'
    cells={c['component_id']:c for c in capsule['whitebox']['components']}
    pa=cells['pa_ch_00']['circuit_text'];phase=cells['pc_ch_00']['circuit_text']
    assert 'COLLECTOR BASE EMITTER SUBSTRATE npn13G2' in pa
    assert 'MATCH BASE SUBSTRATE rhigh' in pa
    assert phase.count(' sg13_lv_nmos ')==8
    assert phase.count(' rhigh ')==8
    states=capsule['state_requests']
    assert [s['bit'] for s in states]==[0,1]
    assert states[0]['component_circuit_files']==states[1]['component_circuit_files']
    assert states[0]['fixed_geometry_artifact_id']==states[1]['fixed_geometry_artifact_id']
    assert states[0]['phase_biases']!=states[1]['phase_biases']
    assert all(s['source_load_boundary'] is None and not s['rf_execution_eligible'] for s in states)
    assert capsule['wp28_complete'] is False


def test_partition_inventory_is_actual_and_missing_planes_remain_missing(capsule,original):
    request=capsule['extraction_request'];project,projection=original
    expected=sum(len(projection['masters'][i['master_id']]['polygons'])+len(projection['masters'][i['master_id']].get('mask_polygons_2d',[])) for i in projection['instances']
                 if i['component_id'] in ('pa_ch_00','pc_ch_00'))
    assert len(request['object_inventory'])==expected>0
    declared=set(request['included_object_ids'])|set(request['excluded_object_ids'])|set(request['unassigned_object_ids'])
    assert declared=={r['id'] for r in request['object_inventory']}
    assert set(request['included_object_ids']).isdisjoint(request['excluded_object_ids'])
    assert request['ordered_channel_wave_ports'] is None
    assert request['shared_substrate_return_partition'] is None
    assert not request['solver_dispatch_permitted']
    assert capsule['model_validity']['gain_model_cases'][0]['readiness']=='BLOCKED_DEPENDENCY'


@pytest.mark.parametrize('defect',['stale','double_count','missing_cell','mask_as_metal'])
def test_changed_physical_input_cannot_be_packaged(original,defect):
    project,projection=deepcopy(original)
    if defect=='stale':projection['source_revision_id']='rev_9999'
    elif defect=='missing_cell':projection['instances']=[i for i in projection['instances'] if i['component_id']!='pc_ch_00']
    elif defect=='mask_as_metal':
        shape=next(iter(projection['masters'].values()))['mask_polygons_2d'][0]
        shape.update(external_em_included=True,ownership='passive_em')
    else:
        master=next(iter(projection['masters'].values()))
        shape=next(s for s in master['polygons'] if s.get('ownership')=='compact_model')
        shape['external_em_included']=True
    with pytest.raises(ValueError):channel_capsule.prepare(project,projection,pdk_source=PDK)


def test_writer_preserves_originals_and_rejects_false_state_geometry(capsule,tmp_path):
    before=deepcopy(capsule);out=tmp_path/'capsule'
    manifest=channel_capsule.write(capsule,out)
    assert capsule==before and manifest['wp28_complete'] is False
    assert (out/'pa_ch_00.sp').is_file() and (out/'pc_ch_00.sp').is_file()
    assert not (out/'extracted-network.s2p').exists()
    with pytest.raises(FileExistsError):channel_capsule.write(capsule,out)
    bad=deepcopy(capsule);bad['state_requests'][1]['fixed_geometry_artifact_id']='other'
    with pytest.raises(ValueError,match='same physical'):channel_capsule.write(bad,tmp_path/'bad')
    assert not (tmp_path/'bad').exists()


def test_production_cli_writes_blocked_capsule_without_solver(original,tmp_path,monkeypatch):
    from metaclaw_solvers.rfic_array.__main__ import main
    from metaclaw_solvers.rfic_amplifier import native_boundary
    def forbidden(*args,**kwargs):raise AssertionError('No native operation admitted')
    monkeypatch.setattr(native_boundary,'execute_native',forbidden)
    output=tmp_path/'actual'
    code=main(['channel-capsule','--request',str(RETAINED/'project.json'),
        '--projection',str(RETAINED/'geometry-projection.json'),'--pdk-source',str(PDK),'--run-dir',str(output)])
    assert code==2
    assert yaml_io.read_yaml(output/'capsule.yaml')['readiness']['rf_execution']=='blocked'


@pytest.mark.parametrize('field',['physical_qualified','rf_execution_eligible','boolean_state','source_binding','extraction','readiness'])
def test_export_cannot_promote_prepared_inputs(capsule,tmp_path,field):
    bad=deepcopy(capsule)
    if field=='physical_qualified':bad[field]=True
    elif field=='boolean_state':bad['state_requests'][0]['bit']=False
    elif field=='source_binding':bad['state_requests'][1]['source_binding']['design_revision_id']='rev_9999'
    elif field=='extraction':bad['extraction_request']['solver_dispatch_permitted']=True
    elif field=='readiness':bad['readiness']['rf_performance']='pass'
    else:bad['state_requests'][0][field]=True
    with pytest.raises(ValueError):channel_capsule.write(bad,tmp_path/'invalid')
    assert not (tmp_path/'invalid').exists()
