from pathlib import Path
import sys
import pytest
from metaclaw_core import rfdesign,yaml_io
from metaclaw_solvers.rfic_array import process_geometry_worker as worker


def request():
    return {'job_id':'geometry_test','project':rfdesign.create_project(),
        'geometry':{'component_ids':['pa_ch_00'],'z_translation_m':.00015375},
        'geometry_engine':{'python_executable':sys.executable,'python_paths':['missing'],'pdk_source':'missing'}}


def test_wrong_engine_does_not_fallback():
    config=request()['geometry_engine'];config['python_executable']='different-python.exe'
    with pytest.raises(ValueError,match='interpreter'):worker.inspect_engine(config)


def test_runtime_numeric_leading_job_identity_is_admitted_but_paths_are_not():
    value=request();value['job_id']='1ef7277eab2a'
    assert worker.validate_request(value)['job_id']=='1ef7277eab2a'
    for bad in ('../escape','12/34','123'):
        value['job_id']=bad
        with pytest.raises(ValueError):worker.validate_request(value)


def test_bad_geometry_fails_before_any_generation(tmp_path):
    value=request();value['geometry']['z_translation_m']=float('inf')
    with pytest.raises(ValueError,match='alignment'):worker.validate_request(value)
    value=request();value['geometry']['component_ids']=['pa_ch_00','pa_ch_00']
    with pytest.raises(ValueError,match='unique'):worker.validate_request(value)


@pytest.mark.parametrize('operation',['selector_output_pair','selector_stem','selector_complement'])
def test_selector_extension_keeps_closed_canonical_worker_request(operation):
    value=request()
    value['geometry'].update(component_ids=['pc_ch_00'],
        repair={'source_id':'registered_source','operation':operation})
    assert worker.validate_request(value) is value
    value['geometry']['component_ids']=['pc_ch_01']
    with pytest.raises(ValueError,match='canonical phase'):worker.validate_request(value)
    value['geometry']['component_ids']=['pc_ch_00']
    value['geometry']['repair']['path']='C:/unowned/layout.gds'
    with pytest.raises(ValueError,match='closed supported'):worker.validate_request(value)


def test_worker_retains_failure_and_never_overwrites(tmp_path):
    yaml_io.write_yaml(tmp_path/'request.yaml',request())
    with pytest.raises(FileNotFoundError):worker.run(tmp_path)
    assert yaml_io.read_yaml(tmp_path/'execution.yaml')['status']=='failed'
    assert yaml_io.read_yaml(tmp_path/'result.yaml')['failure']['type']=='FileNotFoundError'
    with pytest.raises(FileExistsError):worker.run(tmp_path)


def test_worker_success_small_receipt_uses_frozen_revision(tmp_path,monkeypatch):
    import json
    from copy import deepcopy
    pytest.importorskip('pya')
    retained=Path(__file__).resolve().parents[4]/'research/artifacts/rfic-array4x4-process-design-20261002/worker-02-stack-pins/geometry'
    if not retained.is_dir():pytest.skip('Actual retained process fixture unavailable')
    candidate=json.loads((retained/'process-geometry.json').read_text())
    value=request();value['project']=json.loads((retained/'project.json').read_text())
    value['geometry']['component_ids']=None
    yaml_io.write_yaml(tmp_path/'request.yaml',value)
    source=Path(__file__).resolve().parents[4]/'tmp/rfic-amplifier-20260921/sources/IHP-Open-PDK/ihp-sg13g2/libs.tech/klayout/python/sg13g2_pycell_lib'
    monkeypatch.setattr(worker,'inspect_engine',lambda c:{'pdk_source':str(source),'imports':{}})
    candidate['source_input']=rfdesign.process_geometry.source_input(value['project'])
    from metaclaw_solvers.rfic_array import physical_design
    def build(project,destination,**kw):
        destination.mkdir();assert project['revision']==value['project']['revision']
        return deepcopy(candidate)
    monkeypatch.setattr(physical_design,'build',build)
    result=worker.run(tmp_path)
    assert result['artifact_id']=='process_geometry_test' and not result['physical_qualified']
    stored=yaml_io.read_yaml(tmp_path/'result.yaml')
    assert stored['design_revision_id']==value['project']['revision']['design_revision_id']
    assert yaml_io.read_yaml(tmp_path/'execution.yaml')['native_rf_launches']==0
    routing=json.loads((tmp_path/result['routing_audit']).read_text())
    summary=result['summary']['routing']
    assert summary==routing['summary']
    assert summary['component_count']==32 and summary['master_count']==2
    assert summary['blocked_component_count']==32 and not summary['solver_dispatch_permitted']
    assert summary['terminal_contact_count']==752 and summary['open_net_count']==144
    assert summary['missing_device_terminal_count']==16
    assert len(routing['masters'])==2 and len(routing['instances'])==32
    assert routing['design_revision_id']==value['project']['revision']['design_revision_id']
    phase=next(master for master in routing['masters'].values() if master['representative_component_id'].startswith('pc_'))
    assert phase['counts_per_master']['open_net_count']==9 and phase['instance_count']==16
    last=next(item for item in routing['instances'] if item['component_id']=='pc_ch_15')
    assert last['translation_um']==next(item for item in candidate['components'] if item['component_id']=='pc_ch_15')['translation_um']
    assert all(instance['coordinate_frame'].startswith('master_local') for instance in routing['masters'].values())
    assert 'routing_audit' not in json.loads((tmp_path/result['geometry_projection']).read_text())
    projection=json.loads((tmp_path/result['geometry_projection']).read_text())
    assert projection['routing_audit_summary']==summary
    assert projection['whitebox']['physical_qualified'] is False
    assert len(projection['whitebox']['components'])==32
    assert (tmp_path/'geometry/whitebox/pc_ch_00.sp').is_file()
    from metaclaw_core.rfdesign.process_geometry import validate_projection
    validate_projection(projection)
    projection['routing_audit_summary']['solver_dispatch_permitted']=True
    with pytest.raises(ValueError,match='blocked physical qualification'):validate_projection(projection)
