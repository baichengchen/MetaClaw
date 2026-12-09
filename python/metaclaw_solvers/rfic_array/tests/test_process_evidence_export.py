"""Synthetic /2 importer through portable delivery; no native execution."""
from copy import deepcopy
from pathlib import Path
import pytest
from metaclaw_core import rfdesign
from metaclaw_core.rfdesign import process_evidence, extraction_evidence
from metaclaw_core.rfdesign.records import has_errors
from metaclaw_core.rfdesign.tests.test_process_evidence import supplied
from metaclaw_solvers.rfic_array.tests.test_extraction_native_integration import supplied_case, retained_result
from metaclaw_solvers.rfic_array.extraction_backend import IDENTITY_FIELDS


def bundle_with_native(tmp_path):
    bundle=supplied();entry=bundle['process_geometry_evidence']['test_geometry']
    case=supplied_case();request=case[0]
    request.update(source_binding=deepcopy(entry['source_binding']),geometry_artifact_id='test_geometry',component_id='pa_ch_00')
    request['source_revision_id']=entry['source_binding']['design_revision_id']
    # This constructs one consistent SYNTHETIC specimen before the tests apply
    # individual mutations. The real normalizer must still reject any mismatch.
    case[1].update({key:deepcopy(request[key]) for key in IDENTITY_FIELDS})
    result=retained_result(tmp_path,case)
    checked=extraction_evidence.inspect_result(result,request=request,artifact_root=tmp_path)
    entry['components'][0]['extractions']=[{'request':process_evidence.request_projection(request),
        'record':result,'local_observation':None,'raw_members':checked['raw_members']}]
    return bundle


def test_actual_importer_contract_survives_offline_relocation(tmp_path,monkeypatch):
    bundle=bundle_with_native(tmp_path)
    def forbidden(*args,**kwargs):raise AssertionError('No raw file or native lookup on reopen')
    monkeypatch.setattr(Path,'open',forbidden)
    reopened=rfdesign.reopen_bundle(bundle)
    assert not has_errors(reopened['issues'])
    evidence=reopened['process_geometry_evidence']['test_geometry']
    record=evidence['components'][0]['extractions'][0]['record']
    assert record['schema']=='metahz.rfic-device-extraction-result/2'
    assert record['execution']['producer']=='SYNTHETIC_ADAPTER_TEST'
    assert record['process_rules']['status']=='not_requested'
    assert evidence['verification']['execution_authenticated'] is False
    assert evidence['verification']['raw_artifacts_available'] is False


@pytest.mark.parametrize('mutate',[
    lambda i:i['record'].update(geometry_artifact_id='negative_other'),
    lambda i:i['request'].update(geometry_artifact_id='negative_other'),
    lambda i:i['record'].update(physical_qualified=True),
    lambda i:i['record']['mode_observation']['observed'].update(run_mode='deep'),
    lambda i:i['raw_members'][0].update(path='../outside'),
    lambda i:i['raw_members'][0].update(size_bytes=True),
    lambda i:i['record']['terminal_observations'][0].update(dbu_um=.005),
])
def test_importer_and_portable_boundaries_reject_mutations(tmp_path,mutate):
    bundle=bundle_with_native(tmp_path)
    mutate(bundle['process_geometry_evidence']['test_geometry']['components'][0]['extractions'][0])
    result=rfdesign.reopen_bundle(bundle)
    assert has_errors(result['issues']) and not result['process_geometry_evidence']


def test_completed_inspection_still_requires_actual_raw_members_before_authoring(tmp_path):
    case=supplied_case();record=retained_result(tmp_path,case)
    (tmp_path/'synthetic-observations.json').unlink()
    with pytest.raises(ValueError,match='Missing extraction raw'):
        extraction_evidence.inspect_result(record,request=case[0],artifact_root=tmp_path)
    # Pure transport validation deliberately does not pretend to perform that check.
    extraction_evidence.validate_record(record,request=case[0])


def test_attach_local_source_above_portable_limit_keeps_geometry_and_canonical_limit(tmp_path,monkeypatch):
    """Real source/GDS verifier and attach; synthetic extraction, no native run.

    Only staged-engine identity is stubbed: this specimen has no engine/deck.
    Source reconstruction, GDS masks, raw-member checks and bundle replay run
    through their production implementations.
    """
    import json
    pya=pytest.importorskip('pya')
    from metaclaw_core import yaml_io
    from metaclaw_core.rfdesign import delivery, process_geometry
    from metaclaw_solvers.rfic_array import extraction_request, physical_design, process_evidence_export as exporter
    from metaclaw_solvers.rfic_array.tests.test_source_device_projection import candidate
    project=delivery.source_at_revision(supplied()['project'],'rev_0008')
    source=candidate();source['source_input']=process_geometry.source_input(project)
    source['components'][0].update(component_id='pc_ch_00',channel_id='ch_00')
    geometry=tmp_path/'geometry';geometry.mkdir();job=tmp_path/'job'
    projection=physical_design.geometry_projection(source,artifact_id='synthetic_large_source',z_translation_m=0)
    (geometry/'geometry-projection.json').write_text(json.dumps(projection),encoding='utf-8')
    producer=geometry/'process-geometry.json'
    # Whitespace grows bytes without fabricating millions of geometry objects.
    producer.write_text(json.dumps(source)+' ' * exporter.LIMIT,encoding='utf-8')
    assert exporter.LIMIT < producer.stat().st_size < extraction_request.LIMIT
    layout=pya.Layout();layout.dbu=.001;top=layout.create_cell('fixture')
    top.shapes(layout.layer(8,0)).insert(pya.Polygon([pya.Point(0,0),pya.Point(1000,0),pya.Point(1000,1000)]))
    gds=geometry/'fixture.gds';layout.write(str(gds))
    binding=process_geometry.make_binding(project,projection['artifact_id'],['pc_ch_00'])
    applied=rfdesign.apply_transaction(project,{'expected_revision_id':'rev_0008','idempotency_key':'large_source_fixture',
        'operations':[{'op':'bind_process_geometry','binding':binding}]})
    assert applied['status']=='applied'
    from metaclaw_core.rfdesign.tests.test_circuit_diagnostic import supplied as circuit_fixture
    from metaclaw_core.rfdesign.tests.test_controller_layout import supplied as controller_fixture
    _,diagnostic=circuit_fixture(project)
    _,controller=controller_fixture()
    bundle=rfdesign.export_bundle(applied['project'],process_geometry_artifacts={projection['artifact_id']:projection},
        circuit_diagnostics={diagnostic['id']:diagnostic},controller_layout_artifacts={controller['artifact_id']:controller})
    case=supplied_case();request=case[0]
    request.update(source_binding=process_evidence._source(project),source_revision_id='rev_0008',
        geometry_artifact_id=projection['artifact_id'],component_id='pc_ch_00',
        inputs={'layout':{'source_path':str(gds.resolve())}})
    case[1].update({key:deepcopy(request[key]) for key in IDENTITY_FIELDS})
    record=retained_result(job,case)
    yaml_io.write_yaml(job/'request.yaml',request);yaml_io.write_yaml(job/'result.yaml',record)
    staging_checks=[]
    def synthetic_staged_identity(value,root):
        assert value==request and Path(root)==job
        staging_checks.append(True)
    monkeypatch.setattr(extraction_request,'validate_staged',synthetic_staged_identity)
    result=exporter.attach(bundle,geometry_root=geometry,extraction_job=job)
    assert staging_checks and result['process_geometry_artifacts']==bundle['process_geometry_artifacts']
    assert result['circuit_diagnostics']==bundle['circuit_diagnostics']
    assert result['controller_layout_artifacts']==bundle['controller_layout_artifacts']
    assert not has_errors(rfdesign.reopen_bundle(result)['issues'])
    assert result['process_geometry_evidence'][projection['artifact_id']]['physical_qualified'] is False
    assert exporter.LIMIT==yaml_io.MAX_BYTES==16*1024**2
    with pytest.raises(yaml_io.YamlError,match='byte limit'):
        yaml_io.loads('{}'+' '*exporter.LIMIT,max_bytes=exporter.LIMIT)
    # The larger local-reader allowance must not bypass exact original GDS.
    top.shapes(layout.layer(8,0)).insert(pya.Box(2000,2000,2100,2100));layout.write(str(gds))
    with pytest.raises(ValueError,match='Actual GDS masks differ'):
        exporter.attach(bundle,geometry_root=geometry,extraction_job=job)
    # Above the existing source bound still fails before further interpretation.
    with producer.open('ab') as stream:stream.write(b' '*(extraction_request.LIMIT+1-producer.stat().st_size))
    with pytest.raises(ValueError,match='bounded input size'):
        exporter.attach(bundle,geometry_root=geometry,extraction_job=job)
