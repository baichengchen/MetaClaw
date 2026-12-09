"""Execute one runtime repair extraction in its original engineering campaign.

The runtime owns the outer process tree. Only the native backend reserves a
campaign operation; this worker must never be wrapped in a same-ledger software
operation. Source preparation, native recognition and local saved-database
observations remain separate from process checks, RF and adoption.
"""
import argparse
from copy import deepcopy
from pathlib import Path
import re
import stat
import sys
import zipfile

from metaclaw_core import yaml_io
from metaclaw_core.ado.campaign import CampaignLedger
from metaclaw_core.rfdesign import process_evidence, process_geometry
from metaclaw_core.rfdesign.records import same
from . import engineering_campaign as campaign
from . import extraction_backend, extraction_profile, extraction_request, extraction_results
from . import phase_repair, physical_design, physical_rf_access
from .process_geometry_worker import inspect_engine, validate_request as validate_geometry_request

SCHEMA = 'metahz.rfic-process-extraction-job-result/1'
POINTER_SCHEMA = 'metahz.runtime-process-extraction-pointer/1'
LIMIT = 64 * 1024**2
MEMORY = 2 * 1024**3
EXTRACTION_FIELDS = {'source_geometry_job_id', 'source_artifact_id', 'component_id',
    'source_runtime_root', 'source_geometry_root', 'source_result', 'source_preparation'}
ENGINE_FIELDS = {'campaign_ledger', 'authority_ref', 'extraction_profile_job', 'geometry_engine'}


def _read(path):
    return yaml_io.read_yaml(path, max_bytes=LIMIT)


def _require(ok, message):
    if not ok:
        raise ValueError(message)


def _closed(value, fields, name):
    _require(isinstance(value, dict) and set(value) == fields, 'Closed '+name+' required')


def validate_request(value):
    _closed(value, {'job_id', 'project', 'extraction', 'extraction_engine'}, 'extraction worker request')
    _require(isinstance(value['job_id'], str) and re.fullmatch('[0-9a-f]{12}', value['job_id']), 'Runtime extraction job ID required')
    _closed(value['extraction'], EXTRACTION_FIELDS, 'source extraction binding')
    _closed(value['extraction_engine'], ENGINE_FIELDS, 'server extraction engine')
    source = value['extraction']
    _require(isinstance(source['source_geometry_job_id'], str)
        and re.fullmatch('[0-9a-f]{12}', source['source_geometry_job_id']), 'Runtime geometry job ID required')
    _require(source['component_id'] == 'pc_ch_00'
        and source['source_artifact_id'] == 'process_'+source['source_geometry_job_id'], 'One exact repaired phase component required')
    _require(source['source_geometry_job_id'] != value['job_id'], 'Source and extraction jobs must differ')
    from metaclaw_core.rfdesign.delivery import source_at_revision
    source_at_revision(value['project'], value['project']['revision']['design_revision_id'])
    return deepcopy(value)


def _path(value):
    _require(isinstance(value, (str, Path)) and Path(value).is_absolute(), 'Absolute owned path required')
    path = Path(value)
    for part in (path, *path.parents):
        _require(not part.is_symlink() and not (part.exists() and getattr(part.lstat(), 'st_file_attributes', 0)
            & getattr(stat, 'FILE_ATTRIBUTE_REPARSE_POINT', 0x400)), 'Linked source/attempt path rejected')
    return path.resolve(strict=True)


def validate_witness(runtime, geometry):
    """Compare every captured file directly; never regenerate or hash it."""
    with zipfile.ZipFile(runtime/'geometry-witness.zip') as archive:
        entries = archive.infolist(); names = [e.filename for e in entries]
        _require(0 < len(names) <= 4096 and len(names) == len(set(names))
            and sum(e.file_size for e in entries) <= LIMIT, 'Bounded immutable geometry witness required')
        paths = list(geometry.rglob('*'))
        for path in paths:
            _path(path)
        _require({p.relative_to(geometry).as_posix() for p in paths if p.is_file()} == set(names), 'Geometry witness inventory changed')
        for name in names:
            path = _path(geometry/name)
            _require(path.is_relative_to(geometry) and path.read_bytes() == archive.read(name), 'Geometry witness bytes changed')


def validate_source(request, ledger):
    """Authenticate the original stopped geometry worker and immutable witness."""
    source = request['extraction']; config = request['extraction_engine']
    runtime = _path(source['source_runtime_root']); geometry = _path(source['source_geometry_root'])
    source_id = source['source_geometry_job_id']
    _require(runtime.name == source_id, 'Source runtime directory differs from job')
    original = validate_geometry_request(_read(runtime/'request.yaml'))
    _require(original['job_id'] == source_id and same(original['project'], request['project'])
        and original['geometry']['component_ids'] == ['pc_ch_00']
        and same(original['geometry_engine'], config['geometry_engine']), 'Original geometry request/project/engine changed')
    repair = original['geometry'].get('repair', {})
    _require(repair.get('operation') in phase_repair.OPERATIONS, 'Only explicit supported repairs can be extracted')
    _require(_read(runtime/'geometry-execution.yaml') == {k: config[k] for k in ('campaign_ledger', 'authority_ref')},
        'Original geometry campaign configuration differs')
    authority = campaign.authority_record(ledger, config['authority_ref'])
    effective = campaign.effective_authority(ledger, config['authority_ref'])
    _require(effective.get('scope') == campaign.CO_DESIGN_SCOPE, 'Existing co-design campaign required')
    _require(_read(runtime/'geometry-authority.yaml') == dict(authority=authority,
        scope_amendment=effective.get('scope_amendment'), authority_events=ledger.store.events(config['authority_ref']),
        scope_events=ledger.store.events(campaign.CO_DESIGN_REF)), 'Captured geometry authority changed')
    campaign_root = _path(authority['execution_root'])
    attempt = campaign_root/'runtime-geometry'/source_id
    _require(geometry == attempt/'repair/geometry', 'Geometry is not the original campaign repair')
    pointer = dict(schema='metahz.runtime-campaign-geometry-pointer/1', geometry_root=str(geometry),
        campaign_attempt=str(attempt), job_id=source_id, artifact_id=source['source_artifact_id'], source_id=repair['source_id'])
    _require(_read(runtime/'geometry-pointer.yaml') == pointer, 'Original geometry pointer changed')
    receipt = _read(runtime/'geometry-campaign-execution.yaml'); row = receipt.get('ledger_receipt', {})
    _require([r for r in ledger.snapshot()['executions'] if r['id'] == row.get('id')] == [row]
        and row.get('status') == 'process_completed' and row.get('worker_completion_status') == 'stopped'
        and row.get('resources', {}).get('job_dir') == str(attempt), 'Geometry worker has no stopped campaign receipt')
    stop = _read(attempt/'owned-process-stop.yaml'); campaign._validate_stop_record(stop, row, attempt)
    tree = receipt.get('process_tree', {})
    _require(stop == receipt.get('stop_observation') and stop.get('process_tree') == tree
        and tree.get('scope') == 'windows_job_including_descendants'
        and all(type(tree.get(k)) is int and tree[k] == 0 for k in ('active_processes', 'root_exit_code', 'terminated_by_limit'))
        and type(receipt.get('exit_code')) is int and receipt['exit_code'] == 0, 'Geometry owned tree completion unavailable')
    _require(same(_read(attempt/'source-request.yaml'), original), 'Captured campaign geometry request changed')
    _require(same(_read(runtime/'result.yaml'), source['source_result']), 'Captured geometry result changed')
    envelope = source['source_result']
    _require(envelope.get('job_id') == source_id and envelope.get('design_id') == request['project']['design_id']
        and envelope.get('design_revision_id') == request['project']['revision']['design_revision_id']
        and envelope.get('result', {}).get('artifact_id') == source['source_artifact_id']
        and envelope['result'].get('physical_qualified') is False, 'Geometry result source identity differs')
    preparation = source['source_preparation']
    _require(same(_read(runtime/'repair-preparation.yaml'), preparation)
        and same(_read(attempt/'repair/preparation.yaml'), preparation), 'Original repair preparation changed')
    _require(preparation.get('schema') == 'metahz.phase-repair-preparation/1'
        and preparation.get('status') == 'prepared_unverified' and preparation.get('conductor_open') is False
        and preparation.get('native_execution') == 'not_dispatched'
        and preparation.get('candidate_artifact_id') == source['source_artifact_id']
        and preparation.get('geometry_root') == str(geometry)
        and preparation.get('operation') == repair['operation'] and preparation.get('source_id') == repair['source_id']
        and preparation.get('prepared_extraction') == str(attempt/'repair/native-prepared'), 'Positive exact repair preparation required')
    validate_witness(runtime, geometry)
    _require(same(_read(geometry/'project.json'), request['project']), 'Actual geometry project differs')
    candidate = _read(geometry/'process-geometry.json'); projection = _read(geometry/'geometry-projection.json')
    _require(same(candidate['source_input'], process_geometry.source_input(request['project']))
        and projection['artifact_id'] == source['source_artifact_id'], 'Geometry source input/artifact differs')
    expected = physical_design.geometry_projection(candidate, artifact_id=source['source_artifact_id'],
        z_translation_m=projection['z_translation_m'])
    _require(all(same(projection.get(k), v) for k, v in expected.items()), 'Geometry projection differs from retained source')
    _require(len(candidate['components']) == 1 and candidate['components'][0]['component_id'] == 'pc_ch_00', 'One phase component required')
    master = candidate['masters'][candidate['components'][0]['master_id']]
    extraction_request.verify_master_geometry(geometry, projection, master['id'])
    prepared = attempt/'repair/native-prepared'
    template = _read(prepared/'request.yaml'); plan = _read(prepared/'extraction-plan.yaml')
    extraction_request.validate_staged(template, prepared)
    extraction_backend._validate_staging(plan)
    profile = extraction_profile.validate_profile(plan['profile'])
    configured = extraction_profile.validate_profile(_read(_path(config['extraction_profile_job'])/'extraction-plan.yaml')['profile'])
    _require(same(configured, profile), 'Current configured extraction profile differs from captured repair')
    pdk = _path(config['geometry_engine']['pdk_source'])
    _require(_path(Path(profile['source_root']).parents[3]/'libs.tech/klayout/python/sg13g2_pycell_lib') == pdk,
        'Extraction deck and physical PDK are different process sources')
    _require(template['geometry_artifact_id'] == projection['artifact_id'] and template['component_id'] == 'pc_ch_00'
        and template['source_binding'] == process_evidence._source(request['project'])
        and _path(template['inputs']['layout']['source_path']) == _path(geometry/master['gds_path'])
        and _path(template['inputs']['intended']['source_path']) == _path(geometry/'pc_ch_00.sp'), 'Prepared native inputs differ from source')
    return dict(root=geometry, campaign_root=campaign_root, template=template, profile=profile,
        master=master, repair=repair, pdk_source=str(pdk))


def _assess(operation, observed, master, before, pdk_source):
    assessors = {'return_join': phase_repair.returns.assess, 'input_bus': phase_repair.inputs.assess,
        'output_bus': phase_repair.outputs.assess, 'selector_input_pair': phase_repair.selectors.assess,
        'selector_output_pair': phase_repair.selectors.assess_output,'selector_stem': phase_repair.stem.assess,
        'selector_complement': phase_repair.complement.assess}
    _require(operation in assessors,'Unsupported extraction repair operation')
    return assessors[operation](observed, master['manifest'], master['scene'],
        baseline_observation=before, pdk_source=pdk_source)


def execute(run_dir):
    root = _path(run_dir)
    _require(not (root/'result.yaml').exists() and not (root/'extraction-pointer.yaml').exists(), 'Runtime extraction attempt already retained')
    request = validate_request(_read(root/'request.yaml'))
    _require(root.name == request['job_id'], 'Runtime directory/job identity differs')
    config = request['extraction_engine']; ledger_root = _path(config['campaign_ledger'])
    _require((ledger_root/'ado.sqlite3').is_file(), 'Existing campaign ledger required')
    ledger = CampaignLedger(ledger_root); authority = config['authority_ref']
    cancelled = lambda: (root/'cancel.requested').exists()
    def check_cancel():
        if cancelled(): raise InterruptedError('Process extraction cancelled')
    check_cancel()
    inspect_engine(config['geometry_engine'])
    loaded = validate_source(request, ledger)
    policy = campaign.resolve_execution(ledger, authority, 'static_device_extraction', None)
    _require(policy['deadline'] == {'mode':'unbounded'}, 'Persisted applicable completion policy required')
    repair = loaded['repair']
    registered, baseline = phase_repair._registered(ledger, authority, repair['source_id'], loaded['pdk_source'])
    _require(same(registered, _read(loaded['root'].parent/'source-registration.yaml')), 'Preparation source registration differs')
    _require(same(baseline['profile'], loaded['profile']) and same(baseline['project'], request['project']), 'Baseline process or project differs')
    check_cancel()
    attempt = loaded['campaign_root']/'runtime-extractions'/request['job_id']
    phase_repair._contained(loaded['campaign_root'], attempt, exists=False)
    attempt.mkdir(parents=True, exist_ok=False)
    native = attempt/'native'
    pointer = dict(schema=POINTER_SCHEMA, job_id=request['job_id'],
        source_geometry_job_id=request['extraction']['source_geometry_job_id'], source_artifact_id=request['extraction']['source_artifact_id'],
        source_id=repair['source_id'], operation=repair['operation'], campaign_attempt=str(attempt), native_job=str(native),
        campaign_ledger=config['campaign_ledger'], authority_ref=authority)
    yaml_io.write_yaml(root/'extraction-pointer.yaml', pointer)
    yaml_io.write_yaml(attempt/'source-request.yaml', request, max_bytes=LIMIT)
    template = loaded['template']; master = loaded['master']
    fresh = extraction_request.prepare(master['gds_path'], 'pc_ch_00.sp', input_root=loaded['root'],
        top_cell=template['top_cell'], profile=loaded['profile'], destination=native, context=template['context'],
        source_binding=template['source_binding'], geometry_artifact_id=template['geometry_artifact_id'],
        component_id=template['component_id'], required_families=template['required_families'])
    plan = extraction_backend.prepare(fresh, native, profile=loaded['profile'])
    check_cancel()
    # This call is the sole campaign reservation and native process owner.
    extraction_backend.run_prepared(plan, authorization=dict(ledger_root=str(ledger_root), authority_ref=authority,
        family='static_device_extraction', timeout_seconds=None, memory_bytes=MEMORY), cancelled=cancelled)
    check_cancel()
    record = extraction_results.import_result(native, profile=loaded['profile'])
    phase_repair._owned(ledger, native)
    observed = physical_rf_access.inspect(native, loaded['root'], pdk_source=loaded['pdk_source'])
    local = _assess(repair['operation'], observed, master, baseline['observed'], loaded['pdk_source'])
    process_evidence.validate_local_observation(local, fresh)
    yaml_io.write_yaml(attempt/'native-observation.yaml', observed, max_bytes=LIMIT)
    yaml_io.write_yaml(attempt/'local-observation.yaml', local, max_bytes=LIMIT)
    # Changes during execution invalidate admission, even after native success.
    check_cancel()
    _require(same(_read(root/'request.yaml'), request), 'Runtime extraction request changed during execution')
    validate_source(request, ledger)
    row_after, _ = phase_repair._registered(ledger, authority, repair['source_id'], loaded['pdk_source'])
    _require(same(registered, row_after), 'Registered baseline changed during extraction')
    extraction_request.validate_staged(fresh, native)
    check_cancel()
    members = [dict(ref, size_bytes=(native/ref['path']).stat().st_size) for ref in record['raw_artifacts']]
    process_evidence._raw_members(members, record)
    result = dict(schema=SCHEMA, job_id=request['job_id'], source_geometry_job_id=pointer['source_geometry_job_id'],
        source_artifact_id=pointer['source_artifact_id'], source_binding=dict(fresh['source_binding'], component_id='pc_ch_00'),
        request=process_evidence.request_projection(fresh), record=record, local_observation=local,
        rawrefs=[{k:r[k] for k in ('path','role')} for r in members], raw_members=members,
        execution_pointer=pointer, execution_receipt=_read(native/'execution.yaml'),
        physical_qualified=False, rf_qualified=False, adopted=False)
    envelope = dict(job_id=request['job_id'], design_id=request['project']['design_id'],
        design_revision_id=request['project']['revision']['design_revision_id'], result=result)
    yaml_io.write_yaml(root/'result.yaml', envelope, max_bytes=LIMIT)
    return envelope


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True)
    try:
        execute(parser.parse_args(argv).run_dir)
    except Exception as exc:
        print(f'{type(exc).__name__}: {exc}', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
