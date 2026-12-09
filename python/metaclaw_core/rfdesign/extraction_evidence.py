"""Read-only admission of retained device-extraction evidence, never execution.

The solver adapter owns recognition and parameter semantics. This boundary
checks immutable request association, declared outcome consistency and actual
contained raw members. Matching writable files is not execution authentication
or structural/RF qualification. No process, solver or model is imported here.
"""
from copy import deepcopy
from pathlib import Path, PurePosixPath
import stat
from metaclaw_core import yaml_io

from .records import closed, dumps, identifier, same, finite_number
from . import extraction_observations

SCHEMA = 'metahz.rfic-device-extraction-result/1'
SCHEMA_V2 = 'metahz.rfic-device-extraction-result/2'
BINDING_FIELDS = ('request_id','attempt_id','nonce','profile_id','source_binding',
                  'geometry_artifact_id','component_id','top_cell','dbu_um')
PRODUCERS = ('klayout_official_ihp','SYNTHETIC_ADAPTER_TEST')
MAX_RAW_BYTES = 64 * 1024**2
MAX_DOCUMENT_BYTES = 8 * 1024**2
MAX_RECORDS = 100_000


def contained_member(root, relative, *, max_bytes=MAX_RAW_BYTES):
    """Regular member under a fixed root, rejecting links/junctions and traversal.

    Read-only artifact inspection, not a hostile concurrent filesystem sandbox.
    Native callers must use the existing controlled staging/worker boundary.
    """
    if (not isinstance(relative,str) or not relative or len(relative)>1024 or '\\' in relative
            or ':' in relative or '\x00' in relative):
        raise ValueError('Invalid extraction artifact path')
    parts=PurePosixPath(relative)
    if parts.is_absolute() or any(p in ('','.', '..') for p in relative.split('/')):
        raise ValueError('Extraction artifact path must be a contained relative member')
    base=Path(root)
    if not base.is_dir():raise ValueError('Extraction artifact root is absent')
    info=base.lstat()
    if base.is_symlink() or getattr(info,'st_file_attributes',0)&getattr(stat,'FILE_ATTRIBUTE_REPARSE_POINT',0x400):
        raise ValueError('Extraction artifact root cannot be a link/reparse point')
    current=base
    for name in parts.parts:
        current=current/name
        try: info=current.lstat()
        except OSError as exc:raise ValueError('Missing extraction raw member: '+relative) from exc
        if stat.S_ISLNK(info.st_mode) or getattr(info,'st_file_attributes',0)&getattr(stat,'FILE_ATTRIBUTE_REPARSE_POINT',0x400):
            raise ValueError('Extraction artifact links/reparse points are not admitted')
    if not current.resolve().is_relative_to(base.resolve()) or not current.is_file():
        raise ValueError('Extraction raw member must be a contained regular file')
    if info.st_size>max_bytes:raise ValueError('Extraction raw member exceeds its byte ceiling')
    return current


def _status(value, name, allowed):
    closed(value,name,('status',))
    if value['status'] not in allowed:raise ValueError('Unknown extraction '+name+' status')


def _inventory(values, name):
    if not isinstance(values,list) or len(values)>MAX_RECORDS:
        raise ValueError('Extraction '+name+' inventory is not bounded')
    ids=set()
    for item in values:
        if not isinstance(item,dict) or not isinstance(item.get('id'),str) or not item['id'] or len(item['id'])>512:
            raise ValueError('Extraction '+name+' record requires an identity')
        if item['id'] in ids:raise ValueError('Duplicate extraction '+name+' identity')
        ids.add(item['id'])
    return ids


def validate_record(result, *, request):
    """Validate transport only, without accessing raw files or authenticating a run.

    Portable bundles use this same structural boundary. Live authoring must
    additionally call inspect_result with the retained artifact root.
    """
    modern=isinstance(result,dict) and result.get('schema')==SCHEMA_V2
    additions=(*extraction_observations.FIELDS,'geometry_interpretation') if modern else ()
    closed(result,'extraction_result',('schema',*BINDING_FIELDS,'execution','recognition','comparison',
        'process_rules','raw_artifacts','devices','nets','regions','reduction_map','diagnostics',
        'physical_qualified','rf_qualified',*additions))
    if result['schema'] not in (SCHEMA,SCHEMA_V2) or result['physical_qualified'] is not False or result['rf_qualified'] is not False:
        raise ValueError('Extraction record cannot assert physical or RF qualification')
    if not modern and request.get('native_policy') is not None:
        raise ValueError('Legacy record cannot satisfy current native policy')
    if not isinstance(request,dict) or any(k not in request or not same(result[k],request[k]) for k in BINDING_FIELDS):
        raise ValueError('Extraction result differs from its frozen request binding')
    for key in ('request_id','attempt_id','profile_id','geometry_artifact_id','component_id'):
        identifier(result[key],key)
    if not isinstance(result['nonce'],str) or not 1<=len(result['nonce'])<=256:
        raise ValueError('Extraction attempt nonce required')
    if not isinstance(result['top_cell'],str) or not 1<=len(result['top_cell'])<=512:
        raise ValueError('Extraction top cell required')
    if finite_number(result['dbu_um'],'dbu_um')<=0:raise ValueError('Extraction DBU must be positive')
    binding=result['source_binding']
    closed(binding,'source_binding',('project_id','design_id','design_revision_id','architecture'))
    for key in ('project_id','design_id','design_revision_id'):identifier(binding[key],key)
    fixture=(binding['architecture']=='process_fixture' and isinstance(request.get('context'),dict)
             and request['context'].get('mode')=='process_fixture')
    if binding['architecture'] not in ('monolithic_on_die','single_die_aip') and not fixture:
        raise ValueError('Unknown architecture or missing explicit process fixture context')
    execution=result['execution']
    closed(execution,'execution',('status','exit_code','producer'))
    if execution['status'] not in ('completed','failed','cancelled','timed_out','not_run') or execution['producer'] not in PRODUCERS:
        raise ValueError('Unknown extraction execution or producer')
    if execution['exit_code'] is not None and type(execution['exit_code']) is not int:
        raise ValueError('Extraction exit code must be an integer or null')
    if execution['status']=='completed' and execution['exit_code']!=0:
        raise ValueError('Completed extraction requires a zero process exit')
    _status(result['recognition'],'recognition',('complete','incomplete','not_evaluated'))
    _status(result['comparison'],'comparison',('match','mismatch','not_requested','inconclusive'))
    _status(result['process_rules'],'process_rules',('pass','fail','not_requested','inconclusive'))
    if execution['status']!='completed' and (result['recognition']['status']=='complete'
            or result['comparison']['status'] in ('match','mismatch') or result['process_rules']['status'] in ('pass','fail')):
        raise ValueError('Incomplete execution cannot publish completed specimen verdicts')
    _inventory(result['devices'],'devices');net_ids=_inventory(result['nets'],'nets');region_ids=_inventory(result['regions'],'regions')
    if result['recognition']['status']=='complete' and not result['devices']:
        raise ValueError('A physical component cannot have an empty complete device inventory')
    for key in ('diagnostics','reduction_map'):
        if not isinstance(result[key],list) or len(result[key])>MAX_RECORDS:raise ValueError('Unbounded extraction '+key)
    for device in result['devices']:
        for key in ('family','name'):
            if not isinstance(device.get(key),str) or not device[key]:raise ValueError('Extracted device family/name required')
        terminals=device.get('terminals');parameters=device.get('parameters')
        if not isinstance(terminals,list) or not 1<=len(terminals)<=32:raise ValueError('Extracted device terminals required')
        if not isinstance(parameters,list) or len(parameters)>256:raise ValueError('Bounded extracted device parameters required')
        roles=set();names=set()
        for terminal in terminals:
            closed(terminal,'terminal',('role','net_id'),('region_id',))
            role=terminal['role']
            if not isinstance(role,str) or not role or role in roles:raise ValueError('Duplicate or invalid extracted terminal role')
            roles.add(role)
            if terminal['net_id'] is None:
                if not any(isinstance(d,dict) and d.get('device_id')==device['id'] and d.get('role')==role
                           and d.get('code')=='UNCONNECTED_RECOGNIZED_TERMINAL' for d in result['diagnostics']):
                    raise ValueError('Unconnected extracted terminal requires its explicit diagnostic')
            elif terminal['net_id'] not in net_ids:raise ValueError('Extracted terminal references an unknown net')
            if terminal.get('region_id') is not None and terminal['region_id'] not in region_ids:
                raise ValueError('Extracted terminal references an unknown region')
        for parameter in parameters:
            closed(parameter,'parameter',('name','value','unit','unit_authority'))
            name=parameter['name']
            if not isinstance(name,str) or not name or name in names:raise ValueError('Duplicate or invalid extracted parameter')
            names.add(name);finite_number(parameter['value'],'parameter.value')
            unknown=(parameter['unit']=='unknown' and parameter['unit_authority'] is None
                and result['recognition']['status']=='incomplete'
                and any(isinstance(d,dict) and d.get('code')=='UNMAPPED_PARAMETER_UNIT'
                        and d.get('device_id')==device['id'] and d.get('parameter')==name for d in result['diagnostics']))
            if not unknown and any(not isinstance(parameter[key],str) or not parameter[key] for key in ('unit','unit_authority')):
                raise ValueError('Extracted parameter units and provenance required')
        if not isinstance(device.get('raw_locator'),dict):raise ValueError('Extracted device raw locator required')
    if len(dumps(result).encode('utf-8'))>MAX_DOCUMENT_BYTES:raise ValueError('Extraction result exceeds byte ceiling')
    observation_summary={'scope':'legacy_inventory_only','mode_applicability':'unavailable',
                         'body_access_qualified':False,'physical_open_inferred':False}
    if modern:
        observation_summary=extraction_observations.validate_observations(result,request=request)
        extraction_observations.validate_unadmitted_interpretation(result)
    return observation_summary


def inspect_result(result, *, request, artifact_root):
    """Check transport and retained raw members; never authenticate execution."""
    observation_summary=validate_record(result,request=request)
    execution=result['execution']
    raw=result['raw_artifacts']
    if not isinstance(raw,list) or len(raw)>64:raise ValueError('Extraction raw artifact list is not bounded')
    paths=set();total=0;members=[]
    for ref in raw:
        closed(ref,'raw_artifact',('path','role','media_type'),('size_bytes',))
        if not all(isinstance(ref[k],str) and 0<len(ref[k])<=256 for k in ('role','media_type')):
            raise ValueError('Extraction raw role and media type required')
        path=contained_member(artifact_root,ref['path'])
        if ref['path'] in paths:raise ValueError('Duplicate extraction raw artifact')
        paths.add(ref['path'])
        size=path.stat().st_size;total+=size
        if total>MAX_RAW_BYTES:raise ValueError('Extraction raw artifacts exceed aggregate byte ceiling')
        if 'size_bytes' in ref and (type(ref['size_bytes']) is not int or ref['size_bytes']!=size):
            raise ValueError('Extraction raw artifact byte count differs')
        members.append({**ref,'size_bytes':size})
    if execution['status']=='completed' and not any(m['size_bytes']>0 and m['role'] in ('extracted_netlist','native_raw_output') for m in members):
        raise ValueError('Completed extraction requires nonempty raw output')
    receipts=[m for m in members if m['role']=='execution_receipt']
    if execution['status']=='completed':
        if len(receipts)!=1:raise ValueError('Completed extraction requires exactly one execution receipt')
        receipt_path=contained_member(artifact_root,receipts[0]['path'],max_bytes=1024**2)
        receipt=yaml_io.read_yaml(receipt_path,max_bytes=1024**2)
        if (not isinstance(receipt,dict) or any(key not in receipt or not same(receipt[key],request[key]) for key in BINDING_FIELDS)
                or receipt.get('producer')!=execution['producer'] or receipt.get('status')!='COLLECTED'
                or type(receipt.get('exit_code')) is not int or receipt['exit_code']!=0):
            raise ValueError('Execution receipt differs from the collected request/attempt')
    return {'record':deepcopy(result),'raw_members':members,'native_observation_scope':observation_summary,
        'evidence_class':'synthetic_adapter_test' if execution['producer']=='SYNTHETIC_ADAPTER_TEST' else 'retained_native_record',
        'execution_attestation':'not_established_by_file_inspection',
        'physical_qualified':False,'rf_qualified':False,
        'limitations':['Request/record/raw member consistency is not independent execution authentication.',
                       'Recognition semantics and process fixture qualification require the admitted backend.']}
