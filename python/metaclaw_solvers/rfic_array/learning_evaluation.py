"""Evaluate an immutable runtime Learning component through the existing campaign.

No new allocation, scheduler or authority is created. Native attempts and failed
reservations stay in the configured campaign; geometry records are never edited.
"""
from copy import deepcopy
import argparse
import json
from pathlib import Path
import re
from metaclaw_core import yaml_io
from metaclaw_core.ado.campaign import CampaignLedger
from metaclaw_core.rfdesign.records import same
from . import engineering_campaign, learning_circuit, learning_native, learning_passive
from . import extraction_backend, extraction_results

LIMIT=16*1024**2
KINDS=('native_extraction','device_circuit')


def validate_request(request):
    if not isinstance(request,dict) or set(request)!={'job_id','project','evaluation','evaluation_engine'}:
        raise ValueError('Closed server-owned Learning evaluation request required')
    job_id=request['job_id']
    if not isinstance(job_id,str) or re.fullmatch(r'[0-9a-f]{12}',job_id) is None:
        raise ValueError('Canonical runtime evaluation job identity required')
    evaluation=request['evaluation'];config=request['evaluation_engine']
    if set(evaluation)!={'evaluation_kind','source_geometry_job_id','source_artifact_id',
                        'component_id','source_component_root','source_result'}:
        raise ValueError('Closed captured source geometry binding required')
    if evaluation['evaluation_kind'] not in KINDS:raise ValueError('Unsupported evaluation kind')
    if set(config)!={'campaign_ledger','authority_ref','extraction_profile_job','geometry_engine',
                    'circuit_model_root','ngspice_executable'}:
        raise ValueError('Closed server-owned evaluation engine required')
    for key in ('campaign_ledger','extraction_profile_job','circuit_model_root','ngspice_executable'):
        if not isinstance(config[key],str) or not Path(config[key]).is_absolute() or Path(config[key]).is_symlink():
            raise ValueError('Explicit absolute server-owned evaluation path required: '+key)
    source=Path(evaluation['source_component_root'])
    if not source.is_absolute() or source.is_symlink():raise ValueError('Server-owned absolute component path required')
    component=learning_circuit._component(source)
    project=request['project'];binding=component['design_binding']
    expected={'project_id':project['project_id'],'design_id':project['design_id'],
        'design_revision_id':project['revision']['design_revision_id'],'architecture':project['architecture'],
        'job_id':evaluation['source_geometry_job_id'],'artifact_id':evaluation['source_artifact_id'],
        'component_id':evaluation['component_id']}
    captured={k:v for k,v in evaluation['source_result'].items() if k not in ('result_id','job_id')}
    if not same(binding,expected) or not same(component,captured):
        raise ValueError('Actual generated component differs from immutable runtime source')
    return component


def envelope(request,component,payload,attempt):
    kind=request['evaluation']['evaluation_kind'];binding=component['design_binding']
    if payload.get('physical_qualified') is not False:
        raise ValueError('Diagnostic payload cannot qualify the physical component')
    if kind=='native_extraction':
        if (payload.get('schema')!=learning_native.SCHEMA
                or not same(payload['expectation']['design_binding'],binding)
                or payload['request_binding']['geometry_artifact_id']!=component['artifact_id']):
            raise ValueError('Native assessment differs from selected generated component')
    elif (payload.get('schema')!='metahz.learning-cmim-circuit-result/1'
            or not same(payload.get('design_binding'),binding) or payload.get('artifact_id')!=component['artifact_id']):
        raise ValueError('Electrical diagnostic differs from selected generated component')
    return {'schema':'metahz.learning-component-evaluation/1','job_id':request['job_id'],
        'evaluation_id':'evaluation_'+request['job_id'],
        'source_geometry_job_id':request['evaluation']['source_geometry_job_id'],
        'source_artifact_id':component['artifact_id'],
        'source_binding':{k:deepcopy(binding[k]) for k in
            ('project_id','design_id','design_revision_id','architecture','component_id')},
        'source_method':{k:deepcopy(component['seed'][k]) for k in ('method_id','method_version','invocation')},
        'evaluation_kind':kind,'payload':payload,
        'rawrefs':[{'path':str(attempt/'request.yaml'),'role':'frozen_native_request'},
                   {'path':str(attempt/'execution.yaml'),'role':'owned_native_execution'},
                   {'path':str(attempt/('native/result.l2n' if kind=='native_extraction' else 'native.log')),
                    'role':'native_database' if kind=='native_extraction' else 'native_log'}],
        'physical_qualified':False,'rf_qualified':False,
        'source_geometry_unchanged':True,'native_dispatch_owner':'existing_engineering_campaign'}


def execute(request_path):
    path=Path(request_path).resolve(strict=True);runtime_root=path.parent
    request=yaml_io.read_yaml(path,max_bytes=LIMIT);component=validate_request(request)
    config=request['evaluation_engine'];ledger_root=Path(config['campaign_ledger']).resolve(strict=True)
    if not (ledger_root/'ado.sqlite3').is_file():raise FileNotFoundError('Existing campaign ledger required')
    ledger=CampaignLedger(ledger_root);authority=config['authority_ref']
    policy=engineering_campaign.effective_authority(ledger,authority)
    kind=request['evaluation']['evaluation_kind']
    family='static_device_extraction' if kind=='native_extraction' else 'channel_rf'
    resolved=engineering_campaign.resolve_execution(ledger,authority,family,None)
    if resolved['deadline']!={'mode':'unbounded'}:
        raise ValueError('Persisted completion-based policy required; request cannot disable a deadline')
    engineering_campaign._check_limits(ledger,policy,family,None,2*1024**3)
    base=engineering_campaign.authority_record(ledger,authority)
    root=Path(base['execution_root']).resolve(strict=True)/'runtime-learning'/request['job_id']
    if root.exists():raise FileExistsError('Evaluation attempt already retained; no implicit rerun')
    root.mkdir(parents=True)
    yaml_io.write_yaml(root/'runtime-source-request.yaml',request,max_bytes=LIMIT)
    attempt=root/'native';cancelled=lambda:(runtime_root/'cancel.requested').exists()
    if cancelled():raise InterruptedError('Evaluation cancelled before preparation')
    source=Path(request['evaluation']['source_component_root'])
    # Actual geometry/executable imports are validated in the same configured
    # CPython engine that generated the component, without installing anything.
    from .process_geometry_worker import inspect_engine
    inspect_engine(config['geometry_engine'])
    if kind=='native_extraction':
        profile_job=Path(config['extraction_profile_job']).resolve(strict=True)
        plan=yaml_io.read_yaml(profile_job/'extraction-plan.yaml',max_bytes=32*1024**2)
        profile=plan['profile']
        learning_passive.prepare_native(source,profile=profile,destination=attempt)
        prepared=yaml_io.read_yaml(attempt/'extraction-plan.yaml',max_bytes=32*1024**2)
        extraction_backend.run_prepared(prepared,authorization={'ledger_root':str(ledger_root),
            'family':'static_device_extraction','timeout_seconds':None,'memory_bytes':2*1024**3,
            'authority_ref':authority},cancelled=cancelled)
        if cancelled():raise InterruptedError('Evaluation cancelled before native result import')
        extraction_results.import_result(attempt,profile=profile)
        payload=learning_native.inspect(attempt,source)
    else:
        prepared=learning_circuit.prepare(source,attempt,model_root=config['circuit_model_root'],
                                         executable=config['ngspice_executable'])
        engineering_campaign.run_command(ledger,authority_ref=authority,family='channel_rf',
            case='learning_runtime_'+request['job_id'],command=prepared['command'],job_dir=attempt,
            timeout_seconds=None,memory_bytes=2*1024**3,operation='component_dc_ac',
            subject='rfic_component',cancelled=cancelled)
        if cancelled():raise InterruptedError('Evaluation cancelled before electrical result import')
        payload=learning_circuit.parse(attempt)
    # Reopen original source again after expensive work. Changes invalidate
    # attachment rather than rebinding a result to a different geometry.
    after=validate_request(request)
    if not same(after,component):raise ValueError('Generated source changed during evaluation')
    result=envelope(request,component,payload,attempt)
    yaml_io.write_yaml(root/'evaluation.yaml',result,max_bytes=LIMIT)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--request',required=True,type=Path)
    parser.add_argument('--out',required=True,type=Path)
    args=parser.parse_args()
    if args.out.exists():raise FileExistsError('Evaluation result is immutable')
    result=execute(args.request)
    with args.out.open('x',encoding='utf-8') as stream:json.dump(result,stream,allow_nan=False,separators=(',',':'))


if __name__=='__main__':main()
