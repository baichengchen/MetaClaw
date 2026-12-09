"""Owned process geometry worker. The runtime owns launch, limits and cancellation.

No solver, GPU, model call, engine fallback or dependency installation occurs.
"""
from __future__ import annotations
import argparse
from datetime import datetime,timezone
import importlib
import json
import re
from pathlib import Path
import sys
import time
from metaclaw_core import yaml_io


def inspect_engine(config):
    if not isinstance(config,dict) or set(config)!={'python_executable','python_paths','pdk_source'}:
        raise ValueError('Closed declared geometry-engine configuration required')
    if sys.version_info[:3]!=(3,11,7):raise ValueError('Geometry engine requires configured CPython 3.11.7')
    if Path(config['python_executable']).resolve()!=Path(sys.executable).resolve():
        raise ValueError('Running interpreter differs from declared geometry engine')
    paths=config['python_paths']
    if not isinstance(paths,list) or not 1<=len(paths)<=8 or not all(isinstance(p,str) for p in paths):
        raise ValueError('Declare one to eight geometry dependency paths')
    roots=[Path(p).resolve() for p in paths]
    if any(not p.is_dir() for p in roots):raise FileNotFoundError('Configured geometry dependency directory absent')
    source=Path(config['pdk_source']).resolve()
    if not (source/'sg13g2_tech.json').is_file():raise FileNotFoundError('Declared PCell source absent')
    # Runtime constructs the child environment. Do not fix or silently replace
    # sys.path here: unexpected resolution must fail closed.
    origins={}
    for name in ('pya','klayout.db','gdstk','cni.dlo'):
        module=importlib.import_module(name);origin=getattr(module,'__file__',None)
        if not origin or not any(Path(origin).resolve().is_relative_to(root) for root in roots):
            raise ValueError('Geometry import is outside declared dependency paths: '+name)
        origins[name]={'path':str(Path(origin).resolve()),'version':getattr(module,'__version__',None)}
    import numpy
    if not any(Path(numpy.__file__).resolve().is_relative_to(root) for root in roots+[Path(sys.prefix).resolve()]):
        raise ValueError('NumPy import is outside declared engine/dependency paths')
    origins['numpy']={'path':str(Path(numpy.__file__).resolve()),'version':numpy.__version__}
    return {'python_executable':str(Path(sys.executable).resolve()),'python_version':'.'.join(map(str,sys.version_info[:3])),
        'imports':origins,'pdk_source':str(source),'dependency_paths':[str(p) for p in roots]}


def validate_request(request):
    if not isinstance(request,dict) or set(request)!={'job_id','project','geometry','geometry_engine'}:
        raise ValueError('Closed process geometry job request required')
    from metaclaw_core.rfdesign.records import identifier
    from metaclaw_core import rfdesign
    job_id=request['job_id']
    if not isinstance(job_id,str) or re.fullmatch(r'[0-9a-f]{12}',job_id) is None:
        identifier(job_id,'job_id')
    from metaclaw_core.rfdesign.records import has_errors
    if has_errors(rfdesign.validate_project(request['project'])):
        raise ValueError('Invalid canonical geometry project')
    geometry=request['geometry']
    if not isinstance(geometry,dict) or set(geometry) not in ({'component_ids','z_translation_m'}, {'component_ids','z_translation_m','repair'}):
        raise ValueError('Geometry requires explicit component_ids and z_translation_m')
    import math
    value=geometry['z_translation_m']
    if type(value) not in (int,float) or not math.isfinite(value) or abs(value)>1:
        raise ValueError('Explicit finite source alignment within one metre required')
    ids=geometry['component_ids']
    if ids is not None and (not isinstance(ids,list) or not 1<=len(ids)<=32 or not all(isinstance(s,str) for s in ids) or len(ids)!=len(set(ids))):
        raise ValueError('Component IDs must be null or one to32 unique identifiers')
    if 'repair' in geometry:
        repair=geometry['repair']
        if (ids!=['pc_ch_00'] or not isinstance(repair,dict) or set(repair)!={'source_id','operation'}
                or repair['operation'] not in ('return_join','input_bus','output_bus','selector_input_pair','selector_output_pair','selector_stem','selector_complement')):
            raise ValueError('One canonical phase and closed supported repair selector required')
        identifier(repair['source_id'],'repair.source_id')
    return request


def _repair(root,request,engine):
    from metaclaw_core.ado.campaign import CampaignLedger
    from . import phase_repair,engineering_campaign
    import zipfile
    config=yaml_io.read_yaml(root/'geometry-execution.yaml')
    ledger=CampaignLedger(config['campaign_ledger']);authority=config['authority_ref']
    original=engineering_campaign.authority_record(ledger,authority)
    attempt=Path(original['execution_root']).resolve(strict=True)/'runtime-geometry'/request['job_id']
    if yaml_io.read_yaml(attempt/'source-request.yaml',max_bytes=16*1024**2)!=request:
        raise ValueError('Repair preparation requires exact campaign-captured runtime request')
    selector=request['geometry']['repair'];artifact='process_'+request['job_id']
    prepared=phase_repair.prepare(ledger,authority,selector['source_id'],selector['operation'],attempt/'repair',artifact,
        pdk_source=engine['pdk_source'],project=request['project'],z_translation_m=request['geometry']['z_translation_m'])
    yaml_io.write_yaml(root/'repair-preparation.yaml',prepared,max_bytes=64*1024**2)
    if prepared['status']!='prepared_unverified':
        raise ValueError('Phase repair '+prepared['status']+'; retained repair-preparation.yaml contains exact diagnostic')
    geometry=Path(prepared['geometry_root']);projection=yaml_io.read_yaml(geometry/'geometry-projection.json',max_bytes=16*1024**2)
    routing=yaml_io.read_yaml(geometry/'routing-audit.json',max_bytes=16*1024**2)
    # This local witness is byte evidence, not a second geometry authority.
    # It protects pointer consumers from later mutation without resolving PDKs.
    paths=sorted(p for p in geometry.rglob('*') if p.is_file())
    if any(p.is_symlink() for p in geometry.rglob('*')) or sum(p.stat().st_size for p in paths)>64*1024**2:
        raise ValueError('Bounded nonlinked generated geometry snapshot required')
    with zipfile.ZipFile(root/'geometry-witness.zip','x',compression=zipfile.ZIP_STORED) as archive:
        for path in paths:archive.writestr(path.relative_to(geometry).as_posix(),path.read_bytes())
    pointer=dict(schema='metahz.runtime-campaign-geometry-pointer/1',geometry_root=str(geometry.resolve()),
        campaign_attempt=str(attempt),job_id=request['job_id'],artifact_id=artifact,source_id=selector['source_id'])
    yaml_io.write_yaml(root/'geometry-pointer.yaml',pointer)
    return dict(schema='metahz.rfic-process-job-result/1',artifact_id=artifact,component_ids=['pc_ch_00'],
        fit_passed=projection['fit_passed'],physical_qualified=False,fabrication_ready=False,
        geometry_projection='geometry/geometry-projection.json',source_project='geometry/project.json',
        limitations=['Prepared source repair only; new extraction and process checks are not dispatched',
            'No parent/body/RF qualification or automatic adoption'],fit_issue_count=len(projection.get('fit_issues',[])),
        master_count=len(projection['masters']),projection_bytes=(geometry/'geometry-projection.json').stat().st_size,
        routing_audit='geometry/routing-audit.json',routing_audit_bytes=(geometry/'routing-audit.json').stat().st_size,
        whitebox='geometry/whitebox.yaml',summary={'routing':routing['summary']},
        repair={'source_id':selector['source_id'],'operation':selector['operation'],'status':'prepared_unverified',
                'native_execution':'not_dispatched','adopted':False})


def run(run_dir):
    root=Path(run_dir).resolve()
    if not root.is_dir():raise FileNotFoundError('Owned job directory must already exist')
    if (root/'result.yaml').exists() or (root/'geometry').exists():raise FileExistsError('Geometry worker never overwrites a retained attempt')
    start=time.monotonic();request={};record={'schema':'metahz.rfic-process-worker-receipt/1',
        'started_at':datetime.now(timezone.utc).isoformat(timespec='milliseconds'),
        'budget_owner':'caller-owned process-tree policy, committed-memory limit and cancellation',
        'native_rf_launches':0,'gpu_bytes':0,'status':'running'}
    try:
        request=validate_request(yaml_io.read_yaml(root/'request.yaml',max_bytes=16*1024**2))
        project=request['project'];record.update(job_id=request['job_id'],design_id=project['design_id'],
            design_revision_id=project['revision']['design_revision_id'])
        record['engine']=inspect_engine(request['geometry_engine'])
        if 'repair' in request['geometry']:
            result=_repair(root,request,record['engine'])
            record.update(status='completed',elapsed_seconds=time.monotonic()-start)
            result['execution_receipt']='execution.yaml'
            yaml_io.write_yaml(root/'result.yaml',{key:record[key] for key in ('job_id','design_id','design_revision_id')}|{'result':result})
            return result
        from .physical_design import build,geometry_projection
        candidate=build(project,root/'geometry',pdk_source=record['engine']['pdk_source'],
                        component_ids=request['geometry']['component_ids'])
        artifact_id='process_'+request['job_id']
        projection=geometry_projection(candidate,artifact_id=artifact_id,z_translation_m=request['geometry']['z_translation_m'])
        from .process_routing import audit_candidate
        routing=audit_candidate(candidate,artifact_id=artifact_id)
        # Compact retained topology status remains readable in an offline bundle.
        # The complete per-via/per-island audit is a separate owned artifact.
        projection['routing_audit_summary']=routing['summary']
        from .whitebox_sources import build_sources,validate_source_agreement,local_source_inventory
        from metaclaw_core.rfdesign.whitebox import compile_whitebox
        sources=build_sources(project,pdk_source=record['engine']['pdk_source'],
            component_ids=[i['component_id'] for i in candidate['components']],layout_projection=projection)
        agreement=validate_source_agreement(project,sources,pdk_source=record['engine']['pdk_source'])
        whitebox=compile_whitebox(project,**sources,layout_projection=projection)
        whitebox_root=root/'geometry/whitebox';whitebox_root.mkdir()
        for cell in whitebox['components']:
            (whitebox_root/(cell['component_id']+'.sp')).write_text(cell['circuit_text'],encoding='ascii')
        yaml_io.write_yaml(root/'geometry/whitebox.yaml',whitebox,max_bytes=16*1024**2)
        yaml_io.write_yaml(root/'geometry/whitebox-source-inventory.yaml',local_source_inventory(record['engine']['pdk_source']))
        record['whitebox_source_agreement']=agreement
        projection['whitebox']=whitebox
        payload=json.dumps(projection,separators=(',',':'),allow_nan=False)
        if len(payload.encode('utf-8'))>16*1024**2:raise ValueError('Geometry projection exceeds16MiB admission')
        (root/'geometry/geometry-projection.json').write_text(payload,encoding='utf-8')
        routing_payload=json.dumps(routing,separators=(',',':'),allow_nan=False)
        routing_bytes=len(routing_payload.encode('utf-8'))
        if routing_bytes>16*1024**2:raise ValueError('Routing audit exceeds16MiB artifact admission')
        (root/'geometry/routing-audit.json').write_text(routing_payload,encoding='utf-8')
        record['routing_audit_elapsed_seconds']=routing['elapsed_seconds']
        result={'schema':'metahz.rfic-process-job-result/1','artifact_id':artifact_id,
            'component_ids':[row['component_id'] for row in candidate['components']],
            'fit_passed':projection['fit_passed'],'physical_qualified':False,'fabrication_ready':False,
            'geometry_projection':'geometry/geometry-projection.json','source_project':'geometry/project.json',
            'limitations':candidate['limitations'],'fit_issue_count':len(candidate['fit_issues']),
            'master_count':len(candidate['masters']),'projection_bytes':len(payload.encode('utf-8')),
            'routing_audit':'geometry/routing-audit.json','routing_audit_bytes':routing_bytes,
            'whitebox':'geometry/whitebox.yaml','whitebox_circuits':'geometry/whitebox',
            'summary':{'routing':routing['summary']}}
        record['status']='completed';record['elapsed_seconds']=time.monotonic()-start
        result['execution_receipt']='execution.yaml'
        yaml_io.write_yaml(root/'result.yaml',{key:record[key] for key in ('job_id','design_id','design_revision_id')}|{'result':result})
        return result
    except Exception as exc:
        record['status']='failed';record['error']={'type':type(exc).__name__,'message':str(exc)}
        record['elapsed_seconds']=time.monotonic()-start
        if not (root/'result.yaml').exists():
            yaml_io.write_yaml(root/'result.yaml',{'job_id':request.get('job_id'),
                'design_id':request.get('project',{}).get('design_id'),
                'design_revision_id':request.get('project',{}).get('revision',{}).get('design_revision_id'),
                'failure':record['error']})
        raise
    finally:
        record['finished_at']=datetime.now(timezone.utc).isoformat(timespec='milliseconds')
        yaml_io.write_yaml(root/'execution.yaml',record)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run-dir',required=True)
    args=parser.parse_args(argv)
    try:run(args.run_dir)
    except Exception as exc:
        print(f'{type(exc).__name__}: {exc}',file=sys.stderr);return 1
    return 0


if __name__=='__main__':raise SystemExit(main())

