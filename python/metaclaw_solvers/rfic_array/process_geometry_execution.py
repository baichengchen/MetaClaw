"""Bind the existing physical generator to a persisted engineering campaign."""
import argparse
import os
from pathlib import Path
import sys
from metaclaw_core import yaml_io
from metaclaw_core.ado.campaign import CampaignLedger
from . import engineering_campaign as campaign
from .process_geometry_worker import validate_request


def execute(run_dir):
    root=Path(run_dir).resolve(strict=True)
    request=validate_request(yaml_io.read_yaml(root/'request.yaml',max_bytes=16*1024**2))
    config=yaml_io.read_yaml(root/'geometry-execution.yaml',max_bytes=8192)
    if not isinstance(config,dict) or set(config)!={'campaign_ledger','authority_ref'}:
        raise ValueError('Closed server-owned geometry execution binding required')
    ledger_root=Path(config['campaign_ledger']).resolve(strict=True)
    if not (ledger_root/'ado.sqlite3').is_file():raise FileNotFoundError('Existing campaign ledger required')
    ledger=CampaignLedger(ledger_root);authority=config['authority_ref']
    effective=campaign.effective_authority(ledger,authority)
    if effective.get('scope')!=campaign.CO_DESIGN_SCOPE:
        raise ValueError('Full co-design scope amendment required for runtime geometry')
    campaign._check_scope(effective,family='software',operation='preparation',subject='rfic_component')
    policy=campaign.resolve_execution(ledger,authority,'software',None)
    if policy['deadline']!={'mode':'unbounded'}:raise ValueError('Persisted completion policy required')
    campaign._check_limits(ledger,effective,'software',None,2*1024**3)
    cancelled=lambda:(root/'cancel.requested').exists()
    if cancelled():raise InterruptedError('Geometry cancelled before campaign dispatch')
    base=campaign.authority_record(ledger,authority)
    attempt=Path(base['execution_root']).resolve(strict=True)/'runtime-geometry'/request['job_id']
    if attempt.exists():raise FileExistsError('Geometry campaign attempt already retained')
    attempt.mkdir(parents=True)
    yaml_io.write_yaml(attempt/'source-request.yaml',request,max_bytes=16*1024**2)
    yaml_io.write_yaml(attempt/'source-binding.yaml',{'runtime_job_dir':str(root),'job_id':request['job_id'],
        'project_id':request['project']['project_id'],'design_id':request['project']['design_id'],
        'design_revision_id':request['project']['revision']['design_revision_id'],'physical_qualified':False})
    if 'repair' in request['geometry']:
        yaml_io.write_yaml(root/'geometry-authority.yaml',{'authority':base,
            'scope_amendment':effective.get('scope_amendment'),'authority_events':ledger.store.events(authority),
            'scope_events':ledger.store.events(campaign.CO_DESIGN_REF)})
    command=[sys.executable,'-B','-m','metaclaw_solvers.rfic_array.process_geometry_worker','--run-dir',str(root)]
    env={'PYTHONPATH':os.environ.get('PYTHONPATH',''),'PYTHONDONTWRITEBYTECODE':'1',
         'OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1'}
    receipt=campaign.run_command(ledger,authority_ref=authority,family='software',
        case='runtime_geometry_'+request['job_id'],command=command,job_dir=attempt,
        timeout_seconds=None,memory_bytes=2*1024**3,operation='preparation',subject='rfic_component',
        env=env,cancelled=cancelled)
    if cancelled():raise InterruptedError('Geometry cancelled before result admission')
    if yaml_io.read_yaml(root/'request.yaml',max_bytes=16*1024**2)!=request:
        raise ValueError('Captured geometry request changed during execution')
    yaml_io.write_yaml(root/'geometry-campaign-execution.yaml',receipt,max_bytes=16*1024**2)
    return receipt


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--run-dir',required=True)
    execute(parser.parse_args().run_dir)


if __name__=='__main__':main()
