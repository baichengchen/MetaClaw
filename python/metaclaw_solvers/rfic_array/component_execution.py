"""Existing campaign supervision for the retained component circuit adapters."""
from copy import deepcopy
from pathlib import Path
import re
from metaclaw_core import yaml_io
from . import engineering_campaign as campaign


def policy(ledger,authority_ref):
    effective=campaign.effective_authority(ledger,authority_ref)
    if effective.get('scope')!=campaign.CO_DESIGN_SCOPE:
        raise ValueError('Component completion mode requires the full co-design scope')
    resolved=campaign.resolve_execution(ledger,authority_ref,'channel_rf',None)
    if resolved['deadline']!={'mode':'unbounded'}:raise ValueError('Persisted completion policy required')
    campaign._check_scope(effective,family='channel_rf',operation='component_dc_ac',subject='rfic_component')
    return resolved


class NativeCompletionExecution:
    """Typed in-process adapter; never accepted from a wire request or result."""
    def __init__(self,ledger,authority_ref,cancel_check=None):
        self.ledger=ledger;self.authority_ref=authority_ref;self.cancel_check=cancel_check
        self.execution_policy=policy(ledger,authority_ref)
        effective=campaign.effective_authority(ledger,authority_ref)
        campaign._check_limits(ledger,effective,'channel_rf',None,2*1024**3)

    def execute(self,command,root,env):
        root=Path(root).resolve();base=campaign.authority_record(self.ledger,self.authority_ref)
        relative=root.relative_to(Path(base['execution_root']).resolve()).as_posix()
        # Each actual executable identity probe is counted too, never launched
        # through the old unrecorded subprocess helper.
        identity=root/'engine-identity'
        cancel=lambda:bool(self.cancel_check and self.cancel_check())
        version_receipt=campaign.run_command(self.ledger,authority_ref=self.authority_ref,
            family='software',case=relative+':engine',command=[command[0],'-v'],job_dir=identity,
            timeout_seconds=None,memory_bytes=2*1024**3,operation='preparation',
            subject='rfic_component',env=env,cancelled=cancel)
        text='\n'.join((identity/name).read_text(errors='replace') for name in ('stdout.log','stderr.log'))
        if re.search(r'(?<![A-Za-z0-9])ngspice-47(?:\s|$)',text) is None:
            raise ValueError('Actual executable did not identify as ngspice-47')
        def bounded_cancel():
            if sum(p.stat().st_size for p in root.rglob('*') if p.is_file())>256*1024**2:
                raise RuntimeError('Native component artifact ceiling exceeded')
            return cancel()
        receipt=campaign.run_command(self.ledger,authority_ref=self.authority_ref,family='channel_rf',
            case=relative,command=command,job_dir=root,timeout_seconds=None,memory_bytes=2*1024**3,
            operation='component_dc_ac',subject='rfic_component',env=env,cancelled=bounded_cancel)
        bounded_cancel()
        charge=deepcopy(receipt['ledger_receipt'])
        charge.update(engine_version='ngspice-47',native_pid=receipt.get('pid'),exit_code=receipt['exit_code'],
            run_directory=str(root),owned_execution_ref='execution.yaml',
            engine_identity_ref='engine-identity/execution.yaml',
            artifact_bytes=sum(p.stat().st_size for p in root.rglob('*') if p.is_file()))
        yaml_io.write_yaml(root/'native-receipt.yaml',charge)
        return {'engine':'ngspice','version':'ngspice-47','receipt_id':charge['id'],'native_executed':True}

    def validated(self,root,request):
        root=Path(root)
        charge=yaml_io.read_yaml(root/'execution.yaml')['ledger_receipt']
        yaml_io.write_yaml(root/'native-analysis-validation.yaml',{'execution_id':charge['id'],
            'request':deepcopy(request),'physical_qualified':False,'status':'parsed_diagnostic'})

    def verify_replay(self,root,request):
        root=Path(root).resolve();receipt=yaml_io.read_yaml(root/'execution.yaml')
        charge=receipt.get('ledger_receipt',{});tree=receipt.get('process_tree',{})
        rows=[r for r in self.ledger.snapshot()['executions'] if r['id']==charge.get('id')]
        if (receipt.get('status')!='PROCESS_COMPLETED' or receipt.get('authority_ref')!=self.authority_ref
                or receipt.get('cwd')!=str(root) or receipt.get('family')!='channel_rf'
                or len(rows)!=1 or rows[0]!=charge or charge.get('worker_completion_status')!='stopped'
                or any(type(tree.get(k)) is not int or tree[k]!=0 for k in
                       ('active_processes','terminated_by_limit','root_exit_code'))):
            raise ValueError('Retained component execution is not an actual stopped campaign attempt')
        if yaml_io.read_yaml(root/'native-receipt.yaml').get('id')!=charge['id']:
            raise ValueError('Legacy result bridge differs from actual execution identity')
        parsed=yaml_io.read_yaml(root/'native-analysis-validation.yaml')
        if parsed!={'execution_id':charge['id'],'request':request,'physical_qualified':False,'status':'parsed_diagnostic'}:
            raise ValueError('Retained diagnostic was not parsed for this exact native request')
