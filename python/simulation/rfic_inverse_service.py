"""RFIC inverse jobs on the existing authenticated runtime and durable job store.

Solver code executes only inside a known owned worker. Catalog pointers are
operator-side local configuration; browser input cannot supply filesystem paths.
"""
from pathlib import Path
from contextlib import nullcontext
import re
import threading
import time
import uuid

from metaclaw_core import yaml_io
from metaclaw_core.ado.persistence import ArtifactStore
from metaclaw_core.ado.campaign import CampaignLedger
from metaclaw_core.rfic_inverse_report import project_result
from metaclaw_core.rfic_inverse_contract import (CAPABILITIES,READINESS_SCHEMA,RESULT_SCHEMA,
    validate_campaign,validate_specification,identifier,closed)
try:
    from .rfic_service import RficService,RficAmplifierService,RficNotFoundError,TERMINAL,utc_now
except ImportError:
    from rfic_service import RficService,RficAmplifierService,RficNotFoundError,TERMINAL,utc_now


class RficInverseService(RficAmplifierService):
    WORKER_MODULE='metaclaw_solvers.rfic_inverse.worker'
    WORKER_TIMEOUT=21600
    DESCRIPTION_SCHEMA='metahz.rfic-inverse-campaign-envelope/1'
    WORKER_UNAVAILABLE_MESSAGE=('This runtime does not include the physical RFIC campaign worker. '
        'The native amplifier worker is separate. Install the physical campaign viewer and configure its retained geometry/history; native physical execution still requires qualified solver inputs.')
    UNVERIFIABLE_RESULT=('Stored inverse result cannot be verified against the current campaign source. '
        'Restore the original retained campaign before opening it.')

    def _worker_environment(self):
        env=RficService._worker_environment(self)
        path=self.root/'native-worker.yaml'
        if path.is_symlink():raise ValueError('Physical RFIC worker configuration must be a regular file')
        if not path.exists():return env
        if not path.is_file():raise ValueError('Physical RFIC worker configuration must be a regular file')
        value=yaml_io.read_yaml(path,max_bytes=16*1024)
        if (not isinstance(value,dict) or set(value)!={'schema','mode','campaign_root'}
                or value['schema']!='metaclaw.rfic-inverse-worker/1' or value['mode']!='retained_read_only'):
            raise ValueError('Invalid physical RFIC retained-campaign configuration')
        raw=value['campaign_root']
        if (not isinstance(raw,str) or not raw or not Path(raw).is_absolute()
                or Path(raw).is_symlink() or not Path(raw).is_dir()):
            raise ValueError('Physical RFIC campaign_root must be an existing absolute non-link directory')
        env['METACLAW_RFIC_INVERSE_CAMPAIGN_ROOT']=str(Path(raw).resolve())
        return env

    def __init__(self,root,*,admission_guard=nullcontext):
        self._campaign_descriptions={}
        self.catalog=Path(root).resolve()/'catalog'
        self.catalog.mkdir(parents=True,exist_ok=True)
        super().__init__(root,admission_guard=admission_guard)

    @staticmethod
    def _binding(job):return job['campaign_id']

    @staticmethod
    def _public(job):
        status={'success':job.get('result_status','completed_infeasible'),
                'error':'interrupted' if job.get('phase')=='Interrupted' else 'numerical_failure'}.get(job['status'],job['status'])
        return dict(schema='metahz.rfic-inverse-job/1',run_id=job['id'],campaign_id=job['campaign_id'],
            status=status,phase=job.get('phase','queued'),created_at=job['created_at'],updated_at=job['updated_at'],
            error=job.get('error'),rounds_completed=job.get('rounds_completed',0),evaluations_completed=job.get('evaluations_completed',0))

    def _finalize_manifest(self,job):
        if job['status'] not in TERMINAL:return
        admitted=False
        if job['status']=='success':
            try:
                result=self._read_result(job['id'],job['campaign_id'])
            except (OSError,ValueError,KeyError,RuntimeError):
                # A retained campaign can move after the calculation. Keep its
                # original durable job intact, but do not admit stale results
                # or prevent unrelated inverse routes from starting.
                job={**job,'result_status':'unverifiable','phase':'unverifiable',
                     'error':self.UNVERIFIABLE_RESULT}
            else:
                job.update(result_status=result['status'],phase='completed',rounds_completed=result['live_ADO_rounds'],evaluations_completed=len(result['candidates']))
                admitted=True
        directory=self.root/job['id'];directory.mkdir(exist_ok=True)
        if directory.is_symlink() or directory.resolve().parent!=self.root:raise ValueError('Invalid inverse run directory')
        path=directory/'run.yaml'
        yaml_io.write_yaml(path,{**self._public(job),'admission':'Validated campaign result' if admitted else 'No completed result admitted'},overwrite=path.exists())

    def _reported_job(self,job):
        if job['status']!='success':return self._public(job)
        try:
            result=self._read_result(job['id'],job['campaign_id'])
        except (OSError,ValueError,KeyError,RuntimeError):
            return self._public({**job,'result_status':'unverifiable',
                'phase':'unverifiable','error':self.UNVERIFIABLE_RESULT})
        return self._public({**job,'result_status':result['status'],
            'phase':'completed','rounds_completed':result['live_ADO_rounds'],
            'evaluations_completed':len(result['candidates'])})

    def list(self,owner):
        return {'jobs':[self._reported_job(stored.job) for stored in reversed(self.store.recover())
                        if stored.owner_id==owner][:100]}

    def campaign(self,value=None,campaign_id=None,*,fresh=False):
        specification=None
        if value is not None:
            closed(value,('schema','specification'),'Resolve campaign')
            if value['schema']!='metahz.rfic-inverse-resolve/1':raise ValueError('Unsupported campaign resolve schema')
            specification=validate_specification(value['specification'])
        if campaign_id is not None:identifier(campaign_id)
        # Campaign description can launch a slow worker; job leases and status
        # must keep using the independent service lock.
        with self._description_lock:
            pointer=self.catalog/'current.yaml'
            config=self.root/'native-worker.yaml'
            configured=self._worker_environment().get('METACLAW_RFIC_INVERSE_CAMPAIGN_ROOT')
            if configured and campaign_id is not None:
                self._campaign_root(campaign_id)
            key=(campaign_id,pointer.stat().st_mtime_ns if pointer.exists() else 0,
                 config.stat().st_mtime_ns if config.exists() else 0)
            cached=self._campaign_descriptions.get(key)
            if value is None and not fresh and cached and time.monotonic()-cached[0]<10:return cached[1]
            result=self._describe_worker(dict(catalog_root=str(self.catalog),specification=specification,campaign_id=campaign_id))
            if value is not None:self._campaign_descriptions.clear()
            if len(self._campaign_descriptions)>8:self._campaign_descriptions.clear()
            self._campaign_descriptions[key]=(time.monotonic(),result)
            return result

    def readiness(self):
        try:return self.campaign()['readiness']
        except (OSError,ValueError,RuntimeError,ImportError) as exc:
            return dict(schema=READINESS_SCHEMA,ready=False,campaign_id=None,
                capabilities={k:dict(ready=False,detail=str(exc)) for k in CAPABILITIES},blockers=[str(exc)])

    def _campaign_root(self,campaign_id):
        identifier(campaign_id)
        configured=self._worker_environment().get('METACLAW_RFIC_INVERSE_CAMPAIGN_ROOT')
        if configured:
            root=Path(configured)
            path=root/'campaign.yaml'
            if path.is_symlink() or not path.is_file():raise ValueError('Retained physical campaign is unavailable')
            campaign=validate_campaign(yaml_io.read_yaml(path,max_bytes=2*1024*1024))
            if campaign['id']!=campaign_id:raise RficNotFoundError('Unknown retained physical campaign')
            return root,campaign
        pointer=self.catalog/(campaign_id+'.yaml')
        if pointer.is_symlink() or not pointer.is_file():raise RficNotFoundError('Unknown campaign')
        root=Path(yaml_io.read_yaml(pointer)['root']).resolve()
        if not root.is_dir():raise ValueError('Campaign directory unavailable')
        campaign=validate_campaign(yaml_io.read_yaml(root/'campaign.yaml',max_bytes=2*1024*1024))
        if campaign['id']!=campaign_id:raise ValueError('Campaign identity differs from catalog')
        return root,campaign

    def submit(self,value,owner):
        closed(value,('schema','campaign_id'),'Inverse submission')
        if value['schema']!='metahz.rfic-inverse-submit/1':raise ValueError('Unsupported inverse submission')
        reference=self.campaign(campaign_id=value['campaign_id'],fresh=True)
        if not reference['readiness']['ready']:raise RuntimeError('; '.join(reference['readiness']['blockers']))
        root,campaign=self._campaign_root(value['campaign_id'])
        with self.admission_guard(),self.lock:
            if self.active:raise RuntimeError('An RFIC inverse campaign is active')
            run_id=uuid.uuid4().hex[:12];directory=self.root/run_id;directory.mkdir()
            stamp=utc_now()
            yaml_io.write_yaml(directory/'request.yaml',dict(run_id=run_id,campaign=campaign,campaign_root=str(root)),max_bytes=2*1024*1024)
            yaml_io.write_yaml(directory/'input.yaml',campaign,max_bytes=2*1024*1024)
            job=dict(id=run_id,campaign_id=campaign['id'],status='queued',phase='queued',created_at=stamp,updated_at=stamp)
            self.store.create(job,owner);self.store.allocate_queue_sequence(run_id,owner,max_pending=1)
            self.active.add(run_id)
            threading.Thread(target=self._run,args=(run_id,owner),name='rfic-inverse-'+run_id,daemon=True).start()
            return self._public(job)

    def _read_result(self,run_id,campaign_id):
        request=yaml_io.read_yaml(self._bounded(run_id,'request.yaml',2*1024*1024),max_bytes=2*1024*1024)
        campaign=validate_campaign(yaml_io.read_yaml(self._bounded(run_id,'input.yaml',2*1024*1024),max_bytes=2*1024*1024))
        result=yaml_io.read_yaml(self._bounded(run_id,'result.yaml',24*1024*1024),max_bytes=24*1024*1024)
        if (request['run_id']!=run_id or request['campaign']!=campaign or campaign['id']!=campaign_id
                or result.get('run_id')!=run_id or result.get('campaign_id')!=campaign_id
                or result.get('campaign')!=campaign or result.get('schema')!=RESULT_SCHEMA
                or result.get('status') not in {'completed_feasible','completed_infeasible'}):
            raise ValueError('Inverse result has no immutable completed campaign binding')
        root,current=self._campaign_root(campaign_id)
        if current!=campaign or root!=Path(request['campaign_root']).resolve():raise ValueError('Current campaign source differs from submitted input')
        for entry in [result.get('baseline'),result.get('selected')]:
            if entry is None or entry.get('specification')!=campaign['specification']:
                raise ValueError('Completed campaign requires bound baseline and selected results')
            self._evaluation_file(root,entry)
        return result

    def _evaluation_file(self,root,entry):
        path=Path(entry.get('artifacts',{}).get('evaluation',''))
        if (not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(root)
                or path.stat().st_size>16*1024*1024):raise ValueError('Invalid evaluation artifact')
        value=yaml_io.read_yaml(path,max_bytes=16*1024*1024)
        for key in ('id','candidate_id','parameters','physics_revision','partition_revision','specification','metrics','engine_identities'):
            if entry.get(key)!=value.get(key):raise ValueError('Evaluation artifact identity or numerical result differs')
        return value

    def status(self,run_id,owner):
        stored=self._owned(run_id,owner);job=dict(stored.job)
        if job['status']=='success':return self._reported_job(job)
        try:retained=bool(self._worker_environment().get('METACLAW_RFIC_INVERSE_CAMPAIGN_ROOT'))
        except (OSError,ValueError):retained=True
        if not retained:
            try:
                root,_=self._campaign_root(job['campaign_id'])
                state=ArtifactStore(root).get(job['campaign_id'])
                job.update(rounds_completed=state['live_feedback_rounds'],evaluations_completed=len(state['evaluations']),phase=state['phase'])
            except KeyError:pass
        return self._public(job)

    def result(self,run_id,owner):
        stored=self._owned(run_id,owner)
        if stored.job['status']=='success':
            try:return self._read_result(run_id,stored.job['campaign_id'])
            except (OSError,ValueError,KeyError,RuntimeError) as exc:
                raise RuntimeError(self.UNVERIFIABLE_RESULT) from exc
        if self._worker_environment().get('METACLAW_RFIC_INVERSE_CAMPAIGN_ROOT'):
            raise RuntimeError('No admitted result exists for this runtime job. Retained physical history is available in the campaign view.')
        try:root,campaign=self._campaign_root(stored.job['campaign_id'])
        except KeyError:raise RuntimeError('This campaign has no recorded native evaluations yet') from None
        try:state=ArtifactStore(root).get(campaign['id'])
        except KeyError:raise RuntimeError('This campaign has no recorded native evaluations yet') from None
        request=yaml_io.read_yaml(self._bounded(run_id,'request.yaml',2*1024*1024),max_bytes=2*1024*1024)
        if state['campaign']!=campaign or request['campaign']!=campaign:raise ValueError('Partial result campaign binding differs')
        result=project_result(state,CampaignLedger(root),root,run_id)
        if stored.job['status'] in {'error','cancelled'}:result['status']=self._public(stored.job)['status']
        elif result['status'] in {'completed_feasible','completed_infeasible'}:result['status']='running'
        return result

    def evaluation(self,run_id,evaluation_id,owner):
        identifier(evaluation_id)
        result=self.result(run_id,owner)
        entry=next((e for e in result['candidates']+[result['baseline'],result['selected']] if e and e['id']==evaluation_id),None)
        if entry is None:raise RficNotFoundError('Unknown evaluation')
        root,_=self._campaign_root(result['campaign_id'])
        return self._evaluation_file(root,entry)

    def artifact(self,run_id,name,owner):
        stored=self._owned(run_id,owner)
        if name not in {'input.yaml','run.yaml','worker.log','result.yaml'}:raise RficNotFoundError('Unknown campaign artifact')
        if name=='result.yaml':
            if stored.job['status']!='success':raise RuntimeError('This run has no admitted result artifact; campaign history is separate')
            self.result(run_id,owner)
        return self._bounded(run_id,name,24*1024*1024)

    def resume(self,run_id,owner):
        stored=self._owned(run_id,owner)
        if stored.job['status'] not in {'error','cancelled'}:raise RuntimeError('Only interrupted or cancelled jobs can resume')
        if self._worker_environment().get('METACLAW_RFIC_INVERSE_CAMPAIGN_ROOT'):
            raise RuntimeError('The configured physical campaign is read-only; qualified native execution is required before resuming.')
        # Headless reconciliation validates uncertain native work before replay.
        from metaclaw_core.ado.persistence import ArtifactStore
        root,_=self._campaign_root(stored.job['campaign_id'])
        state=ArtifactStore(root).get(stored.job['campaign_id'])
        if state.get('pending'):raise RuntimeError('Reconcile the retained uncertain operation with the headless resume command first')
        return self.submit(dict(schema='metahz.rfic-inverse-submit/1',campaign_id=stored.job['campaign_id']),owner)
