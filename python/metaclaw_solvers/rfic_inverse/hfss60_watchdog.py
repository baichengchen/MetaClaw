"""External sampled memory/deadline guard for one owned RFIC source-host tree.

This controls the existing cancellation/Windows Job cleanup, never arbitrary
processes. It is a sampled aggregate RSS ceiling, not an OS hard memory limit.
No native memory estimator or tetrahedron-based prediction is fabricated.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import shutil
import threading
import time

SCHEMA = 'metaclaw.rfic60-owned-memory-watchdog/1'
GIB = 1024**3


def validate_policy(policy):
    expected = {'schema':SCHEMA, 'maximum_owned_rss_bytes':200*GIB, 'sample_interval_seconds':1.,
                'minimum_available_memory_bytes':256*GIB, 'minimum_free_disk_bytes':16*GIB}
    modal = dict(expected, schema='metaclaw.rfic60-modal-owned-memory-watchdog/1',
                 maximum_owned_rss_bytes=32*GIB, minimum_available_memory_bytes=64*GIB)
    if not isinstance(policy,dict) or set(policy) != set(expected) or policy not in (expected, modal):
        raise ValueError('Explicit fixed RFIC sampled-memory watchdog policy required')
    if any(isinstance(v,bool) for v in policy.values()):
        raise ValueError('Watchdog policy cannot contain Boolean quantities')
    return dict(policy)


def default_policy():
    return validate_policy({'schema':SCHEMA,'maximum_owned_rss_bytes':200*GIB,'sample_interval_seconds':1.,
        'minimum_available_memory_bytes':256*GIB,'minimum_free_disk_bytes':16*GIB})


def sample_tree(root_pid, root_created, *, process_factory=None):
    import psutil
    factory = process_factory or psutil.Process
    root = factory(root_pid)
    if root.create_time() != root_created:
        raise RuntimeError('Owned watchdog controller identity changed')
    processes = [root]+root.children(recursive=True)
    rows=[];seen=set()
    for p in processes:
        try:
            identity=(p.pid,p.create_time())
            if identity in seen:continue
            seen.add(identity)
            rss=p.memory_info().rss
            if type(rss) is not int or rss<0:raise RuntimeError('Invalid owned RSS readback')
            rows.append({'pid':p.pid,'created_at_unix':identity[1],'rss_bytes':rss})
        except psutil.NoSuchProcess:
            continue
    return {'owned_processes':rows,'aggregate_rss_bytes':sum(r['rss_bytes'] for r in rows)}


def check_sample(sample, policy, *, now, deadline, native_estimate_bytes=None):
    validate_policy(policy)
    if now >= deadline:raise TimeoutError('RFIC aggregate deadline reached')
    if sample['aggregate_rss_bytes'] > policy['maximum_owned_rss_bytes']:
        raise MemoryError('RFIC sampled owned-process-tree '+str(policy['maximum_owned_rss_bytes']//GIB)+' GiB ceiling exceeded')
    if native_estimate_bytes is not None:
        if type(native_estimate_bytes) not in (int,float) or not math.isfinite(native_estimate_bytes) or native_estimate_bytes<0:
            raise ValueError('Native memory estimate is invalid')
        if native_estimate_bytes > policy['maximum_owned_rss_bytes']:
            raise MemoryError('Available native memory estimate exceeds owned memory ceiling')


def pre_analyze(policy, *, deadline, native_estimate_bytes=None):
    """Actual current runner/native descendant RSS; no estimator is implied."""
    import psutil
    p=psutil.Process(os.getpid());sample=sample_tree(p.pid,p.create_time())
    check_sample(sample,policy,now=datetime.now(timezone.utc),deadline=deadline,
                 native_estimate_bytes=native_estimate_bytes)
    return {'schema':SCHEMA,'stage':'pre_analyze','sample':sample,'deadline_utc':deadline.isoformat(),'maximum_owned_rss_bytes':policy['maximum_owned_rss_bytes'],
            'native_estimate_bytes':native_estimate_bytes,'native_estimate_available':native_estimate_bytes is not None,
            'os_hard_memory_limit_enforced':False}


class OwnedWatchdog:
    def __init__(self, run_root, policy, deadline):
        self.root=Path(run_root).resolve();self.directory=self.root.with_name(self.root.name+'-watchdog')
        self.policy=validate_policy(policy);self.deadline=deadline
        self.cancel=threading.Event();self.stop=threading.Event();self.failure=None
        self.peak=0;self.intervals=[];self.samples=0;self.thread=None;self.identities={}

    def is_set(self):return self.cancel.is_set()

    def __enter__(self):
        import psutil
        if self.root.exists():raise ValueError('Watchdog requires a new run root')
        if datetime.now(timezone.utc)>=self.deadline:raise TimeoutError('New RFIC watchdog allocation already expired')
        self.monotonic_deadline=time.monotonic()+(self.deadline-datetime.now(timezone.utc)).total_seconds()
        available=psutil.virtual_memory().available;free=shutil.disk_usage(self.root.parent).free
        if available<self.policy['minimum_available_memory_bytes'] or free<self.policy['minimum_free_disk_bytes']:
            raise MemoryError('Fresh RFIC host memory or disk preflight below admitted minimum')
        self.directory.mkdir(exist_ok=False)
        self.controller=psutil.Process(os.getpid());self.created=self.controller.create_time()
        self.receipt={'schema':SCHEMA,'policy':self.policy,'deadline_utc':self.deadline.isoformat(),
            'controller_pid':self.controller.pid,'controller_created_at_unix':self.created,
            'fresh_available_memory_bytes':available,'fresh_free_disk_bytes':free,
            'sampling_target_seconds':self.policy['sample_interval_seconds'],
            'os_hard_memory_limit_enforced':False,
            'os_hard_memory_limit_reason':'Supported owned Windows Job route enforces lifetime/termination, not an OS memory limit',
            'termination_route':'existing_source_host_cancellation_and_exact_owned_WindowsJob_release',
            'native_memory_estimate_assumed':False}
        (self.directory/'intent.json').write_text(json.dumps(self.receipt,indent=2)+'\n')
        self.thread=threading.Thread(target=self._watch,name='rfic60-owned-memory-watchdog',daemon=True);self.thread.start()
        return self

    def _watch(self):
        previous=None
        try:
            with (self.directory/'samples.jsonl').open('x') as out:
                while not self.stop.is_set():
                    began=time.monotonic()
                    if previous is not None:self.intervals.append(began-previous)
                    previous=began
                    sample=sample_tree(self.controller.pid,self.created)
                    now=datetime.now(timezone.utc)
                    for p in sample['owned_processes']:self.identities[(p['pid'],p['created_at_unix'])]=p
                    self.peak=max(self.peak,sample['aggregate_rss_bytes']);self.samples+=1
                    out.write(json.dumps({'observed_at_utc':now.isoformat(),**sample})+'\n');out.flush()
                    if time.monotonic() >= self.monotonic_deadline:
                        raise TimeoutError('RFIC aggregate monotonic deadline reached')
                    check_sample(sample,self.policy,now=now,deadline=self.deadline)
                    self.stop.wait(max(0.,self.policy['sample_interval_seconds']-(time.monotonic()-began)))
        except BaseException as exc:
            self.failure={'type':type(exc).__name__,'message':str(exc),'observed_at_utc':datetime.now(timezone.utc).isoformat()}
            # This marker prevents later source/native phases. The controller's
            # cancellation object stops a blocked call via its existing Job.
            try:
                if self.root.is_dir():
                    with (self.root/'CANCEL').open('x') as stream:stream.write(str(exc)+'\n')
            except OSError:
                pass  # Cancellation object remains the owned host's authority.
            finally:
                self.cancel.set()

    def __exit__(self,kind,value,tb):
        self.stop.set();self.thread.join(timeout=5)
        if self.thread.is_alive():raise RuntimeError('Owned resource sampler did not stop')
        result={**self.receipt,'completed_at_utc':datetime.now(timezone.utc).isoformat(),
            'sample_count':self.samples,'peak_sampled_owned_rss_bytes':self.peak,
            'observed_sampling_interval_min_seconds':min(self.intervals) if self.intervals else None,
            'observed_sampling_interval_max_seconds':max(self.intervals) if self.intervals else None,
            'owned_process_identities':list(self.identities.values()),'failure':self.failure,
            'cancellation_requested':self.cancel.is_set(),'sampler_stopped':True}
        (self.directory/'receipt.json').write_text(json.dumps(result,indent=2)+'\n')
        if self.failure and kind is None:raise RuntimeError(self.failure['message'])
