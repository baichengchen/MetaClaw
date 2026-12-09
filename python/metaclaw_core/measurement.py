"""Reusable process-tree and CUDA-driver measurement primitives."""
from __future__ import annotations
import ctypes
from ctypes import wintypes
import json
import math
import os
from pathlib import Path
import time


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary=path.with_name(path.name+f'.writing-{os.getpid()}')
    with temporary.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    # Publish only after the complete file is durable. The parent uses file
    # availability as its output boundary and must not observe a flushed file
    # before the worker's fsync finishes.
    os.replace(temporary,path)


class _Accounting(ctypes.Structure):
    _fields_ = [(name, ctypes.c_longlong) for name in
                ('user', 'kernel', 'period_user', 'period_kernel')] + [
                    (name, wintypes.DWORD) for name in
                    ('faults', 'total_processes', 'active_processes', 'terminated_processes')]


class _IoCounters(ctypes.Structure):
    _fields_=[(key,ctypes.c_ulonglong) for key in ('read_operations','write_operations','other_operations',
              'read_bytes','write_bytes','other_bytes')]


class _JobAccountingIo(ctypes.Structure):
    _fields_=[('accounting',_Accounting),('io',_IoCounters)]


def job_io(process):
    """Logical process-tree I/O including exited children, not disk hardware I/O."""
    if os.name!='nt' or not getattr(process,'_job',None):return None
    value,size=_JobAccountingIo(),wintypes.DWORD()
    if not process._api.QueryInformationJobObject(process._job,8,ctypes.byref(value),ctypes.sizeof(value),ctypes.byref(size)):
        return None
    return {**{key:getattr(value.io,key) for key,_ in _IoCounters._fields_},
        'scope':'Windows Job Object logical I/O; includes pipes/cache; not physical disk traffic or WSL native reads/writes'}


def job_cpu(process):
    """JOB_OBJECT_BASIC_ACCOUNTING_INFORMATION, 100 ns units, including exits."""
    if os.name != 'nt' or not getattr(process, '_job', None):
        return None
    value, size = _Accounting(), wintypes.DWORD()
    ok = process._api.QueryInformationJobObject(
        process._job, 1, ctypes.byref(value), ctypes.sizeof(value), ctypes.byref(size))
    if not ok:
        return None
    return {'cpu_seconds': (value.user + value.kernel) / 1e7,
            'user_seconds': value.user / 1e7, 'system_seconds': value.kernel / 1e7,
            'total_processes': value.total_processes}


def current_job_cpu():
    """Read the calling worker's immediate Job Object, including exited children.

    QueryInformationJobObject(NULL, ...) selects the current immediate job:
    https://learn.microsoft.com/en-us/windows/win32/api/jobapi2/nf-jobapi2-queryinformationjobobject
    """
    if os.name!='nt':return None
    api=ctypes.WinDLL('kernel32',use_last_error=True)
    query=api.QueryInformationJobObject
    query.argtypes=[wintypes.HANDLE,ctypes.c_int,ctypes.c_void_p,wintypes.DWORD,ctypes.POINTER(wintypes.DWORD)]
    query.restype=wintypes.BOOL
    value,size=_Accounting(),wintypes.DWORD()
    if not query(None,1,ctypes.byref(value),ctypes.sizeof(value),ctypes.byref(size)):return None
    return {'cpu_seconds':(value.user+value.kernel)/1e7,'user_seconds':value.user/1e7,
        'system_seconds':value.kernel/1e7,'total_processes':value.total_processes}


class Nvml:
    """Read driver counters without creating a CUDA context or importing Torch."""
    def __init__(self, device_index=0):
        self.error = None
        try:
            self.lib = ctypes.CDLL('nvml.dll' if os.name == 'nt' else 'libnvidia-ml.so.1')
            self.lib.nvmlInit_v2.restype = ctypes.c_int
            if self.lib.nvmlInit_v2():
                raise RuntimeError('NVML initialization failed')
            self.handle = ctypes.c_void_p()
            if self.lib.nvmlDeviceGetHandleByIndex_v2(device_index, ctypes.byref(self.handle)):
                raise RuntimeError('Requested NVML device unavailable')
        except Exception as exc:
            self.error = str(exc)

    def sample(self):
        if self.error:
            return {'unavailable': self.error}
        class Memory(ctypes.Structure):
            _fields_ = [(x, ctypes.c_ulonglong) for x in ('total', 'free', 'used')]
        class Utilization(ctypes.Structure):
            _fields_ = [('gpu', ctypes.c_uint), ('memory', ctypes.c_uint)]
        memory, utilization = Memory(), Utilization()
        clock = ctypes.c_uint()
        result = {}
        identifier=ctypes.create_string_buffer(128)
        if not self.lib.nvmlDeviceGetUUID(self.handle,identifier,len(identifier)):
            result['device_uuid']=identifier.value.decode('ascii')
        if not self.lib.nvmlDeviceGetMemoryInfo(self.handle, ctypes.byref(memory)):
            result.update(device_used_bytes=memory.used, device_free_bytes=memory.free,
                          device_total_bytes=memory.total)
        if not self.lib.nvmlDeviceGetUtilizationRates(self.handle, ctypes.byref(utilization)):
            result.update(gpu_utilization_percent=utilization.gpu,
                          memory_utilization_percent=utilization.memory)
        if not self.lib.nvmlDeviceGetClockInfo(self.handle, 0, ctypes.byref(clock)):
            result['graphics_clock_mhz'] = clock.value
        return result


class ProcessTreeSampler:
    """Optional bounded census cache; RSS/CPU are always read afresh.

    Windows num_threads() enumerates expensive system information. Its sparse
    observations are explicitly aged, never represented as fresh thread counts.
    Tree discovery can miss children born and exited between discoveries.
    """
    def __init__(self, *, thread_interval_s=5., discovery_interval_s=.5):
        if (type(thread_interval_s) not in (int,float) or type(discovery_interval_s) not in (int,float)
                or not math.isfinite(thread_interval_s) or not math.isfinite(discovery_interval_s)
                or thread_interval_s <= 0 or discovery_interval_s < 0):
            raise ValueError('Invalid census intervals')
        self.thread_interval_s=thread_interval_s
        self.discovery_interval_s=discovery_interval_s
        self.root_identity=None;self.discovered_at=None;self.identities=[];self.threads={}

    def tree(self, process, now):
        import psutil

        root=psutil.Process(process.pid);identity=(root.pid,root.create_time())
        if self.root_identity is None:self.root_identity=identity
        elif identity!=self.root_identity:raise psutil.NoSuchProcess(root.pid,'Owned process identity changed')
        refreshed=self.discovered_at is None or now-self.discovered_at>=self.discovery_interval_s
        if refreshed:
            identities=[identity]
            for item in root.children(recursive=True):
                try:identities.append((item.pid,item.create_time()))
                except psutil.Error:continue
            self.identities=identities;self.discovered_at=now
        live=[];identities=[]
        for pid,born in self.identities:
            try:
                # A fresh Process avoids psutil's cached creation time when a PID
                # has exited and been reused since discovery.
                item=psutil.Process(pid)
                if item.create_time()!=born:continue
                live.append(item);identities.append((pid,born))
            except psutil.Error:continue
        self.identities=identities
        self.threads={key:value for key,value in self.threads.items() if key in identities}
        return live,dict(tree_discovered_monotonic_s=self.discovered_at,
                         tree_discovery_age_s=max(0.,now-self.discovered_at),
                         tree_discovery_refreshed=refreshed)

    def thread_observation(self,item,born,now):
        import psutil

        key=(item.pid,born);prior=self.threads.get(key)
        refreshed=prior is None or now-prior[0]>=self.thread_interval_s
        if refreshed:
            try:value=item.num_threads();error=None
            except psutil.Error as exc:value=None;error=type(exc).__name__
            prior=(now,value,error);self.threads[key]=prior
        return dict(threads=prior[1],threads_observed_monotonic_s=prior[0],
                    threads_observation_age_s=max(0.,now-prior[0]),
                    threads_refreshed=refreshed,threads_unavailable=prior[2])


def sample_tree(process, driver, unique=False, *, census=None):
    rows = []
    census_info={};now=time.perf_counter()
    import psutil

    try:
        if census is not None:tree,census_info=census.tree(process,now)
        else:
            root = psutil.Process(process.pid)
            tree = [root] + root.children(recursive=True)
    except psutil.Error:
        tree = []
    for item in tree:
        try:
            with item.oneshot():
                info = item.memory_info()
                rss_observed=time.perf_counter()
                cpu = item.cpu_times()
                uss = getattr(item.memory_full_info(), 'uss', None) if unique else None
                born=item.create_time()
                if census is not None:threads=census.thread_observation(item,born,time.perf_counter())
                else:
                    observed=time.perf_counter()
                    try:value=item.num_threads();error=None
                    except psutil.Error as exc:value=None;error=type(exc).__name__
                    threads=dict(threads=value,threads_observed_monotonic_s=observed,
                                 threads_observation_age_s=0.,threads_refreshed=True,threads_unavailable=error)
                rows.append({'pid': item.pid, 'created_at_seconds':born,'name':item.name(),'rss_bytes': info.rss, 'uss_bytes': uss,
                    'rss_observed_monotonic_s':rss_observed,
                    'private_commit_bytes': getattr(info, 'private', None),
                    'peak_working_set_bytes': getattr(info, 'peak_wset', None),
                    'cpu_seconds': cpu.user + cpu.system, **threads})
        except psutil.Error:
            continue
    return {'t': time.perf_counter(), 'sample_started_monotonic_s':now,
            'utc_unix_ns': time.time_ns(), 'processes': rows,
            'rss_bytes': sum(r['rss_bytes'] for r in rows),
            'private_commit_bytes': sum(r['private_commit_bytes'] for r in rows)
                if rows and all(r['private_commit_bytes'] is not None for r in rows) else None,
            'uss_bytes': sum(r['uss_bytes'] for r in rows) if rows and all(r['uss_bytes'] is not None for r in rows) else None,
            'job_cpu': job_cpu(process), **census_info, **driver.sample()}


def phase_at(events, t):
    phase, evaluation = 'startup', None
    for event in events:
        if event['t'] > t:
            break
        phase = event['phase']
        evaluation = event.get('evaluation')
    return phase, evaluation


def summarize_samples(samples, *, start=None, end=None, baseline=None):
    """Single-pass reduction also accepts long streamed resource timelines."""
    count=uss_count=0;peak=device=private=uss=None;cpu_first=cpu_last=None
    previous=gap=None;threads=None;high_water={};identity_high_water={};missing_threads=0;cached_threads=0;thread_age=None
    for row in samples:
        if start is not None and row['t']<start:continue
        if end is not None and row['t']>end:continue
        baseline=baseline or row;count+=1
        peak=max(peak or 0,row['rss_bytes'])
        for key in ('device_used_bytes','private_commit_bytes','uss_bytes'):
            value=row.get(key)
            if value is None:continue
            if key=='device_used_bytes':device=max(device or 0,value)
            elif key=='private_commit_bytes':private=max(private or 0,value)
            else:uss=max(uss or 0,value);uss_count+=1
        if row.get('job_cpu'):
            cpu_last=row['job_cpu']['cpu_seconds']
            if cpu_first is None:cpu_first=cpu_last
        processes=row.get('processes',[])
        known=[p['threads'] for p in processes if type(p.get('threads')) is int]
        missing_threads+=sum(p.get('threads') is None for p in processes)
        cached_threads+=sum(p.get('threads_refreshed') is False for p in processes)
        if known:threads=max(threads or 0,sum(known))
        for p in processes:
            age=p.get('threads_observation_age_s')
            if age is not None:thread_age=max(thread_age or 0,age)
        for process in row.get('processes',[]):
            value=process.get('peak_working_set_bytes')
            if value is not None:
                high_water[str(process['pid'])]=max(high_water.get(str(process['pid']),0),value)
                key=(process['pid'],process.get('created_at_seconds'))
                identity_high_water[key]=max(identity_high_water.get(key,0),value)
        if previous is not None:gap=max(gap or 0,row['t']-previous)
        previous=row['t']
    if not count:return {'sample_count':0,'peak_rss_bytes':None,'peak_device_used_bytes':None}
    return {'sample_count': count, 'peak_rss_bytes': peak,
        'baseline_rss_bytes': baseline.get('rss_bytes', 0),
        'rss_increment_bytes': peak-baseline.get('rss_bytes', 0),
        'peak_private_commit_bytes': private,
        'peak_uss_bytes': uss, 'uss_sample_count':uss_count,
        'private_commit_is_not_physical_ram': True,
        'peak_device_used_bytes': device,
        'baseline_device_used_bytes': baseline.get('device_used_bytes'),
        'device_increment_bytes': device-baseline['device_used_bytes']
            if device is not None and baseline.get('device_used_bytes') is not None else None,
        'sampled_cpu_seconds_delta': cpu_last-cpu_first if cpu_first is not None and count>1 else None,
        'maximum_observed_threads': threads,'process_peak_working_sets_bytes':high_water,
        'process_peak_working_sets_by_identity':[dict(pid=pid,created_at_seconds=born,peak_working_set_bytes=value,
            creation_identity_available=born is not None) for (pid,born),value in identity_high_water.items()],
        'process_high_water_coverage':'creation-bound roster is authoritative where identity is available; legacy PID-keyed map may merge reused PIDs; neither is a concurrent sum',
        'thread_count_missing_process_samples':missing_threads,'thread_count_cached_process_samples':cached_threads,
        'thread_count_max_observation_age_s':thread_age,
        'thread_count_coverage':'maximum sum of available sparse process observations; not a simultaneous thread census; missing counts excluded',
        'observed_interval_max_s':gap}


def read_samples(path):
    with Path(path).open(encoding='utf-8') as stream:
        for line in stream:
            if line.strip():yield json.loads(line)

