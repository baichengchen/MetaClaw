"""Bounded action-only rendezvous for one predeclared prepared evaluation.

The immutable request owns the model and numerical settings. Messages select
only the sole declared operation; they can neither inject geometry nor change
solver settings. This local filesystem protocol does not synchronize clocks
or establish numerical validity. The parent measures its own delivery clock.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import time
import uuid

SCHEMA='metaclaw.antenna-iteration-channel/1'
MAX_MESSAGE_BYTES=1024*1024


def validate(spec, *, scenario=None, directory=None):
    if not isinstance(spec,dict) or set(spec)!={'schema','directory','token','scenario','timeout_seconds'}:
        raise ValueError('Exact source-bound iteration-channel fields required')
    if spec['schema']!=SCHEMA or spec['scenario'] not in ('resident_fresh','changed_geometry'):
        raise ValueError('Unsupported prepared evaluation scenario')
    if scenario is not None and spec['scenario']!=scenario:raise ValueError('Prepared scenario differs')
    if not isinstance(spec['directory'],str) or not Path(spec['directory']).is_absolute():
        raise ValueError('Iteration channel requires an absolute owned directory')
    if directory is not None and Path(spec['directory']).resolve()!=Path(directory).resolve():
        raise ValueError('Iteration channel escaped the owned export directory')
    if not isinstance(spec['token'],str) or str(uuid.UUID(spec['token']))!=spec['token']:
        raise ValueError('Canonical source-bound iteration token required')
    seconds=spec['timeout_seconds']
    if type(seconds) not in (int,float) or not math.isfinite(seconds) or not 1<=seconds<=86400:
        raise ValueError('Iteration wait budget must be between1 and86400 seconds')
    return dict(spec)


def read(path):
    path=Path(path)
    if not path.is_file() or not 0<path.stat().st_size<=MAX_MESSAGE_BYTES:
        raise ValueError('Missing or oversized iteration message')
    def unique(rows):
        result={}
        for key,value in rows:
            if key in result:raise ValueError('Repeated iteration message key')
            result[key]=value
        return result
    value=json.loads(path.read_text(encoding='utf-8'),object_pairs_hook=unique,
        parse_constant=lambda _:(_ for _ in ()).throw(ValueError('Nonfinite message value')))
    if not isinstance(value,dict):raise ValueError('Iteration message must be an object')
    return value


def write_once(path,value):
    """Publish durable bytes atomically without replacing any prior message."""
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    payload=(json.dumps(value,allow_nan=False,sort_keys=True)+'\n').encode('utf-8')
    if len(payload)>MAX_MESSAGE_BYTES:raise ValueError('Iteration message too large')
    staging=path.with_name('.'+path.name+'.'+str(uuid.uuid4())+'.tmp')
    try:
        with staging.open('xb') as stream:stream.write(payload);stream.flush();os.fsync(stream.fileno())
        os.link(staging,path) # Atomic create, and fails if the destination exists.
    finally:
        if staging.exists():staging.unlink()


def identity(spec):
    return dict(schema=SCHEMA,token=spec['token'],scenario=spec['scenario'],index=1)


def wait(path,spec,*,alive=None,cancelled=None):
    deadline=time.monotonic()+spec['timeout_seconds'];path=Path(path)
    if cancelled is not None and cancelled():raise InterruptedError('Prepared evaluation cancelled')
    if (path.parent/'cancel.request').exists():raise InterruptedError('Prepared evaluation cancelled')
    while not path.exists():
        if cancelled is not None and cancelled():raise InterruptedError('Prepared evaluation cancelled')
        if (path.parent/'cancel.request').exists():raise InterruptedError('Prepared evaluation cancelled')
        if alive is not None and not alive():raise RuntimeError('Prepared evaluator exited before its message')
        if time.monotonic()>=deadline:raise TimeoutError('Prepared evaluation message timeout: '+path.name)
        time.sleep(.02)
    value=read(path)
    if any(value.get(k)!=v for k,v in identity(spec).items()):raise ValueError('Iteration message ownership/scenario differs')
    return value


class Worker:
    """The worker retains resources only while the parent owns this block."""
    def __init__(self,spec,*,export_root,prepared_parent,actual_owner):
        self.spec=validate(spec);self.root=Path(spec['directory']).resolve()
        self.export_root=Path(export_root).resolve();self.files=[]
        if not self.root.is_relative_to(self.export_root):raise ValueError('Channel is outside owned exports')
        self.root.mkdir(parents=True,exist_ok=False)
        if not isinstance(actual_owner,dict) or not actual_owner:raise ValueError('Actual prepared process owner required')
        self._write('ready.json',dict(status='ready',prepared_parent=prepared_parent,actual_owner=actual_owner))

    def _write(self,name,values):
        path=self.root/name;write_once(path,dict(identity(self.spec),**values));self.files.append(str(path))

    def dispatch(self):
        command=wait(self.root/'dispatch.json',self.spec)
        if command!=dict(identity(self.spec),operation='evaluate'):
            raise ValueError('Prepared dispatch cannot override the frozen operation')
        self.files.append(str(self.root/'dispatch.json'))

    def finish(self,record,result_path,files):
        result_path=Path(result_path).resolve();paths=[Path(p).resolve() for p in files]
        if result_path not in paths:paths.append(result_path)
        paths=list(dict.fromkeys(paths))
        if (not paths or len(paths)>4096 or any(not p.is_relative_to(self.export_root) or not p.is_file() for p in paths)):
            raise ValueError('Prepared outputs missing or outside the owned export root')
        if record.get('status') not in ('completed','failed'):raise ValueError('Prepared result has no terminal status')
        self._write('complete.json',dict(status=record['status'],result_path=str(result_path),
            files=[dict(path=str(p),bytes=p.stat().st_size) for p in paths]))
        if record['status']=='completed':
            ack=wait(self.root/'ack.json',self.spec)
            if ack!=dict(identity(self.spec),operation='delivered'):
                raise ValueError('Prepared acknowledgement differs')
            self.files.append(str(self.root/'ack.json'))


def cancel(spec):
    """Signal only this explicit owned channel; no process termination."""
    root=Path(validate(spec)['directory']);root.mkdir(parents=True,exist_ok=True)
    path=root/'cancel.request'
    if not path.exists():write_once(path,dict(identity(spec),operation='cancel'))
