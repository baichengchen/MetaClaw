"""Paired workspace job owner for compact whole-device queries.

The injected adapter owns code, devices and model paths. HTTP supplies only a
family ID, physical width and a frozen frequency grid. No field reconstruction.
"""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
import re
import threading
import uuid

from metaclaw_core import yaml_io
from metaclaw_core.whole_device_contract import validate_query as validate_harmonic_query, validate_result as validate_harmonic_result
from metaclaw_core.finite_window_contract import QUERY_SCHEMA as WINDOW_QUERY_SCHEMA,REDUCTION_IMPLEMENTATIONS
from metaclaw_core.finite_window_contract import validate_query as validate_window_query, validate_result as validate_window_result

ID=re.compile(r'[a-f0-9]{32}\Z')
TERMINAL={'succeeded','failed','cancelled','interrupted'}


def _public_finite(value):
    """Keep full private receipts on disk; expose path-free finite-window data."""
    private={'artifacts','worker_log','python','worker_module','implementation_sources',
        'reference_case','native_case','case','path','paths','directory','executable'}
    if isinstance(value,dict):
        return {key:_public_finite(item) for key,item in value.items()
            if key not in private and not key.endswith(('_path','_paths','_directory','_directories'))}
    if isinstance(value,list):return [_public_finite(item) for item in value]
    if isinstance(value,str):
        if value.startswith(('/','\\\\')):return '<private runtime path>'
        # OSError repr embeds a quoted path after its message, not at the start.
        # Keep the diagnostic prefix public and the complete error only on disk.
        value=re.sub(r'(?<![A-Za-z0-9])(?:[A-Za-z]:[\\/]|\\\\)[^\'"\r\n]*','<private runtime path>',value)
        value=re.sub(r'''(['"])/[^'"\r\n]+\1''',lambda match:match.group(1)+'<private runtime path>'+match.group(1),value)
        return value
    return deepcopy(value)


def validate_query(value):
    return validate_window_query(value) if isinstance(value,dict) and value.get('schema')==WINDOW_QUERY_SCHEMA else validate_harmonic_query(value)


def validate_result(query,result):
    return validate_window_result(query,result) if query.get('schema')==WINDOW_QUERY_SCHEMA else validate_harmonic_result(query,result)


def allowed_path(parts,method):
    if parts==['families']:return method=='GET'
    if parts==['evaluations']:return method=='POST'
    if parts==['jobs']:return method=='GET'
    return bool(len(parts) in (2,3) and parts[0]=='jobs' and ID.fullmatch(parts[1]) and
        (len(parts)==2 and method=='GET' or len(parts)==3 and parts[2]=='cancel' and method=='POST'))


class ReducedWorkspace:
    def __init__(self,root,adapter):
        self.root=Path(root);self.root.mkdir(parents=True,exist_ok=True)
        self.adapter=adapter;self.lock=threading.RLock();self.rows={};self.events={};self.shutting_down=False
        for path in self.root.glob('*/job.yaml'):
            try:
                row=yaml_io.read_yaml(path,max_bytes=16*2**20)
                if not isinstance(row,dict) or not ID.fullmatch(row.get('id','')):continue
                if row.get('status') not in TERMINAL:
                    row.update(status='interrupted',error='Runtime restarted; no spectrum was replayed as a fresh solve')
                self.rows[row['id']]=row
            except (ValueError,OSError):continue

    def active(self):
        with self.lock:return any(row['status'] not in TERMINAL for row in self.rows.values())

    def close(self):
        with self.lock:
            if self.active():raise RuntimeError('Whole-device response job is active')
            self.shutting_down=True
            child=getattr(self.adapter,'_reduced_adapter',None)
            close=getattr(self.adapter,'close_reduced_adapters',None)
            if callable(close):close()
            elif child is not None:child.close()

    def _save(self,row):
        folder=self.root/row['id'];folder.mkdir(exist_ok=True)
        yaml_io.write_yaml(folder/'job.yaml',row,overwrite=True,max_bytes=16*2**20)

    def start(self,body):
        if not isinstance(body,dict) or set(body)!={'query','settings'}:
            raise ValueError('Supply only query and bounded settings; model paths/devices are configured locally')
        query=validate_query(body['query']);settings=body['settings']
        allowed={'seconds','host_memory_bytes','device_memory_bytes','storage_bytes'}
        finite_window=query['schema']==WINDOW_QUERY_SCHEMA
        if finite_window:allowed.update(('harp_mode','reduction_implementation'))
        if not isinstance(settings,dict) or set(settings)-allowed:raise ValueError('Unknown reduced execution setting')
        requested_mode=settings.get('harp_mode','reduced') if finite_window else None
        if finite_window and requested_mode not in ('direct','hybrid','reduced','adaptive'):
            raise ValueError('Finite-window requests use direct, hybrid, reduced or adaptive')
        implementation=settings.get('reduction_implementation',getattr(self.adapter,'config',{}).get('reduction_implementation','auto')) if finite_window else None
        if finite_window and implementation not in REDUCTION_IMPLEMENTATIONS:raise ValueError('Unsupported reduction implementation')
        from simulation.antenna_workspace import _settings
        checked=_settings({k:v for k,v in settings.items() if k not in ('harp_mode','reduction_implementation')},'harp_v1')
        settings={k:v for k,v in checked.items() if k in allowed}
        if finite_window:settings.update(harp_mode=requested_mode,reduction_implementation=implementation)
        if not callable(getattr(self.adapter,'reduced_evaluate',None)):
            raise ValueError('Configured HARP adapter has no whole-device route')
        with self.lock:
            if self.shutting_down or self.active():raise ValueError('A whole-device job is active or runtime is shutting down')
            ident=uuid.uuid4().hex;cancel=threading.Event()
            row=dict(id=ident,status='queued',query=query,settings=settings,result=None,error=None,
                progress={'stage':'queued'},created_at=datetime.now(timezone.utc).isoformat(timespec='milliseconds'))
            self.rows[ident]=row;self.events[ident]=cancel;self._save(row)
            threading.Thread(target=self._run,args=(ident,cancel),daemon=True,name='harp-reduced-'+ident[:8]).start()
            return deepcopy(row)

    def _run(self,ident,cancel):
        row=self.rows[ident]
        def emit(event):
            with self.lock:row['progress']=deepcopy(event);self._save(row)
        try:
            with self.lock:row['status']='running';self._save(row)
            result=self.adapter.reduced_evaluate(row['query'],row['settings'],self.root/ident/'evaluation',emit,cancel)
            result=validate_result(row['query'],result)
            if row['query']['schema']==WINDOW_QUERY_SCHEMA and result['actual_mode']!=row['settings']['harp_mode']:
                raise ValueError('Finite-window result does not match the stored logical mode')
            with self.lock:
                if cancel.is_set():raise InterruptedError('Cancelled before publication')
                row.update(status='succeeded',result=result,progress={'stage':'completed'})
        except Exception as exc:
            with self.lock:row.update(status='cancelled' if cancel.is_set() or isinstance(exc,InterruptedError) else 'failed',error=str(exc))
        finally:
            with self.lock:self._save(row);self.events.pop(ident,None)

    def dispatch(self,parts,method,body=None):
        if not allowed_path(parts,method):raise KeyError('Unknown whole-device route')
        if parts==['families']:
            function=getattr(self.adapter,'reduced_families',None)
            if not callable(function):return {'schema':'metaclaw.harp-whole-device-families/1','families':[]}
            catalog=function()
            catalog=deepcopy(catalog)
            catalog['families']=[_public_finite(row) if row.get('query_schema')==WINDOW_QUERY_SCHEMA else row
                for row in catalog.get('families',[])]
            return catalog
        if parts==['evaluations']:return self.start(body)
        with self.lock:
            if parts==['jobs']:return {'jobs':[_public_finite({key:deepcopy(row.get(key)) for key in ('id','status','query','settings','created_at','error')})
                if row['query'].get('schema')==WINDOW_QUERY_SCHEMA else {key:deepcopy(row.get(key)) for key in ('id','status','query','settings','created_at','error')}
                for row in list(self.rows.values())[-50:]]}
            if parts[1] not in self.rows:raise KeyError('Whole-device job not found')
            row=self.rows[parts[1]]
            if len(parts)==3:
                if body!={}:raise ValueError('Cancel accepts only an empty object')
                event=self.events.get(parts[1])
                if event:event.set();row['progress']={'stage':'cancelling'}
            return _public_finite(row) if row['query'].get('schema')==WINDOW_QUERY_SCHEMA else deepcopy(row)
