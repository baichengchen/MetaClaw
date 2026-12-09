"""Loopback job service; native imports and work stay in its isolated child."""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
import uuid
from metaclaw_core.yaml_io import loads
from .house_scene import SOURCE_FORMAT
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from .scene import DEFAULT_BASELINE_MODEL,REFLECTION_DEPTHS,VERSIONS,request_contract
from .records import save, read, selected, decode


class Service:
    def __init__(self,root:Path):
        self.root=root.resolve();self.root.mkdir(parents=True,exist_ok=True)
        self.lock=threading.Lock();self.active=None;self.jobs={}
        self.house_geometry_sha256=None;self.house_geometry_path=None;self.house_error=None
        try:
            from .house_scene import SOURCE_PATH,validate_source
            raw=SOURCE_PATH.read_bytes()
            validate_source(loads(raw))
            self.house_geometry_sha256=hashlib.sha256(raw).hexdigest()
            self.house_geometry_path=SOURCE_PATH
        except (OSError,ValueError,KeyError,TypeError,ImportError) as exc:
            self.house_error='House geometry is unavailable or invalid: '+str(exc)
        self.city_geometry_sha256=None;self.city_geometry_path=None;self.city_error=None
        try:
            from .city_scene import SOURCE_PATH as CITY_SOURCE_PATH,validate_source as validate_city_source
            raw=CITY_SOURCE_PATH.read_bytes()
            validate_city_source(loads(raw))
            self.city_geometry_sha256=hashlib.sha256(raw).hexdigest();self.city_geometry_path=CITY_SOURCE_PATH
        except (OSError,ValueError,KeyError,TypeError,ImportError) as exc:
            self.city_error='City geometry is unavailable or invalid: '+str(exc)
        try:
            found={k:importlib.metadata.version(k) for k in VERSIONS}
            if found!=VERSIONS:raise RuntimeError(f'Expected {VERSIONS}; found {found}')
            result=subprocess.run([sys.executable,'-c','import contextlib,sys; from metaclaw_solvers.sionna_ris.records import document; from metaclaw_solvers.sionna_ris.worker import native_identity;\nwith contextlib.redirect_stdout(sys.stderr): value=native_identity()\nprint(document(value),end="")'],capture_output=True,text=True,timeout=30)
            if result.returncode:raise RuntimeError(result.stderr[-2000:] or result.stdout[-2000:])
            self.native=decode(result.stdout,max_bytes=64*1024)
            if self.native.get('versions')!=VERSIONS:raise RuntimeError('Native identity returned unexpected package versions')
            self.error=None
        except Exception as exc:self.native=None;self.error=str(exc)

    def _scene_capabilities(self):
        presets=['open_room','partition_shadow']
        reason=self.house_error
        if self.house_geometry_sha256 is not None:
            try:
                current=hashlib.sha256(self.house_geometry_path.read_bytes()).hexdigest()
                if current==self.house_geometry_sha256:
                    return presets+['house_reference'],current,None
                reason='House geometry changed after service initialization; restart the native service to validate its new source.'
            except OSError as exc:
                reason='House geometry is unavailable: '+str(exc)
        return presets,None,reason

    def status(self):
        presets,house_hash,house_error=self._scene_capabilities()
        city_hash,city_error=self._city_capability()
        if city_hash:presets=presets+['city_reference']
        geometry={name:value for name,value in [('house_reference',house_hash),('city_reference',city_hash)] if value}
        configs={name:{'schema':'metaclaw.coverage-configuration/1','frequencyHz':frequencies,'gridStepM':steps,
                       'movableRis':True,'phaseDesigns':['closed_form_focus_v1'],'angleLimitDeg':angles,
                       'baselineModels':[DEFAULT_BASELINE_MODEL],'maxReflectionDepth':list(REFLECTION_DEPTHS)}
                 for name,frequencies,steps,angles in [('house_reference',[5800000000,60000000000],[.5,1],[45,60]),
                                                      ('city_reference',[900000000],[10,20],[60])] if name in geometry}
        return {'schema':'metaclaw.sionna-ris-status/1','ready':self.native is not None,'native':self.native,
                'reason':self.error,'activeJobId':self.active,'limits':{'gridStepM':[.5,1,10,20] if city_hash else [.5,1],'maxCandidates':12,'maxSeconds':360,'scenePresets':presets},
                'supportedScenePresets':presets,'houseGeometrySha256':house_hash,'houseUnavailableReason':house_error,
                'sceneGeometrySha256':geometry,'sceneSourceFormats':{name:SOURCE_FORMAT for name in geometry},'sceneConfigurations':configs,
                'sceneUnavailableReasons':{'house_reference':house_error,'city_reference':city_error},
                'houseConfiguration':{'schema':'metaclaw.house-configuration/1','frequencyHz':[5800000000,60000000000],'movableRis':True,
                                      'phaseDesigns':['closed_form_focus_v1'],'angleLimitDeg':[45,60]} if house_hash else None,
                'installation':'Separate Linux CPU environment: Sionna0.19.2, TensorFlow2.15.1, Mitsuba3.5.2, DrJit0.4.6 and LLVM; never installed into the HFSS runtime.'}

    def _city_capability(self):
        if self.city_geometry_sha256 is not None:
            try:
                current=hashlib.sha256(self.city_geometry_path.read_bytes()).hexdigest()
                if current==self.city_geometry_sha256:return current,None
                return None,'City geometry changed after service initialization; restart the native service to validate its new source.'
            except OSError as exc:return None,'City geometry is unavailable: '+str(exc)
        return None,self.city_error

    def start(self,data):
        request=request_contract(data)
        if request.get('baselineModel',DEFAULT_BASELINE_MODEL)!=DEFAULT_BASELINE_MODEL:
            raise ValueError('The Sionna adapter implements only baselineModel native_specular_v1; select the WiTwin house adapter for wall_penetration_v1')
        if request['scenePreset'] in {'house_reference','city_reference'}:
            if request['scenePreset']=='city_reference':
                from . import city_scene as source_module
                geometry,reason=self._city_capability()
                if not geometry:raise RuntimeError(reason or 'Native city geometry is unavailable')
            else:
                from . import house_scene as source_module
                presets,_,reason=self._scene_capabilities()
                if 'house_reference' not in presets:raise RuntimeError(reason or 'Native house geometry is unavailable')
            from .house_configuration import effective_definition
            effective_definition(request,source_module.load_source())
        with self.lock:
            if not self.native:raise RuntimeError(self.error or 'Native runtime unavailable')
            if self.active:raise RuntimeError('A native room job is already running')
            if len(self.jobs)>=32:raise RuntimeError('This service reached its32-job session retention limit')
            identifier=uuid.uuid4().hex;directory=self.root/identifier;directory.mkdir()
            save(directory/'request.yaml',request)
            job={'schema':'metaclaw.sionna-ris-job/1','id':identifier,'request':request,'status':'queued','progress':{'stage':'queued','elapsedSeconds':0}}
            self.jobs[identifier]=job;self.active=identifier
            threading.Thread(target=self._work,args=(identifier,directory),daemon=True).start()
            return dict(job)

    def _work(self,identifier,directory):
        job=self.jobs[identifier];started=time.perf_counter()
        try:
            with (directory/'native.log').open('wb') as log:
                with self.lock:
                    if job['status']=='cancelled':return
                    job['status']='running';job['_started']=started
                    module='house_worker' if job['request']['scenePreset'] in {'house_reference','city_reference'} else 'worker'
                    child=subprocess.Popen([sys.executable,'-m','metaclaw_solvers.sionna_ris.'+module,'--output',str(directory/'native'),'--request',str(directory/'request.yaml')],stdout=log,stderr=subprocess.STDOUT)
                    job['_process']=child
                try:code=child.wait(timeout=360)
                except subprocess.TimeoutExpired:
                    child.kill();child.wait();raise RuntimeError('Native room job exceeded the360-second budget')
            if job['status']=='cancelled':return
            if code:raise RuntimeError('Native room worker failed: '+(str(read(directory/'native/error.yaml',max_bytes=1024*1024).get('error')) if (directory/'native/error.yaml').exists() else f'exit{code}; inspect native.log'))
            if not (directory/'native/result.yaml').exists():raise RuntimeError('Worker returned without a native result')
            from .retained_jobs import recover_completed_job
            recover_completed_job(directory,identifier)
            job['status']='completed'
        except Exception as exc:job.update(status='failed',error=str(exc))
        finally:
            job['elapsedSeconds']=time.perf_counter()-started
            job.pop('_process',None);job.pop('_started',None)
            save(directory/'job.yaml',job)
            with self.lock:self.active=None

    def get(self,identifier):
        if not re.fullmatch('[0-9a-f]{32}',identifier):raise KeyError('Unknown job')
        if identifier not in self.jobs:
            path=selected(self.root/identifier,'job')
            if path.is_file():
                job=read(path)
                if job.get('status') in {'queued','running'}:
                    job=dict(job,status='failed',error='The native service restarted before this job completed; no work was resumed.')
            else:
                from .retained_jobs import recover_completed_job
                job=recover_completed_job(self.root/identifier,identifier)
        else:job={k:v for k,v in self.jobs[identifier].items() if not k.startswith('_')}
        native=self.root/identifier/'native'
        request_path=selected(self.root/identifier,'request');suffix=request_path.suffix
        progress=native/('progress'+suffix)
        if progress.exists():job['progress']=read(progress)
        internal=self.jobs.get(identifier,{})
        if '_started' in internal:job['progress']['elapsedSeconds']=time.perf_counter()-internal['_started']
        records=[]
        paths=[native/('baseline'+suffix), *sorted(p for p in native.glob('candidate-*'+suffix)
             if re.fullmatch(r'candidate-\d{3}'+re.escape(suffix),p.name))]
        for path in paths:
            if path.is_file():records.append(read(path))
        if records:
            job['preview']={'baseline':records[0],'best':max(records,key=lambda r:r['objectiveDbm'] if r['objectiveDbm'] is not None else float('-inf')),'completedCandidates':len(records)-1}
        return job

    def cancel(self,identifier):
        self.get(identifier)
        with self.lock:
            job=self.jobs.get(identifier)
            if job and job['status'] in {'queued','running'}:
                job['status']='cancelled'
                if '_process' in job:job['_process'].terminate()
        return self.get(identifier)

    def result(self,identifier):
        job=self.get(identifier)
        if job['status']!='completed':raise RuntimeError('Native result is not complete')
        from .retained_jobs import recover_completed_job
        recover_completed_job(self.root/identifier,identifier)
        return read(selected(self.root/identifier/'native','result'))


def handler(service):
    from metaclaw_core import yaml_wire
    class Handler(BaseHTTPRequestHandler):
        def answer(self,code,data):
            raw=yaml_wire.encode_payload(data);self.send_response(code);self.send_header('Content-Type',yaml_wire.CONTENT_TYPE);self.send_header(yaml_wire.FORMAT_HEADER,yaml_wire.FORMAT_VERSION);self.send_header('Vary','Accept');self.send_header('Content-Length',str(len(raw)));self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(raw)
        def do_GET(self):
            try:
                yaml_wire.require_accept(self.headers.get('Accept'))
                parts=self.path.strip('/').split('/')
                if self.path=='/status':return self.answer(200,service.status())
                if len(parts)==2 and parts[0]=='jobs':return self.answer(200,service.get(parts[1]))
                if len(parts)==3 and parts[0]=='jobs' and parts[2]=='result':return self.answer(200,service.result(parts[1]))
                self.answer(404,{'error':'Unknown route'})
            except yaml_wire.WireError as exc:self.answer(exc.status,exc.payload)
            except KeyError:self.answer(404,{'error':'Unknown job','code':'sionna_job_unknown'})
            except (RuntimeError,ValueError) as exc:self.answer(409,{'error':str(exc),'code':'sionna_service_conflict'})
        def do_POST(self):
            try:
                yaml_wire.require_accept(self.headers.get('Accept'))
                data=yaml_wire.read_request(self.headers,self.rfile,max_bytes=2048)
                parts=self.path.strip('/').split('/')
                if self.path=='/jobs':return self.answer(202,service.start(data))
                if len(parts)==3 and parts[0]=='jobs' and parts[2]=='cancel' and data=={}:return self.answer(202,service.cancel(parts[1]))
                self.answer(404,{'error':'Unknown route'})
            except yaml_wire.WireError as exc:self.answer(exc.status,exc.payload)
            except (ValueError,TypeError) as exc:self.answer(422,{'error':str(exc),'code':'sionna_unsupported_request'})
            except KeyError:self.answer(404,{'error':'Unknown job','code':'sionna_job_unknown'})
            except RuntimeError as exc:self.answer(409,{'error':str(exc),'code':'sionna_service_conflict'})
    return Handler


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True);parser.add_argument('--port',type=int,default=8798)
    args=parser.parse_args();service=Service(args.root)
    server=ThreadingHTTPServer(('127.0.0.1',args.port),handler(service))
    try:server.serve_forever()
    finally:server.server_close()

if __name__=='__main__':main()
