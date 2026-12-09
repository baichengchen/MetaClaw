"""Action-only, acknowledged outputs for one frozen resident patch sequence.

No solver settings or scene content travel through this channel. The parent
owns the clock and must verify/durably store each output before releasing the
next case. This module never claims Desktop cleanup while it is resident.
"""
from __future__ import annotations

from copy import deepcopy
import os
from pathlib import Path
import uuid

from metaclaw_core import antenna_iteration_channel as channel

SCHEMA='metaclaw.hfss-canonical-sequence/1'
KEY='canonical_iteration_sequence'
CHECKPOINT='metaclaw.hfss-resident-output-checkpoint/1'


def controls(value, *, directory=None):
    if not isinstance(value,dict) or set(value)!={'schema','directory','token','timeout_seconds'} or value['schema']!=SCHEMA:
        raise ValueError('Exact canonical sequence controls required')
    channel.validate(dict(value,schema=channel.SCHEMA,scenario='changed_geometry'),directory=directory)
    return deepcopy(value)


def case_spec(value,index,design):
    value=controls(value)
    if type(index) is not int or not 0<=index<=20 or not isinstance(design,str) or not design.isalnum():
        raise ValueError('Canonical sequence case identity is invalid')
    return dict(schema=channel.SCHEMA,scenario='changed_geometry',
        directory=str(Path(value['directory'])/('%03d-%s'%(index,design))),
        token=str(uuid.uuid5(uuid.UUID(value['token']),str(index)+':'+design)),
        timeout_seconds=value['timeout_seconds'])


class Sequence:
    def __init__(self,simir,output_dir,report,backend):
        request=simir['metadata']['canonical_design']['request']
        self.spec=controls(request['hfss_numerics'][KEY],directory=Path(output_dir)/'canonical-iterations')
        self.root=Path(output_dir);self.report=report;self.backend=backend
        self.requests=[request]
        for case in simir['metadata'].get('antenna_fixed_geometry_transitions',{}).get('cases',[]):
            self.requests.append(case['simir']['metadata']['canonical_design']['request'])
        self.ids=[r['candidate']['id'] for r in self.requests]
        if len(set(self.ids))!=len(self.ids) or len(self.ids)<2:
            raise ValueError('Canonical sequence needs distinct initial and changed designs')
        self.next_index=0;self.active=None;self.files=[]

    def begin(self,index,request):
        if (type(index) is not int or not 0<=index<len(self.requests) or self.active is not None
                or index!=self.next_index or request!=self.requests[index]):
            raise ValueError('Canonical sequence reordered, repeated or has an unacknowledged output')
        process=self.report['process_ownership']['process']
        owner=dict(native_run_id=self.report['run_id'],aedt_process_id=process['process_id'],
            aedt_creation_time=process['creation_time'],native_python_pid=os.getpid(),case_index=index,design_id=self.ids[index])
        self.active=channel.Worker(case_spec(self.spec,index,self.ids[index]),export_root=self.root,
            prepared_parent=dict(scene=request['scene'],candidate=request['candidate']),actual_owner=owner)
        self.active.dispatch()

    def finish(self,index,*,transition=None,files):
        if self.active is None or index!=self.next_index:
            raise ValueError('Canonical sequence completion has no matching dispatch')
        report=deepcopy(self.report)
        if transition is not None:
            if transition.get('status')!='completed':raise ValueError('Failed transition cannot publish canonical success')
            report['fixed_geometry_transitions']={'results':[transition]}
        all_files=list(dict.fromkeys([r['path'] for r in report.get('exported_files',[])]+list(files)))
        report['exported_files']=[{'path':str(Path(p).resolve())} for p in all_files]
        checkpoint=dict(schema=CHECKPOINT,status='output_ready',case_index=index,design_id=self.ids[index],
            native_run_id=report['run_id'],cleanup_complete=False,
            native_report=report,transition=transition)
        path=Path(self.active.spec['directory'])/'native-checkpoint.yaml'
        self.backend.write_json_create_once(path,checkpoint)
        self.active.finish({'status':'completed'},path,all_files+[str(path)])
        self.files.extend(self.active.files);self.active=None;self.next_index+=1


def create(simir,output_dir,report,backend):
    if KEY not in simir.get('metadata',{}).get('canonical_design',{}).get('request',{}).get('hfss_numerics',{}):return None
    return Sequence(simir,output_dir,report,backend)
