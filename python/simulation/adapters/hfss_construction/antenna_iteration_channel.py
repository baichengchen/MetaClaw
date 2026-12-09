"""Prepared-query rendezvous inside an already admitted native HFSS session."""
from __future__ import annotations
import os
from pathlib import Path

from metaclaw_core.antenna_iteration_channel import Worker,validate


def begin(simir,scenario,output_dir,*,actual_owner):
    request=simir['metadata']['canonical_design']['request']
    spec=request.get('hfss_numerics',{}).get('iteration_channel')
    if spec is None:return None
    validate(spec,scenario=scenario,directory=Path(output_dir)/'iteration-channel')
    numerics=request['hfss_numerics']
    if scenario=='resident_fresh':
        if numerics.get('resident_fresh_repeats')!=1 or request.get('hfss_transitions'):
            raise ValueError('One declared resident query per exclusive session is required')
    elif not isinstance(request.get('hfss_transitions'),list) or len(request['hfss_transitions'])!=1:
        raise ValueError('One declared geometry transition per exclusive session is required')
    owner=dict(actual_owner,native_python_pid=os.getpid())
    channel=Worker(spec,export_root=output_dir,prepared_parent=dict(scene=request['scene'],candidate=request['candidate']),actual_owner=owner)
    channel.dispatch()
    return channel


def finish(channel,record,result_path,files):
    if channel is not None:channel.finish(record,result_path,files)
