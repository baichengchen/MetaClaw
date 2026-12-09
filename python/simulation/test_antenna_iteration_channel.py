"""Source-bound action-channel admission; no AEDT process or license."""
from pathlib import Path
import uuid

import pytest

from metaclaw_core.antenna_iteration_channel import SCHEMA
from simulation.adapters.hfss_construction import antenna_iteration_channel as M


@pytest.mark.parametrize('scenario',['resident_fresh','changed_geometry'])
def test_only_declared_parent_action_enters_native_loop(tmp_path,monkeypatch,scenario):
    calls=[]
    class Worker:
        def __init__(self,spec,**values):calls.append((spec,values))
        def dispatch(self):calls.append('dispatch')
    monkeypatch.setattr(M,'Worker',Worker)
    spec=dict(schema=SCHEMA,directory=str(tmp_path/'iteration-channel'),token=str(uuid.uuid4()),scenario=scenario,timeout_seconds=5)
    request=dict(scene={'source_only':True},candidate={'id':'parent'},hfss_numerics=dict(iteration_channel=spec))
    if scenario=='resident_fresh':request['hfss_numerics']['resident_fresh_repeats']=1
    else:request['hfss_transitions']=[dict(id='one_bound_child')]
    simir=dict(metadata=dict(canonical_design=dict(request=request)))
    channel=M.begin(simir,scenario,tmp_path,actual_owner=dict(aedt_process_id=123))
    assert channel is not None and calls[-1]=='dispatch'
    assert calls[0][1]['prepared_parent']==dict(scene=request['scene'],candidate=request['candidate'])
    assert calls[0][1]['actual_owner']['native_python_pid']>0
    if scenario=='resident_fresh':request['hfss_numerics']['resident_fresh_repeats']=2
    else:request['hfss_transitions'].append(dict(id='unmeasured_extra'))
    with pytest.raises(ValueError,match='One declared'):M.begin(simir,scenario,tmp_path,actual_owner=dict(aedt_process_id=123))
    spec['directory']=str(tmp_path.parent/'unowned')
    with pytest.raises(ValueError,match='escaped'):M.begin(simir,scenario,tmp_path,actual_owner=dict(aedt_process_id=123))


def test_ordinary_native_path_has_no_channel(tmp_path):
    assert M.begin(dict(metadata=dict(canonical_design=dict(request={}))), 'resident_fresh',tmp_path,actual_owner={}) is None
