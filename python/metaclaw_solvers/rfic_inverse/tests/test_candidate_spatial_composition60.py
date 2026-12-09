"""Canonical manufactured18-terminal composition replay into a physical drive.

Only the original native lineage boundary is a manufactured test double, as in
the established composition-export controls; no native evidence is fabricated.
"""
import json
import numpy as np
import pytest
from metaclaw_solvers.rfic_inverse import candidate_spatial60 as s
from metaclaw_solvers.rfic_inverse import candidate_composition60 as c
from metaclaw_solvers.rfic_inverse.tests.test_candidate_composition_export60 import source,closed_samples
from metaclaw_solvers.rfic_inverse.tests.test_conditional_coupling60 import manufactured
from metaclaw_solvers.rfic_inverse.tests.test_conditional_native_bias60 import control


def put(path,value):path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value))


def test_full_canonical_replay_retained_equality_and_failed_measured_current(tmp_path,source,monkeypatch):
    numerical,current=closed_samples(tmp_path/'samples',source,[60e9]);op=tmp_path/'composition';op.mkdir()
    packet=tmp_path/'packet.json';put(packet,dict(scene=source['root'],descriptor=source['descriptor'],pdk_root=str(source['pdk'])))
    request=dict(packet_path=str(packet),ac_operation=str(source['ac']),numerical_operations=list(map(str,numerical)),current_operations=list(map(str,current)))
    put(op/'allocation.json',dict(schema=s.composition_stage.SCHEMA,request=request))
    put(op/'completion.json',dict(mode='composition',status='composition_completed_clean',failure=None,returncode=0,dispatched=True,
        cleanup=dict(all_owned_processes_gone=True,remaining_owned_pids=[])))
    result=c.compose_candidate(root_scene=source['root'],root_descriptor=source['descriptor'],ac_operation=source['ac'],
        numerical_operations=numerical,current_operations=current,checkpoint=lambda:None,memory_budget_bytes=2**30,pdk_root=source['pdk'])
    c.retain_composition(result,op/'outputs',checkpoint=lambda:None,admit=lambda n:None)
    drive=s.replay_composed_drive(op,request,frequency_hz=60e9,member='B',checkpoint=lambda:None,memory_budget_bytes=2**30)
    assert source['calls']==['manufactured_lineage_boundary']*2 and source['seen']
    expected=result['bracket']['members']['B']['composed']['interfaces']['physical_em']['current_into_rms_A'][0,:,0:1]*.001
    np.testing.assert_array_equal(drive['coefficients'],expected)
    assert drive['qualification_diagnostics']['source_current']['status']=='failed'
    assert drive['qualification_diagnostics']['source_current']['values']==[[.2]*17]
    assert not drive['physical_qualification'] and not drive['current_or_power_fitted'] and drive['projection_relative']<1e-10
    # A stale coefficient in any member must refuse even when memberB is the
    # requested drive. The expensive canonical result is already validated above.
    monkeypatch.setattr(c,'compose_candidate',lambda **kwargs:result)
    target=op/'outputs/member-A-complex-arrays.npz'
    with np.load(target) as bank:arrays={k:bank[k] for k in bank.files}
    key=next(k for k in arrays if k.startswith('native_') and k.endswith('current_into_rms_A'))
    arrays[key]=arrays[key].copy();arrays[key][0,0,0]+=1e-4;np.savez(target,**arrays)
    with pytest.raises(ValueError,match='complete18-terminal'):
        s.replay_composed_drive(op,request,frequency_hz=60e9,member='B',checkpoint=lambda:None,memory_budget_bytes=2**30)
