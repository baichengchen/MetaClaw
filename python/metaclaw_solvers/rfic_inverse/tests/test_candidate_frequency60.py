"""Manufactured exact frequency transport controls, never native evidence."""
from copy import deepcopy
import numpy as np
import pytest

from metaclaw_solvers.rfic_inverse import candidate_frequency60 as frequency
from metaclaw_solvers.rfic_inverse import candidate_maxwell60 as core
from metaclaw_solvers.rfic_inverse import candidate_maxwell_io60 as io
from metaclaw_solvers.rfic_inverse import fem_nedelec2_hybrid60 as hybrid
from metaclaw_solvers.rfic_inverse.tests.test_candidate_maxwell_io60 import assembled,write_case,BUDGET


def rebound(tmp_path,assembled,monkeypatch):
    directory,_,_=write_case(tmp_path,assembled)
    calls=[]
    monkeypatch.setattr(core,'prepare_candidate',lambda *a,**k:(calls.append('fresh_candidate_binding') or assembled['space']))
    b=assembled['space'].bound
    result=frequency.restore_candidate({}, {}, {}, {'member':b['conditional_member']},{'candidate_id':b['candidate_id']},directory,
        enrichment=core.SOURCE_CAPS,binding_memory_bytes=BUDGET,memory_budget_bytes=BUDGET,
        preparation_timeout_seconds=30,checkpoint=lambda:None,pdk_root=tmp_path)
    assert calls==['fresh_candidate_binding']
    return result


def test_real_hybrid_restored_with_fresh_exact_plan_and_pair_projection(tmp_path,assembled,monkeypatch):
    result=rebound(tmp_path,assembled,monkeypatch)
    actual=result['system'];original=assembled['original']
    assert type(actual) is hybrid.HybridSystem
    assert actual.face_owners==original.face_owners
    for i in range(2):
        frequency.frequency.require_exact(actual.local_to_free(i),original.local_to_free(i))
    high=np.ones((actual.operator.shape[0],17),complex);low=np.full_like(high,1e-17)
    a=hybrid.PreparedHybridPairs(actual,high,low,memory_budget_bytes=BUDGET)
    b=hybrid.PreparedHybridPairs(original,high,low,memory_budget_bytes=BUDGET)
    for x,y in zip(a.extract(np.arange(2,dtype=np.int64),memory_budget_bytes=BUDGET),
                   b.extract(np.arange(2,dtype=np.int64),memory_budget_bytes=BUDGET)):
        assert x.tobytes()==y.tobytes()
    assert result['source_rebind_verified'] and not result['physical_qualification']


@pytest.mark.parametrize('name',['geometry','coefficient','finite','plan','source_chart','cap_identity','embedding'])
def test_independent_rebind_refuses_altered_retained_inputs(tmp_path,assembled,monkeypatch,name):
    result=rebound(tmp_path,assembled,monkeypatch);r=deepcopy(result['restored']);t=r['banks']['original_topology_materials']
    if name=='geometry':t['geometry__nodes_m'][0,0]+=1e-9
    elif name=='coefficient':t['coefficient__sigma_S_m'][0]=1.
    elif name=='finite':t[r['metadata']['finite_face_array_map']['cap:cap_00']['owner_cells']][0,0]=1
    elif name=='plan':t['plan__active_faces'][0]=False
    elif name=='source_chart':r['metadata']['source_definitions']['B__E']['unit_tangent'][0]=-1.
    elif name=='cap_identity':r['metadata']['bound']['cap_primitive_bindings']['control']='other'
    else:r['matrices']['embedding_times6'].data[0]+=1
    with pytest.raises(ValueError):frequency.compare_fresh_space(result['space'],r,checkpoint=lambda:None)


@pytest.mark.parametrize('hz',frequency.FREQUENCIES)
def test_exact_frequency_full_standard_packet_roundtrip(tmp_path,assembled,monkeypatch,hz):
    original=rebound(tmp_path,assembled,monkeypatch)
    directory=tmp_path/'frequency'
    receipt=frequency.retain_frequency(original,hz,directory,memory_budget_bytes=BUDGET,output_budget_bytes=BUDGET,
        checkpoint=lambda:None,admit=lambda n:None)
    b=assembled['space'].bound
    restored=io.read_assembly(directory,expected_candidate_id=b['candidate_id'],expected_conditional_member=b['conditional_member'],
        memory_budget_bytes=BUDGET,checkpoint=lambda:None)
    frequency.compare_fresh_space(original['space'],restored,checkpoint=lambda:None)
    assert receipt['frequency_hz']==hz and (directory/'apf/original.apf').is_file()
    assert (directory/'mixed-local.bin').is_file()
    for key in ('epsilon_mass','sigma_mass','integer_curl','inverse_curl_metric','sheet_F','radiation_mass'):
        frequency.frequency.require_exact(restored['matrices'][key],original['restored']['matrices'][key])
    assert restored['metadata']['candidate_summary']['interpolated'] is False


def test_nonprotocol_frequency_and_output_reuse_refused(tmp_path,assembled,monkeypatch):
    original=rebound(tmp_path,assembled,monkeypatch)
    with pytest.raises(ValueError):frequency.frequency_bundle(original,60.5e9,memory_budget_bytes=BUDGET,checkpoint=lambda:None)
    with pytest.raises(FileExistsError):frequency.retain_frequency(original,60e9,tmp_path/'assembly',
        memory_budget_bytes=BUDGET,output_budget_bytes=BUDGET,checkpoint=lambda:None,admit=lambda n:None)


def test_combined_resident_budget_is_subtracted_before_frequency_or_writer(tmp_path,assembled,monkeypatch):
    original=rebound(tmp_path,assembled,monkeypatch)
    assert original['resident_bytes_upper']>frequency._space_bytes(original['space'])
    calls=[]
    monkeypatch.setattr(frequency.frequency,'build',lambda *a,**k:calls.append('allocation'))
    with pytest.raises(MemoryError):frequency.frequency_bundle(original,60e9,
        memory_budget_bytes=original['resident_bytes_upper'],checkpoint=lambda:None)
    assert calls==[]
