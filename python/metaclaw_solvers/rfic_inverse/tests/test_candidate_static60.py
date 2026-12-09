from copy import deepcopy

import numpy as np
import pytest

from metaclaw_solvers.rfic_inverse import candidate_static60 as subject
from metaclaw_solvers.rfic_inverse import conditional_dc60 as dc
from metaclaw_solvers.rfic_inverse import conditional_dc_io60 as transport
from metaclaw_solvers.rfic_inverse.tests.test_conditional_dc_io60 import fixture


def bound(groups=1):
    system,arrays,metadata=fixture(groups)
    return dict(system=system,resource_profile=dc.FULL_S1_PROFILE,
        candidate_id='manufactured_transport_control',conditional_member='manufactured',
        source_incidence=arrays['source_incidence'],source_ids=metadata['source_ids'],
        estimated_combined_workspace_bytes=system.estimated_workspace_bytes,
        original_materials_and_caps_rebound=True,mesh=dict(counts=metadata['original_mesh_counts']),
        static_exterior='insulating',RF_exterior='radiation')


def test_routing_original_workspace_includes_cap_owner_storage_and_roundtrips(tmp_path):
    from dataclasses import replace
    original=bound();system=original['system']
    extra=1024*sum(len(a) for a in system.contact_triangles)
    original['system']=replace(system,estimated_workspace_bytes=system.estimated_workspace_bytes+extra)
    original['resource_profile']=dc.ROUTING_PROFILE
    original['estimated_combined_workspace_bytes']+=extra
    report=subject._retain_bound(original,tmp_path/'routing',memory_budget_bytes=2**30,
        checkpoint=lambda:None,admit=lambda n:None)
    assert report['transport_relations_verified']
    assert report['estimated_static_workspace_bytes']==system.estimated_workspace_bytes+extra


@pytest.mark.parametrize('groups',[1,13])
def test_all_dynamic_contact_columns_exact_without_solve(tmp_path,groups,monkeypatch):
    import scipy.sparse.linalg as spla
    monkeypatch.setattr(spla,'splu',lambda *a,**k:pytest.fail('Unexpected factorization'))
    original=bound(groups);reserved=[];calls=[]
    report=subject._retain_bound(original,tmp_path/'new',memory_budget_bytes=2**30,
        checkpoint=lambda:calls.append(1),admit=reserved.append)
    assert report['all_serialized_arrays_reread_exactly']
    assert report['contact_ids']==list(original['system'].contact_ids)
    assert report['factorizations']==report['solves']==report['native_compact_runs']==0
    assert not report['actual_candidate_DC'] and not report['physical_interface_qualified']
    restored=transport.load_static_system(tmp_path/'new/original-static-system.npz',report,
        profile=dc.FULL_S1_PROFILE,memory_budget_bytes=2**30)
    np.testing.assert_array_equal(restored['system'].terminal_rhs,original['system'].terminal_rhs)
    assert reserved[0]>report['retained_archive_bytes'] and len(reserved)==2 and calls


def test_refused_budget_writes_nothing_and_existing_outputs_are_preserved(tmp_path):
    original=bound()
    with pytest.raises(MemoryError):
        subject._retain_bound(original,tmp_path/'new',memory_budget_bytes=1,
            checkpoint=lambda:None,admit=lambda size:None)
    assert not (tmp_path/'new').exists()
    directory=tmp_path/'new';directory.mkdir();sentinel=directory/'retained';sentinel.write_text('unchanged')
    with pytest.raises(FileExistsError):
        subject._retain_bound(original,directory,memory_budget_bytes=2**30,
            checkpoint=lambda:None,admit=lambda size:None)
    assert sentinel.read_text()=='unchanged' and list(directory.iterdir())==[sentinel]


def test_last_terminal_corruption_rejected_with_raw_file_retained(tmp_path):
    original=bound(13)
    original['system'].terminal_rhs[-1,-1]+=.5
    with pytest.raises(ValueError,match='Complete terminal RHS'):
        subject._retain_bound(original,tmp_path/'new',memory_budget_bytes=2**30,
            checkpoint=lambda:None,admit=lambda size:None)
    assert (tmp_path/'new/original-static-system.npz').exists()
    assert not (tmp_path/'new/assembly-readback.json').exists()


def test_public_stage_passes_exact_candidate_arguments_to_existing_rebinder(tmp_path,monkeypatch):
    sent=[object() for _ in range(5)];seen=[]
    def reject(*args,**kwargs):
        seen.append((args,kwargs));raise ValueError('Exact new geometry binder refuses this fixture')
    monkeypatch.setattr(dc,'assemble_candidate',reject)
    with pytest.raises(ValueError,match='new geometry binder'):
        subject.assemble_and_retain(*sent,tmp_path/'new',profile=dc.ROUTING_PROFILE,
            memory_budget_bytes=16*2**30,checkpoint=lambda:None,admit=lambda size:None)
    assert seen[0][0]==tuple(sent) and seen[0][1]['profile']==dc.ROUTING_PROFILE
    assert not (tmp_path/'new').exists()
