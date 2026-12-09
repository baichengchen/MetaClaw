from copy import deepcopy
import json

import numpy as np
import pytest

from metaclaw_solvers.rfic_inverse import candidate_mesh_stage60 as subject
from metaclaw_solvers.rfic_inverse import candidate_stage_process60 as process
from metaclaw_solvers.rfic_inverse.tests.test_conditional_mesh60 import fixture


def test_exact_eight_native_arrays_roundtrip_is_transport_only(tmp_path):
    arrays,*_=fixture();reserved=[]
    path=tmp_path/'original-mesh-arrays.npz'
    record=subject.retain_arrays(path,arrays,checkpoint=lambda:None,admit=reserved.append)
    restored=subject.load_raw_arrays(path,record,checkpoint=lambda:None)
    assert set(restored)==subject.RAW_NAMES and len(reserved)==1
    for name,original in arrays.items():
        assert restored[name].dtype==original.dtype
        np.testing.assert_array_equal(restored[name],original)
    assert 'structural_mesh_checks_passed' not in record
    with pytest.raises(FileExistsError):
        subject.retain_arrays(path,arrays,checkpoint=lambda:None,admit=reserved.append)


@pytest.mark.parametrize('defect',['missing','rows','dtype','file_bytes','header','object'])
def test_raw_header_or_binding_corruption_refused_before_geometry(tmp_path,defect):
    arrays,*_=fixture();path=tmp_path/'original-mesh-arrays.npz'
    record=subject.retain_arrays(path,arrays,checkpoint=lambda:None,admit=lambda size:None)
    if defect=='missing':del record['arrays']['node_tags']
    elif defect=='rows':record['arrays']['tetrahedra']['shape'][0]=3000001
    elif defect=='dtype':record['arrays']['cell_cad_volume_tags']['dtype']='int64'
    elif defect=='file_bytes':record['bytes']+=1
    else:
        changed=dict(arrays)
        changed['node_tags']=arrays['node_tags'].astype(object if defect=='object' else np.uint64)
        # Separate controlled malformed transport; the production writer stays create-only.
        with path.open('wb') as stream:np.savez(stream,**changed)
        record['bytes']=path.stat().st_size
    with pytest.raises((ValueError,MemoryError)):
        subject.load_raw_arrays(path,record,checkpoint=lambda:None)


@pytest.mark.parametrize('defect',['not_closed','wrong_mode','bool_exit','failed','unclosed','survivors'])
def test_mesh_static_continuation_requires_original_owned_completion(tmp_path,defect):
    completion=dict(status='mesh_completed_clean',mode='mesh',dispatched=True,returncode=0,failure=None,
        cleanup=dict(all_owned_processes_gone=True,remaining_owned_pids=[]))
    if defect=='not_closed':completion['status']='running'
    elif defect=='wrong_mode':completion['mode']='cad'
    elif defect=='bool_exit':completion['returncode']=False
    elif defect=='failed':completion['failure']={'type':'retained'}
    elif defect=='unclosed':completion['cleanup']['all_owned_processes_gone']=False
    else:completion['cleanup']['remaining_owned_pids']=[100]
    (tmp_path/'completion.json').write_text(json.dumps(completion))
    with pytest.raises(ValueError,match='completed and independently closed'):
        process._closed_operation(tmp_path,'mesh','mesh_completed_clean')


def test_declared_mesh_static_bounds_and_no_automatic_followup():
    mesh=process.stage_allocation('mesh');static=process.stage_allocation('static')
    assert (mesh['committed_memory_bytes'],mesh['wall_seconds'],mesh['cleanup_seconds'],mesh['output_bytes'])==(32*2**30,4800,60,8*2**30)
    assert (mesh['native_fragment_calls'],mesh['mesh_calls'],mesh['static_assemblies'])==(1,3,0)
    assert (static['native_fragment_calls'],static['mesh_calls'],static['static_assemblies'],static['factorizations'])==(0,0,1,0)
    assert mesh['native_dc_calls']==static['native_dc_calls']==0
    with pytest.raises(ValueError):process.stage_allocation('auto')
