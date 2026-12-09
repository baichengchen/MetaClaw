"""Explicit larger resource family; independent geometry gates do not change."""
from copy import deepcopy
from types import SimpleNamespace
import numpy as np
import pytest

from metaclaw_solvers.rfic_inverse import conditional_mesh60 as m
from metaclaw_solvers.rfic_inverse.tests.test_conditional_mesh60 import fixture


def test_original_default_exactly_preserved():
    expected=dict(max_nodes=500000,max_tetrahedra=300000,max_edges=500000,
        max_surface_triangles=1200000,memory_budget_bytes=4*2**30,
        relative_geometry_tolerance=1e-10,coordinate_tolerance_um=1e-7,chunk_cells=8192)
    assert m.DEFAULT_POLICY==expected==m.policy_for_profile('default')==m._policy(None)


def test_new_profile_copy_and_marker_removal_refused():
    p=m.policy_for_profile(m.FULL_S1_PROFILE)
    assert p['max_tetrahedra']==1300000 and p['max_edges']==2000000 and p['max_nodes']==230000
    p['max_tetrahedra']=1
    assert m.policy_for_profile(m.FULL_S1_PROFILE)['max_tetrahedra']==1300000
    p=m.policy_for_profile(m.FULL_S1_PROFILE);p.pop('profile')
    with pytest.raises(ValueError):m._policy(p)


@pytest.mark.parametrize('bad',[None,True,1,'','FULL_S1_STRUCTURAL_1P3M_V1','full_s1_static_1p3m_v1'])
def test_unknown_profile_refused(bad):
    with pytest.raises(ValueError):m.policy_for_profile(bad)


@pytest.mark.parametrize('bad',[True,0,-1,8*2**30+1,1.0,float('nan')])
def test_invalid_memory_refused(bad):
    with pytest.raises(ValueError):m.policy_for_profile(m.FULL_S1_PROFILE,memory_budget_bytes=bad)


@pytest.mark.parametrize('key,value',[('max_nodes',230001),('max_tetrahedra',1300001),
    ('max_edges',2000001),('max_surface_triangles',250001),('relative_geometry_tolerance',1.01e-10),
    ('coordinate_tolerance_um',1.01e-7),('chunk_cells',8193)])
def test_no_implicit_resource_or_geometry_expansion(key,value):
    p=m.policy_for_profile(m.FULL_S1_PROFILE);p[key]=value
    with pytest.raises(ValueError):m._policy(p)


def test_counts_over_legacy_require_profile_without_allocating_native_buffers():
    class CountOnly:
        def __init__(self,n):self.n=n
        def __len__(self):return self.n
        def __array__(self,*a,**k):pytest.fail('Count admission copied native buffers')
    model=SimpleNamespace(mesh=SimpleNamespace(getElements=lambda d:([4],[CountOnly(1104872)],[CountOnly(4*1104872)])))
    with pytest.raises(MemoryError):m._native_count(model,3,m._policy(None))
    assert m._native_count(model,3,m.policy_for_profile(m.FULL_S1_PROFILE))==1104872
    model.mesh.getElements=lambda d:([4],[CountOnly(1300001)],[CountOnly(4*1300001)])
    with pytest.raises(MemoryError):m._native_count(model,3,m.policy_for_profile(m.FULL_S1_PROFILE))


@pytest.mark.parametrize('embedded',[False,True])
def test_identical_geometry_material_and_finite_contact_outputs(embedded):
    arrays,inputs,raw,cad=fixture(embedded);before=deepcopy(arrays)
    a=m._validate_arrays(arrays,inputs,raw,cad)
    b=m._validate_arrays(arrays,inputs,raw,cad,policy=m.policy_for_profile(m.FULL_S1_PROFILE))
    for key in a:
        if key in ('policy','arrays','finite_face_arrays'):continue
        assert a[key]==b[key]
    for key in a['arrays']:np.testing.assert_array_equal(a['arrays'][key],b['arrays'][key])
    for key in before:np.testing.assert_array_equal(before[key],arrays[key])
    for name,bank in a['finite_face_arrays'].items():
        for key in bank:np.testing.assert_array_equal(bank[key],b['finite_face_arrays'][name][key])
    assert not b['dc_execution'] and not b['maxwell_execution'] and not b['physical_qualification']


@pytest.mark.parametrize('bad',['orientation','volume','cap','sheet'])
def test_new_family_retains_original_geometric_refusals(bad):
    arrays,inputs,raw,cad=fixture(True)
    if bad=='orientation':arrays['tetrahedra'][0,[0,1]]=arrays['tetrahedra'][0,[1,0]]
    elif bad=='volume':raw['volumes'][0]['mass']*=1.00001
    elif bad=='cap':inputs['ordered_inputs'][2]['original_primitive_id']='other'
    else:inputs['ordered_inputs'][3]['corners_um'][0][0]+=.01
    with pytest.raises(ValueError):m._validate_arrays(arrays,inputs,raw,cad,policy=m.policy_for_profile(m.FULL_S1_PROFILE))


def test_measured_and_ceiling_formula_matches_raw_dtype_sizes():
    p=m.policy_for_profile(m.FULL_S1_PROFILE)
    assert m.estimate_readback_bytes(182903,1104872,169889,policy=p)==2473944676
    assert m.estimate_readback_bytes(230000,1300000,250000,policy=p)==2939617216
    with pytest.raises(MemoryError):m.estimate_readback_bytes(182903,1104872,169889)
    arrays,inputs,raw,cad=fixture(True)
    result=m._validate_arrays(arrays,inputs,raw,cad,policy=p)
    assert result['estimated_peak_bytes']==sum(a.nbytes for a in arrays.values())+2048*18+512*32+256*16+16*2**20


def test_profile_reservation_before_geometry_scan(monkeypatch):
    arrays,inputs,raw,cad=fixture(True)
    p=m.policy_for_profile(m.FULL_S1_PROFILE,memory_budget_bytes=1024)
    monkeypatch.setattr(m,'_finite',lambda *a:pytest.fail('Before workspace admission'))
    with pytest.raises(MemoryError):m._validate_arrays(arrays,inputs,raw,cad,policy=p)


def test_exact_phase_caps_and_complete_output_reservation():
    stages=m.capture_policy_for_profile(m.FULL_S1_PROFILE)
    assert [stages[d]['max_nodes'] for d in (1,2,3)]==[50000,125000,230000]
    assert stages[1]['element_counts']=={'0':2366,'1':50000,'2':0,'3':0}
    assert stages[2]['element_counts']=={'0':2366,'1':50000,'2':250000,'3':0}
    assert stages[3]['element_counts']=={'0':2366,'1':50000,'2':250000,'3':1300000}
    total=0
    for row in stages.values():
        assert row['max_elements']==sum(row['element_counts'].values())
        assert row['ascii_reservation_bytes']==128*(row['max_nodes']+row['max_elements'])+1024*8719+2**20
        total+=row['ascii_reservation_bytes']+row['exact_node_sidecar_reservation_bytes']
    # Independent complete artifact reservation, no compression advantage.
    first=32*50000+28*50000;second=32*125000+36*250000
    raw=32*230000+44*1300000+36*250000
    supplement=24*230000+4*1300000+16*2000000+(56+76)*250000
    total+=int(1.05*(first+second+raw+supplement))+16*2**20
    assert total==535584832
    assert total+2*2**20>512*2**20
    assert total+2*2**20<640*2**20
    stages[1]['element_counts']['1']=0
    assert m.capture_policy_for_profile(m.FULL_S1_PROFILE)[1]['element_counts']['1']==50000


def test_capture_profile_does_not_implicitly_apply_to_legacy():
    with pytest.raises(ValueError):m.capture_policy_for_profile('default')
