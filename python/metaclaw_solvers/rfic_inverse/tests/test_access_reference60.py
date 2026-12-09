import ast
from copy import deepcopy
import json
import os
from pathlib import Path
from fractions import Fraction

import pytest
from metaclaw_solvers.rfic_inverse import access_reference60 as a


def test_exact_removal_counts_multiplicity_layers_and_geometry():
    p=(10,0,((0,0),(2,0),(2,2),(0,2)));q=(8,0,p[2])
    a._removal([p,p,q],[p],[p,q])
    with pytest.raises(ValueError):a._removal([p,p,q],[p],[q])
    with pytest.raises(ValueError):a._removal([p,p],[q],[p])


def test_marker_version_extent_duplicates_and_missing_are_explicit():
    expected={203:(0,0,6,4)}
    p=(203,0,((0,0),(6,0),(6,4),(0,4)))
    assert a._markers([p],expected)[203]==p[2]
    with pytest.raises(ValueError):a._markers([p,p],expected)
    with pytest.raises(ValueError):a._markers([],expected)
    with pytest.raises(ValueError):a._markers([p],{203:(0,0,5,4)})


def test_repetition_vertex_bound_precedes_flattening():
    from types import SimpleNamespace as N
    leaf=N(polygons=[N(points=[None]*2048)],references=[])
    top=N(polygons=[],references=[N(repetition=N(size=40),cell=leaf)])
    with pytest.raises(ValueError):a._count_vertices(top)


def test_ring_start_and_winding_preserve_exact_integer_geometry():
    p=[(0.,0.),(.003,0.),(.003,.002),(0.,.002)]
    assert a._ring_nm(p)==a._ring_nm(p[2:]+p[:2])==a._ring_nm(p[::-1])
    with pytest.raises(ValueError):a._ring_nm([(0,0),(.0010001,0),(.001,.002)])
    with pytest.raises(ValueError):a._ring_nm([(0,0),(float('nan'),0),(.001,.002)])


def test_exact_line_union_does_not_sum_overlaps_or_bridge_gaps():
    p=(10,0,((0,0),(3,0),(3,4),(0,4)))
    q=(10,0,((0,2),(3,2),(3,6),(0,6)))
    r=a._line_contacts([p,q],10,3,0,6)
    assert r['complete'] and r['covered_length_nm_fraction']==[6,1]
    assert r['primitive_indices']==[0,1]
    gap=a._line_contacts([p],10,3,0,6)
    assert not gap['complete'] and gap['covered_length_nm_fraction']==[4,1]
    assert not a._line_contacts([p],8,3,0,6)['complete']


def test_slanted_contact_face_area_matches_independent_triangle():
    # Right triangle, area 1/2*6*4=12 square database units.
    triangle=(30,0,((0,0),(6,0),(0,4)))
    r=a._area_contacts([triangle],30,(0,0,6,4))
    assert Fraction(*r['area_nm2_fraction'])==12 and not r['complete']
    # A second triangle completes the rectangle; duplicated first is not counted twice.
    other=(30,0,((6,0),(6,4),(0,4)))
    r=a._area_contacts([triangle,triangle,other],30,(0,0,6,4))
    assert r['complete'] and Fraction(*r['area_nm2_fraction'])==24


def test_clipped_slanted_face_and_disconnected_same_material():
    triangle=(30,0,((0,0),(6,0),(0,6)))
    # Square2..4 has area4, clipped by x+y<=6 exactly half.
    r=a._area_contacts([triangle],30,(2,2,4,4))
    assert Fraction(*r['area_nm2_fraction'])==2
    p=(30,0,((0,0),(1,0),(1,2),(0,2)))
    q=(30,0,((2,0),(3,0),(3,2),(2,2)))
    assert not a._area_contacts([p,q],30,(0,0,3,2))['complete']


def test_no_boundary_geometry_scan_before_byte_admission(tmp_path):
    with pytest.raises(MemoryError):a.compile_access_reference({},memory_budget_bytes=1)
    with pytest.raises(ValueError):a.compile_access_reference({},memory_budget_bytes=2**30)
    p=tmp_path/'large'
    with p.open('wb') as f:f.truncate(5*2**20)
    with pytest.raises(ValueError):a.compile_access_reference({k:p for k in a.INPUT_NAMES},memory_budget_bytes=2**30)


def test_no_process_or_file_execution_when_parsing_script(tmp_path):
    script='import os\nos.system("must-not-run")\n'
    with pytest.raises(ValueError):a._script(script)
    assert list(tmp_path.iterdir())==[]


@pytest.fixture(scope='module')
def actual():
    path=os.environ.get('RFIC_ACCESS_SOURCE_INPUTS')
    if not path:
        pytest.skip('Exact retained source paths are supplied by the bounded source-control harness')
    inputs=json.loads(Path(path).read_text())
    return inputs,a.compile_access_reference(inputs,memory_budget_bytes=2**30)


def test_actual_full_source_removal_and_all_four_modes(actual):
    inputs,r=actual
    assert (r['original_polygon_count'],r['passive_polygon_count'],r['removed_compact_polygon_count'])==(2881,2722,159)
    assert r['exact_physical_removed_instance_multiset_verified']
    assert r['original_marker_revisions']['changed_layers']==[201,202]
    assert r['ports'][0]['bounds_um'][3]-r['ports'][0]['bounds_um'][0]==.5
    assert [p['source_layernum'] for p in r['ports']]==[201,202,203,204]
    assert [p['direction_vector'] for p in r['ports']]==[[0,0,1],[0,0,1],[-1,0,0],[1,0,0]]
    for p in r['ports']:
        assert len(p['endpoint_geometry'])==2
        assert p['endpoint_geometry'][0]['physical_patch_id'] != p['endpoint_geometry'][1]['physical_patch_id']
    assert len({row['physical_patch_id'] for p in r['ports'] for row in p['endpoint_geometry']})==8
    assert not any(r[k] for k in ('physical_qualification','native_execution_allowed','measured_BN_calibrated',
                                 'native_source_mode_equivalence_verified','reference_transfer_to_S1_qualified'))
    assert a.validate_access_reference(r,inputs,memory_budget_bytes=2**30)==r


@pytest.mark.parametrize('mutation',('direction','primitive','material','BN','qualification','prism'))
def test_forged_descriptor_rejected_by_complete_recompilation(actual,mutation):
    inputs,original=actual;r=deepcopy(original)
    if mutation=='direction':r['ports'][2]['direction_vector']=[1,0,0]
    elif mutation=='primitive':r['passive_polygon_roster'][0]['vertices_nm'][0][0]+=1
    elif mutation=='material':r['stack']['materials']['EPI']['Conductivity']=0
    elif mutation=='BN':r['BN_ownership']['BN_physical_reference']='invented'
    elif mutation=='prism':r['ports'][2]['bounds_um'][2]+=.1
    else:r['physical_qualification']=True
    with pytest.raises(ValueError):a.validate_access_reference(r,inputs,memory_budget_bytes=2**30)


def test_changed_model_equation_and_invented_BN_pin_refused(actual):
    _,r=actual;t=r['source_text']
    with pytest.raises(ValueError):a._bn_ownership(t['compact_lib'].replace('300+100*Nx','300+99*Nx'),t['pcell_py'])
    with pytest.raises(ValueError):a._bn_ownership(t['compact_lib'],t['pcell_py']+"\nMkPin(self,'BN',4,None,None)\n")
    b=r['BN_ownership'];assert b['elements'][0]['nodes']==b['elements'][1]['nodes']==['s1','bn']
    assert b['Nx10']==dict(Rsub_ohm=1300.,Csub_F=8e-15)


def test_changed_native_direction_and_boundaries_refused(actual):
    _,r=actual;s=r['source_text']['simulation_py']
    with pytest.raises(ValueError):a._script(s.replace("direction='-x'","direction='x'"))
    with pytest.raises(ValueError):a._script(s.replace("['PEC', 'PEC', 'PEC', 'PEC', 'PEC', 'MUR']","['PML_8']*6"))
    with pytest.raises(ValueError):a._script(s.replace('voltage=1','voltage=True'))


def test_explicit_stack_units_and_unique_native_elements_required(actual):
    _,r=actual;t=r['source_text']
    with pytest.raises(ValueError):a._stack(t['stack_xml'].replace('LengthUnit="um"','LengthUnit="mm"'))
    with pytest.raises(ValueError):a._bn_ownership(t['compact_lib']+'\n.subckt npn13G2 c b e bn\n.ends\n',t['pcell_py'])
    with pytest.raises(ValueError):a._bn_ownership(t['compact_lib'].replace("Rsub s1 bn R = '300+100*Nx'", "Rsub s1 bn R = '300+100*Nx'\nRsub s1 bn R = '300+100*Nx'"),t['pcell_py'])


def test_checkpoint_cancels_before_any_reader(actual):
    inputs,_=actual
    def stop():raise InterruptedError('original caller cancellation')
    with pytest.raises(InterruptedError):a.compile_access_reference(inputs,memory_budget_bytes=2**30,checkpoint=stop)


def test_finite_prism_dimensions_and_sourcework_identity(actual):
    _,r=actual
    # Independent constant-vector volume integral: source delivers -E.J*,
    # while the conjugate averaged line voltage is -E.d*length.
    E=(2+3j,-1+.25j,4-2j);I=.3-.7j
    for p in r['ports']:
        lo=p['bounds_um'][:3];hi=p['bounds_um'][3:];L=[(b-a)*1e-6 for a,b in zip(lo,hi)]
        axis=next(k for k,x in enumerate(p['direction_vector']) if x);sgn=p['direction_vector'][axis]
        A=p['transverse_area_um2']*1e-12
        volume=L[0]*L[1]*L[2]
        assert abs(A*L[axis]-volume)<=2e-15*volume
        voltage=-E[axis]*sgn*L[axis]
        source_power=-E[axis]*(I*sgn/A).conjugate()*volume
        assert abs(source_power-voltage*I.conjugate())<=2e-15*abs(source_power)
    # This is a normalization identity; it is not an implemented FE load or calibration.
