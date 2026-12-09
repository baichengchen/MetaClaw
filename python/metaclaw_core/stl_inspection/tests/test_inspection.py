import hashlib
import struct
import pytest

from metaclaw_core.stl_inspection import inspect_stl, assess_body_contract


def ascii_stl(faces, name="source"):
    lines = [f"solid {name}"]
    for face in faces:
        lines += ["facet normal 0 0 1", "outer loop"]
        lines += ["vertex " + " ".join(str(x) for x in point) for point in face]
        lines += ["endloop", "endfacet"]
    return ("\n".join(lines + [f"endsolid {name}"]) + "\n").encode()


def binary_stl(faces, *, header=b"", attr=0):
    return header.ljust(80, b"\0") + struct.pack("<I", len(faces)) + b"".join(struct.pack("<12fH", 0, 0, 1, *(x for p in face for x in p), attr) for face in faces)


def inspect(payload, **kw):
    return inspect_stl(payload, expected_sha256=hashlib.sha256(payload).hexdigest(), source_length_unit="mm", **kw)


def tetra(offset=(0, 0, 0)):
    v = [tuple(p[i]+offset[i] for i in range(3)) for p in [(0,0,0),(1,0,0),(0,1,0),(0,0,1)]]
    return [[v[i] for i in ids] for ids in [(0,2,1),(0,1,3),(1,2,3),(2,0,3)]]


QUAD = [[(0,0,0),(2,0,0),(2,1,0)], [(0,0,0),(2,1,0),(0,1,0)]]


@pytest.mark.parametrize("encode", [ascii_stl, binary_stl])
def test_closed_tetra_topology(encode):
    data=encode(tetra());before=bytes(data);r=inspect(data)
    assert r['triangle_topology_valid'] and r['facet_count']==4 and r['vertex_count']==4 and r['edge_count']==6
    assert r['source_surface_class']=='closed_surface_mesh' and r['boundary_edges']==0
    assert r['all_payload_consumed'] and not r['embedded_watertight_solid_verified'] and not r['self_intersections_checked']
    assert data==before and r['facets_removed']==0


def test_open_sheet_keeps_explicit_semantics_and_healing():
    r=inspect(ascii_stl(QUAD));assert r['triangle_topology_valid'] and r['boundary_edges']==4
    sheet=assess_body_contract(r,expected_object_types=['sheet'],expected_object_count=1,healing_requested=True)
    assert sheet['source_topology_eligible'] and sheet['healing_requested'] and sheet['native_body_type_and_count_verification_required']
    assert not sheet['healing_changes_authorized_by_this_inspection']
    solid=assess_body_contract(r,expected_object_types=['solid'],expected_object_count=1,healing_requested=False)
    assert solid['issues']==['open_surface_in_solid_only_contract']


def test_body_count_is_not_connected_component_count():
    r=inspect(ascii_stl(tetra()+tetra((3,0,0))))
    assert r['edge_connected_components']==2
    c=assess_body_contract(r,expected_object_types=['solid','sheet'],expected_object_count=1,healing_requested=False)
    assert c['source_topology_eligible'] and c['expected_object_count']==1
    assert c['native_body_type_and_count_verification_required']


def test_vertex_pinched_shells_rejected_despite_two_face_edges():
    faces=tetra()+[[tuple(-x for x in p) for p in face] for face in tetra()]
    r=inspect(ascii_stl(faces))
    assert r['boundary_edges']==0 and r['topology_defect_counts']['nonmanifold_edges']==0
    assert r['topology_defect_counts']['nonmanifold_vertices']==1 and not r['triangle_topology_valid']


def test_separate_ascii_blocks_do_not_weld_touching_vertices():
    other=[[tuple(-x for x in p) for p in face] for face in tetra()]
    r=inspect(ascii_stl(tetra(),'a')+ascii_stl(other,'b'))
    assert r['vertex_count']==8 and r['edge_connected_components']==2 and r['triangle_topology_valid']
    assert [b['name'] for b in r['solid_blocks']]==['a','b']


def test_coincident_faces_across_blocks_are_explicit():
    r=inspect(ascii_stl(QUAD,'a')+ascii_stl(QUAD,'b'))
    assert r['topology_defect_counts']['coincident_facets_across_blocks']==2 and not r['triangle_topology_valid']


def test_winding_duplicate_and_nonmanifold_are_distinct():
    reversed_one=tetra();reversed_one[0]=list(reversed(reversed_one[0]))
    r=inspect(ascii_stl(reversed_one));assert r['topology_defect_counts']['inconsistent_edge_winding']==3
    r=inspect(ascii_stl(tetra()+[tetra()[0]]));assert r['topology_defect_counts']['duplicate_facets']==1
    assert r['topology_defect_counts']['nonmanifold_edges']==3


def test_zero_area_uses_exact_decimal_arithmetic():
    flat=[[('0','0','0'),('0.1','0.1','0.1'),('0.3','0.3','0.3')]]
    r=inspect(ascii_stl(flat));assert r['topology_defect_counts']['zero_area_facets']==1
    thin=[[('1','0','0'),('1.00000000000000000001','0','0'),('1','1','0')]]
    r=inspect(ascii_stl(thin));assert r['vertex_count']==3 and r['triangle_topology_valid']
    assert r['bounds_source_units_exact']['upper'][0]=='1.00000000000000000001'


def test_zero_area_binary_rational_and_no_near_welding():
    r=inspect(binary_stl([[(0,0,0),(1,1,1),(2,2,2)]]));assert r['topology_defect_counts']['zero_area_facets']==1
    r=inspect(binary_stl([[(0,0,0),(1e-20,0,0),(0,1,0)]]));assert r['triangle_topology_valid']


def test_binary_solid_header_is_not_misclassified_ascii():
    r=inspect(binary_stl(tetra(),header=b'solid arbitrary binary header',attr=17))
    assert r['encoding']=='binary' and r['binary_attribute_word_counts']=={17:4}


@pytest.mark.parametrize("mutate", [lambda p:p[:-2],lambda p:p+b'garbage',lambda p:p[:80]+struct.pack('<I',999)+p[84:]])
def test_binary_payload_must_exactly_match_count(mutate):
    with pytest.raises(ValueError):inspect(mutate(binary_stl(tetra())))


@pytest.mark.parametrize("bad", [b'',b'solid a\nendsolid a\n',b'solid a\nendsolid b\n',b'solid a\nfacet normal 0 0 1\n',ascii_stl(QUAD).replace(b'vertex 0 0 0',b'vertex nan 0 0',1),ascii_stl(QUAD).replace(b'endloop',b'unknown',1),ascii_stl(QUAD)+b'extra\n',ascii_stl(QUAD).replace(b'endsolid source',b'endsolid wrong'),ascii_stl(QUAD).replace(b'vertex 0 0 0',b'vertex 1e999 0 0',1)])
def test_strict_ascii_grammar(bad):
    with pytest.raises(ValueError):inspect(bad)


def test_nonfinite_binary_rejected():
    with pytest.raises(ValueError,match='Nonfinite'):inspect(binary_stl([[(0,0,0),(float('inf'),0,0),(0,1,0)]]))


def test_hash_and_size_count_budgets():
    data=binary_stl(tetra())
    with pytest.raises(ValueError,match='SHA256'):inspect_stl(data,expected_sha256='0'*64,source_length_unit='mm')
    with pytest.raises(ValueError,match='byte budget'):inspect(data,max_bytes=20)
    with pytest.raises(ValueError,match='facet budget'):inspect(data,max_facets=3)
    with pytest.raises(ValueError,match='facet budget'):inspect(ascii_stl(tetra()),max_facets=3)
    with pytest.raises(ValueError,match='budget'):inspect(data,max_facets=True)


@pytest.mark.parametrize("types,count,heal", [([],1,False),(['solid','solid'],1,False),(['wire'],1,False),(['sheet'],0,False),(['sheet'],True,False),(['sheet'],1,1)])
def test_contract_requires_exact_types_and_booleans(types,count,heal):
    with pytest.raises(ValueError):assess_body_contract(inspect(ascii_stl(QUAD)),expected_object_types=types,expected_object_count=count,healing_requested=heal)


def test_units_explicit_and_unchanged():
    data=binary_stl(tetra());r=inspect_stl(data,expected_sha256=hashlib.sha256(data).hexdigest(),source_length_unit='m')
    assert r['source_unit_metres_exact']=='1' and r['bounds_source_units_exact']['upper']==['1']*3
    with pytest.raises(ValueError,match='unit'):inspect_stl(data,expected_sha256=hashlib.sha256(data).hexdigest(),source_length_unit='Auto')


def test_binary_fractional_bounds_are_exact_not_shortest_float_strings():
    r=inspect(binary_stl([[(0,0,0),(0.1,0,0),(0,0.2,0)]]))
    assert r['bounds_source_units_exact']['upper']==[
        '0.100000001490116119384765625',
        '0.20000000298023223876953125',
        '0',
    ]
