"""Observed CAD3 Line/CoverLines grammar; no native process or local data needed."""
import copy
import hashlib
import pytest
from simulation.adapters.hfss_construction import saved_planar as m


def block(name, content):
    return f"$begin '{name}'\n{content}\n$end '{name}'"


@pytest.fixture
def case():
    points = [['-.003', '-.011', '0'], ['.003', '-.011', '0'], ['.003', '.011', '0'], ['-.003', '.011', '0']]
    plan = {'schema':m.planar_protocol.PLAN_SCHEMA,'encoding':m.planar_protocol.ENCODING,'hole_count': 0, 'loops': [{'points_model_decimal': points, 'perimeter_source_decimal': '.056'}],
            'model_unit': 'mm', 'source_uncertainty_model_decimal': '1e-7', 'source_to_model_scale_decimal': '1',
            'bounds_model_decimal': ['-.003', '-.011', '0', '.003', '.011', '0'],
            'area_model_decimal': '.000132', 'asset_sha256': 'a'*64}
    pp = block('PolylinePoints', '\n'.join(block('PLPoint', '\n'.join(f"{axis}='{v}mm'" for axis,v in zip('XYZ',point))) for point in points+[points[0]]))
    segments = block('PolylineSegments', '\n'.join(block('PLSegment', f"SegmentType='Line'\nStartIndex={i}\nNoOfPoints=2") for i in range(4)))
    params = block('PolylineParameters', 'IsPolylineClosed=true\n'+pp+'\n'+segments+'\n'+block('PolylineXSection', "XSectionType='None'"))
    poly = block('Operation', "OperationType='Polyline'\nID=5\nReferenceCoordSystemID=1\nParentPartID=6\nIsSuppressed=false\n"+params+'\n'+block('OperationIdentity', 'BodyID=6\nStartEdgeID=7\nStartVertexID=11\nNumNewFaces=0\nNumNewEdges=4\nNumNewVertices=4'))
    topology = block('Topology', 'NumFaces=1\nNumLoops=1\nNumEdges=4\nNumVertices=4\nNumWires=0')
    cover = block('Operation', "OperationType='CoverLines'\nID=15\nParentPartID=6\nParentOperationID=5\nIsSuppressed=false\n"+block('LocalOperationParameters','LocalOpPart=6')+'\n'+block('OperationIdentity', 'StartFaceID=16\nNumNewFaces=1\nNumNewEdges=0\nNumNewVertices=0\n'+topology))
    part = block('GeometryPart', block('Attributes', "Name='sheet'\nPartCoordinateSystem=1")+'\n'+block('Operations', poly+'\n'+cover))
    content = part
    for name in reversed(('ModelSetup','GeometryCore','GeometryOperations','ToplevelParts')): content = block(name, content)
    data = block('AnsoftProject', block('HFSSModel', "Name='Model'\n"+content)).encode()
    fresh = {'schema':m.planar_protocol.READBACK_SCHEMA,'encoding':m.planar_protocol.ENCODING,'assignment':'sheet', 'object_type':'sheet', 'object_id':6,'face_ids':[16],
        'plan_sha256':m.planar_protocol.digest(plan),
        'asset_sha256':'a'*64,'source_model_unit':'mm','native_model_unit':'mm',
        'native_vertices':[{'vertex_id':i+11,'coordinates':p} for i,p in enumerate(points)],
        'native_edges':[{'edge_id':i+7,'vertex_ids':[i+11,(i+1)%4+11], 'native_length':['.006','.022','.006','.022'][i]} for i in range(4)],
        'native_bounds':plan['bounds_model_decimal'],'native_area':'.000132'}
    return data, plan, fresh


def verify(case, digest=None, name='sheet', design='Model'):
    data, plan, fresh = case
    return m.verify_saved_line_sheet(data, expected_sha256=digest or hashlib.sha256(data).hexdigest(),
        design_name=design, assignment=name, plan=plan, fresh_readback=fresh)


def test_line_history_scope_and_inputs_preserved(case):
    before = copy.deepcopy(case)
    result = verify(case)
    assert result['saved_line_history_verified'] and result['fresh_endpoint_connectivity_area_agreement']
    assert result['native_kernel_curve_type_independently_observed'] is False
    assert result['native_face_orientation_verified'] is False
    assert result['native_calls'] is False and result['training_admitted'] is False
    assert case == before


@pytest.mark.parametrize('before,after', [
    (b"SegmentType='Line'",b"SegmentType='Arc'"),
    (b'StartIndex=0',b'StartIndex=1'), (b'NoOfPoints=2',b'NoOfPoints=3'),
    (b"X='.003mm'",b"X='.00301mm'"), (b'IsPolylineClosed=true',b'IsPolylineClosed=false'),
    (b"XSectionType='None'",b"XSectionType='Circle'"),
    (b'LocalOpPart=6',b'LocalOpPart=8'), (b'ParentOperationID=5',b'ParentOperationID=8'),
    (b'NoOfPoints=2',b'NoOfPoints=2\nNoOfPoints=3'),
    (b"$end 'PolylineSegments'",b"$end 'wrong'"),
    (b'NumNewEdges=0',b'NumNewEdges=1'), (b'PartCoordinateSystem=1',b'PartCoordinateSystem=2'),
])
def test_saved_geometry_corruption_rejected(case,before,after):
    data,plan,fresh=case
    assert before in data
    with pytest.raises(ValueError): verify((data.replace(before,after,1),plan,fresh))


@pytest.mark.parametrize('change', ['sha','assignment','design','plan','unit','vertex','edge','area','body','hole'])
def test_binding_and_fresh_geometry_mismatch_rejected(case,change):
    data,plan,fresh=case
    if change=='sha':
        with pytest.raises(ValueError):verify(case,digest='f'*64)
        return
    if change=='assignment':
        with pytest.raises(ValueError):verify(case,name='another')
        return
    if change=='design':
        with pytest.raises(ValueError):verify(case,design='Another')
        return
    if change=='plan':fresh['plan_sha256']='f'*64
    elif change=='unit':fresh['native_model_unit']='meter'
    elif change=='vertex':fresh['native_vertices'][0]['coordinates'][0]='-.004'
    elif change=='edge':fresh['native_edges'][0]['vertex_ids']=[11,13]
    elif change=='area':fresh['native_area']='.0002'
    elif change=='body':fresh['object_id']=9
    elif change=='hole':
        plan['hole_count']=1
        fresh['plan_sha256']=m.planar_protocol.digest(plan)
    with pytest.raises(ValueError):verify((data,plan,fresh))


def test_attachment_does_not_override_geometry(case):
    data,plan,fresh=case
    verify((data+b"\n$begin 'AllReferencedFilesForProject'\n\x00\xff\nSegmentType='Arc'",plan,fresh))


def test_second_direct_hfss_design_rejected(case):
    data,plan,fresh=case
    data=data.replace(b"$end 'AnsoftProject'",b"$begin 'HFSSModel'\nName='Other'\n$end 'HFSSModel'\n$end 'AnsoftProject'")
    with pytest.raises(ValueError):verify((data,plan,fresh))


@pytest.mark.parametrize('notes', [b'Notes=$begin_cdata$ $end_cdata$', b"Notes=$begin_cdata$\n$begin 'GeometryPart'\nSegmentType='Arc'\n$end 'GeometryPart'\n$end_cdata$"])
def test_non_geometry_native_notes_do_not_affect_history(case, notes):
    data,plan,fresh=case
    verify((data.replace(b"Name='Model'",b"Name='Model'\n"+notes),plan,fresh))


def test_geometry_cdata_is_not_interpreted_as_properties(case):
    data,plan,fresh=case
    data=data.replace(b"SegmentType='Line'",b"Notes=$begin_cdata$ SegmentType='Line' $end_cdata$",1)
    with pytest.raises(ValueError):verify((data,plan,fresh))
