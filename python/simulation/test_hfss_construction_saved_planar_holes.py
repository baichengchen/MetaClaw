"""Observed CAD5 Substract grammar and independent source/chord regressions."""
import copy
import hashlib
import pytest
from simulation.adapters.hfss_construction import saved_planar as m


def block(name, text):
    return f"$begin '{name}'\n{text}\n$end '{name}'"


def topology(count, loops=1):
    return block('Topology',f'NumFaces=1\nNumLoops={loops}\nNumWires=0\nNumEdges={count}\nNumVertices={count}')


def recipe(points, *, poly, body, edge, vertex, cover, face):
    count=len(points)
    pp=block('PolylinePoints','\n'.join(block('PLPoint','\n'.join(f"{axis}='{value}mm'" for axis,value in zip('XYZ',p))) for p in points+[points[0]]))
    segments=block('PolylineSegments','\n'.join(block('PLSegment',f"SegmentType='Line'\nStartIndex={i}\nNoOfPoints=2") for i in range(count)))
    params=block('PolylineParameters','IsPolylineClosed=true\n'+pp+'\n'+segments+'\n'+block('PolylineXSection',"XSectionType='None'"))
    p=block('Operation',f"OperationType='Polyline'\nID={poly}\nReferenceCoordSystemID=1\nParentPartID={body}\nIsSuppressed=false\n"+params+'\n'+
        block('OperationIdentity',f'BodyID={body}\nNumNewFaces=0\nNumNewEdges={count}\nNumNewVertices={count}\nStartEdgeID={edge}\nStartVertexID={vertex}'))
    c=block('Operation',f"OperationType='CoverLines'\nID={cover}\nParentPartID={body}\nIsSuppressed=false\nParentOperationID={poly}\n"+
        block('LocalOperationParameters',f'LocalOpPart={body}')+'\n'+block('OperationIdentity',f'NumNewFaces=1\nNumNewEdges=0\nNumNewVertices=0\nStartFaceID={face}\n'+topology(count)))
    return p+'\n'+c


def part(name, operations):
    return block('GeometryPart',block('Attributes',f"Name='{name}'\nPartCoordinateSystem=1")+'\n'+block('Operations',operations))


@pytest.fixture
def hole_case(request):
    contracted=getattr(request,'param',True)
    outer=[['0','0','0'],['3','0','0'],['3','3','0'],['0','3','0']]
    hole=[['1','1','0'],['1','2','0'],['2','2','0'],['2','1','0']]
    if contracted:hole.append(['1.5','1','0'])
    plan={'schema':m.planar_protocol.PLAN_SCHEMA,'encoding':m.planar_protocol.ENCODING,'hole_count':1,'outer_loop_index':0,'loops':[
        {'role':'outer','points_model_decimal':outer,'perimeter_source_decimal':'12'},
        {'role':'hole','points_model_decimal':hole,'perimeter_source_decimal':'4'}],
        'model_unit':'mm','source_uncertainty_model_decimal':'1e-7','source_to_model_scale_decimal':'1',
        'bounds_model_decimal':['0','0','0','3','3','0'],'area_model_decimal':'8','asset_sha256':'a'*64}
    vertices=[{'vertex_id':11+i,'coordinates':p} for i,p in enumerate(outer)]
    vertices += [{'vertex_id':36+i,'coordinates':p} for i,p in enumerate(hole[:4])]
    edges=[{'edge_id':7+i,'vertex_ids':[11+i,11+(i+1)%4],'native_length':'3'} for i in range(4)]
    edges += [{'edge_id':32+i,'vertex_ids':[36+i,36+(i+1)%4],'native_length':'1'} for i in range(4)]
    fresh={'schema':m.planar_protocol.READBACK_SCHEMA,'encoding':m.planar_protocol.ENCODING,'assignment':'sheet','object_type':'sheet','object_id':6,'face_ids':[16],
        'plan_sha256':m.planar_protocol.digest(plan),
        'asset_sha256':'a'*64,'source_model_unit':'mm','native_model_unit':'mm','native_vertices':vertices,
        'native_edges':edges,'native_bounds':plan['bounds_model_decimal'],'native_area':'8',
        'allow_source_uncertainty_contractions':contracted,'source_original_geometry_preserved':not contracted,
        'source_vertex_roster_preserved':not contracted,'native_kernel_contraction_observed':contracted,
        'source_uncertainty_contractions':None if not contracted else {'fixture_contract':True}}
    vtext='\n'.join(block('Vertex',f"ID={36+i}\nVtPos({','.join(p)})") for i,p in enumerate(hole[:4]))
    etext='\n'.join(block('Edge',f"ID={32+i}\nEdgeFaces(16)\nEdgeMidPoint({','.join(str((float(a)+float(b))/2) for a,b in zip(hole[i],hole[(i+1)%4]))})\n"+
        block('EdTolVts','\n'.join('TolVt('+','.join(p)+',5e-7)' for p in (hole[i],hole[(i+1)%4])))) for i in range(4))
    helper=block('GeomTopolBasedOperationIdentityHelper',block('NewVertices',vtext)+'\n'+block('NewEdges',etext))
    subtract=block('Operation',"OperationType='Substract'\nID=31\nParentPartID=6\nIsSuppressed=false\nBlankOperation=15\nNumToolOperations=1\nToolOperations(29)\n"+
        block('SubtractParameters','KeepOriginals=false\nTurnOnNBodyBoolean=false\nBlankPart=6\nNumToolParts=1\nToolParts(18)')+'\n'+
        block('OperationIdentity','NumNewFaces=0\nNumNewEdges=4\nNumNewVertices=4\nStartEdgeID=32\nStartVertexID=36\n'+topology(8,2)+'\n'+helper))
    blank=part('sheet',recipe(outer,poly=5,body=6,edge=7,vertex=11,cover=15,face=16)+'\n'+subtract)
    tool=part('sheet_hole_0',recipe(list(reversed(hole)),poly=17,body=18,edge=19,vertex=24,cover=29,face=30))
    content=block('ToplevelParts',blank)+'\n'+block('OperandParts',tool)
    for name in ('GeometryOperations','GeometryCore','ModelSetup'):content=block(name,content)
    data=block('AnsoftProject',block('HFSSModel',"Name='Model'\n"+content)).encode()
    return data,plan,fresh


def verify(case):
    data,plan,fresh=case
    return m.verify_saved_hole_sheet(data,expected_sha256=hashlib.sha256(data).hexdigest(),
        design_name='Model',assignment='sheet',plan=plan,fresh_readback=fresh)


def test_saved_hole_recipe_and_contraction_scope(hole_case):
    before=copy.deepcopy(hole_case);result=verify(hole_case)
    assert result['saved_source_line_history_verified'] and result['saved_hole_subtraction_recipe_verified']
    assert result['saved_input_line_segments']==9
    assert result['native_endpoint_polygon_check']['removed_source_indices']==[8]
    assert result['source_original_geometry_preserved'] is False
    assert result['native_kernel_curve_type_independently_observed'] is False
    assert result['continuous_native_edge_shape_verified'] is False
    assert result['native_face_orientation_verified'] is False and result['training_admitted'] is False
    assert hole_case==before


@pytest.mark.parametrize('old,new',[
    (b'ToolParts(18)',b'ToolParts(19)'),(b'ToolOperations(29)',b'ToolOperations(15)'),
    (b'KeepOriginals=false',b'KeepOriginals=true'),(b'BlankOperation=15',b'BlankOperation=5'),
    (b"OperationType='Substract'",b"OperationType='Unite'"),
    (b"SegmentType='Line'",b"SegmentType='Arc'"),(b"X='1.5mm'",b"X='1.5001mm'"),
    (b'NumLoops=2',b'NumLoops=1'),(b'StartVertexID=36',b'StartVertexID=35'),
    (b'VtPos(1,1,0)',b'VtPos(1,1.01,0)'),(b'EdgeFaces(16)',b'EdgeFaces(30)'),
    (b'EdgeMidPoint(1.0,1.5,0.0)',b'EdgeMidPoint(1.0,1.6,0.0)'),
    (b'ToolParts(18)',b'ToolParts(18)\nToolParts(18)'),
    (b'ToolParts(18)',b'ToolParts(foo)'),
    (b'TolVt(1,1,0,5e-7)',b'TolVt(1,1.0000002,0,5e-7)'),
])
def test_changed_saved_hole_evidence_rejected(hole_case,old,new):
    data,plan,fresh=hole_case;assert old in data
    with pytest.raises((ValueError,KeyError)):verify((data.replace(old,new,1),plan,fresh))


@pytest.mark.parametrize('change',['vertex','duplicate_vertex','edge','duplicate_edge','area','bounds','source_claim','policy','source_hash','unit'])
def test_changed_fresh_hole_evidence_rejected(hole_case,change):
    _,_,fresh=hole_case
    if change=='vertex':fresh['native_vertices'][-1]['coordinates'][0]='2.01'
    elif change=='duplicate_vertex':fresh['native_vertices'].append(copy.deepcopy(fresh['native_vertices'][-1]))
    elif change=='edge':fresh['native_edges'][-1]['vertex_ids']=[39,11]
    elif change=='duplicate_edge':fresh['native_edges'].append(copy.deepcopy(fresh['native_edges'][-1]))
    elif change=='area':fresh['native_area']='9'
    elif change=='bounds':fresh['native_bounds']=['0','0','0','4','3','0']
    elif change=='source_claim':fresh['source_original_geometry_preserved']=True
    elif change=='policy':fresh['allow_source_uncertainty_contractions']=False
    elif change=='source_hash':fresh['plan_sha256']='f'*64
    elif change=='unit':fresh['native_model_unit']='meter'
    with pytest.raises((ValueError,KeyError)):verify(hole_case)


@pytest.mark.parametrize('hole_case',[False],indirect=True)
def test_strict_hole_recipe_keeps_native_policy_and_every_vertex(hole_case):
    payload,plan,fresh=hole_case;before=copy.deepcopy(hole_case)
    result=m.verify_saved_strict_hole_sheet(payload,expected_sha256=hashlib.sha256(payload).hexdigest(),
        design_name='Model',assignment='sheet',plan=plan,fresh_readback=fresh)
    assert result['strict_original_vertices'] and result['source_original_geometry_preserved']
    assert result['native_endpoint_polygon_check']['source_vertex_count']==result['native_endpoint_polygon_check']['native_vertex_count']==8
    assert not result['native_endpoint_polygon_check']['removed_source_indices'] and result['construction_adaptation'] is None
    assert not result['continuous_native_edge_shape_verified'] and not result['training_admitted']
    assert hole_case==before and fresh['allow_source_uncertainty_contractions'] is False


def test_strict_hole_rejects_contracted_receipt_and_forged_flags(hole_case):
    payload,plan,fresh=hole_case
    def check():return m.verify_saved_strict_hole_sheet(payload,expected_sha256=hashlib.sha256(payload).hexdigest(),
        design_name='Model',assignment='sheet',plan=plan,fresh_readback=fresh)
    with pytest.raises(ValueError,match='no-contraction'):check()
    fresh.update(allow_source_uncertainty_contractions=False,source_vertex_roster_preserved=True,
        native_kernel_contraction_observed=False,source_uncertainty_contractions=None)
    with pytest.raises(ValueError,match='cannot contract'):check()
