"""Sequential hole history, intermediate identities and strict source coverage."""
import copy
import hashlib
import pytest
from simulation.adapters.hfss_construction import saved_planar as m
from test_hfss_construction_saved_planar_holes import block, topology, recipe, part


@pytest.fixture
def two_holes():
    outer = [['0','0','0'],['5','0','0'],['5','5','0'],['0','5','0']]
    holes = [[['1','1','0'],['1','2','0'],['2','2','0'],['2','1','0']],
             [['3','3','0'],['3','4','0'],['4','4','0'],['4','3','0']]]
    plan = {'schema':m.planar_protocol.PLAN_SCHEMA,'encoding':m.planar_protocol.ENCODING,'hole_count':2,'outer_loop_index':0,'loops':[
        {'role':'outer','points_model_decimal':outer,'perimeter_source_decimal':'20'}]+[
        {'role':'hole','points_model_decimal':h,'perimeter_source_decimal':'4'} for h in holes],
        'model_unit':'mm','source_uncertainty_model_decimal':'1e-7','source_to_model_scale_decimal':'1',
        'bounds_model_decimal':['0','0','0','5','5','0'],'area_model_decimal':'23','asset_sha256':'a'*64}
    vertices = [{'vertex_id':11+i,'coordinates':p} for i,p in enumerate(outer)]
    edges = [{'edge_id':7+i,'vertex_ids':[11+i,11+(i+1)%4],'native_length':'5'} for i in range(4)]
    subtracts = []; tools = []
    for index, h in enumerate(holes):
        poly, body, original_edge, original_vertex, cover, face = [(17,18,19,23,27,28),(29,30,31,35,39,40)][index]
        operation, edge, vertex, previous = [(41,42,46,15),(50,51,55,41)][index]
        vertices += [{'vertex_id':vertex+i,'coordinates':p} for i,p in enumerate(h)]
        edges += [{'edge_id':edge+i,'vertex_ids':[vertex+i,vertex+(i+1)%4],'native_length':'1'} for i in range(4)]
        vtext = '\n'.join(block('Vertex',f"ID={vertex+i}\nVtPos({','.join(p)})") for i,p in enumerate(h))
        etext = '\n'.join(block('Edge',f"ID={edge+i}\nEdgeFaces(16)\nEdgeMidPoint({','.join(str((float(a)+float(b))/2) for a,b in zip(h[i],h[(i+1)%4]))})\n"+
            block('EdTolVts','\n'.join('TolVt('+','.join(p)+',5e-7)' for p in (h[i],h[(i+1)%4])))) for i in range(4))
        helper = block('GeomTopolBasedOperationIdentityHelper',block('NewVertices',vtext)+'\n'+block('NewEdges',etext))
        subtracts.append(block('Operation',f"OperationType='Substract'\nID={operation}\nParentPartID=6\nIsSuppressed=false\nBlankOperation={previous}\nNumToolOperations=1\nToolOperations({cover})\n"+
            block('SubtractParameters',f'KeepOriginals=false\nTurnOnNBodyBoolean=false\nBlankPart=6\nNumToolParts=1\nToolParts({body})')+'\n'+
            block('OperationIdentity',f'NumNewFaces=0\nNumNewEdges=4\nNumNewVertices=4\nStartEdgeID={edge}\nStartVertexID={vertex}\n'+topology(8+index*4,2+index)+'\n'+helper)))
        tools.append(part('sheet_hole_'+str(index),recipe(list(reversed(h)),poly=poly,body=body,
            edge=original_edge,vertex=original_vertex,cover=cover,face=face)))
    blank = part('sheet',recipe(outer,poly=5,body=6,edge=7,vertex=11,cover=15,face=16)+'\n'+'\n'.join(subtracts))
    content = block('ToplevelParts',blank)+'\n'+block('OperandParts','\n'.join(tools))
    for name in ('GeometryOperations','GeometryCore','ModelSetup'): content=block(name,content)
    payload = block('AnsoftProject',block('HFSSModel',"Name='Model'\n"+content)).encode()
    fresh = {'schema':m.planar_protocol.READBACK_SCHEMA,'encoding':m.planar_protocol.ENCODING,'assignment':'sheet','object_type':'sheet','object_id':6,'face_ids':[16],
        'plan_sha256':m.planar_protocol.digest(plan),
        'asset_sha256':'a'*64,'source_model_unit':'mm','native_model_unit':'mm',
        'native_vertices':vertices,'native_edges':edges,'native_bounds':plan['bounds_model_decimal'],'native_area':'23',
        'allow_source_uncertainty_contractions':False,'source_original_geometry_preserved':True,
        'source_vertex_roster_preserved':True,'native_kernel_contraction_observed':False,'source_uncertainty_contractions':None}
    return payload, plan, fresh


def verify(case):
    payload, plan, fresh = case
    return m.verify_saved_strict_two_hole_sheet(payload,expected_sha256=hashlib.sha256(payload).hexdigest(),
        design_name='Model',assignment='sheet',plan=plan,fresh_readback=fresh)


def test_two_sequential_holes_preserve_every_source_vertex(two_holes):
    before = copy.deepcopy(two_holes); result = verify(two_holes)
    assert result['saved_two_hole_subtraction_recipe_verified'] and result['strict_original_vertices']
    assert result['saved_input_line_segments'] == 12
    assert [s['total_vertices'] for s in result['sequential_subtractions']] == [8,12]
    assert not result['native_endpoint_polygon_check']['contractions']
    assert not result['continuous_native_edge_shape_verified'] and not result['training_admitted']
    assert two_holes == before


@pytest.mark.parametrize('old,new',[
    (b'BlankOperation=41',b'BlankOperation=15'),
    (b'ToolOperations(39)',b'ToolOperations(27)'),
    (b'ToolParts(30)',b'ToolParts(18)'),
    (b'NumLoops=3',b'NumLoops=2'),
    (b'NumLoops=2',b'NumLoops=3'),
    (b'StartEdgeID=51',b'StartEdgeID=42'),
    (b'VtPos(3,3,0)',b'VtPos(1,1,0)'),
    (b'EdgeFaces(16)',b'EdgeFaces(28)'),
    (b'TolVt(3,3,0,5e-7)',b'TolVt(3,3.0001,0,5e-7)'),
    (b'KeepOriginals=false',b'KeepOriginals=true'),
    (b"SegmentType='Line'",b"SegmentType='Arc'"),
    (b"Name='sheet_hole_1'",b"Name='sheet_hole_0'"),
])
def test_corrupted_saved_intermediate_history_is_rejected(two_holes,old,new):
    payload,plan,fresh = two_holes
    assert old in payload
    with pytest.raises((ValueError,KeyError)):
        verify((payload.replace(old,new,1),plan,fresh))


@pytest.mark.parametrize('change',['policy','source_hash','lost_vertex','duplicate_vertex','bridge_holes','area','bounds','wrong_hole'])
def test_changed_final_native_evidence_is_rejected(two_holes,change):
    _,_,fresh = two_holes
    if change == 'policy': fresh['allow_source_uncertainty_contractions'] = True
    if change == 'source_hash': fresh['plan_sha256'] = '0'*64
    if change == 'lost_vertex': fresh['native_vertices'].pop()
    if change == 'duplicate_vertex': fresh['native_vertices'].append(copy.deepcopy(fresh['native_vertices'][-1]))
    if change == 'bridge_holes': fresh['native_edges'][-1]['vertex_ids'] = [58,46]
    if change == 'area': fresh['native_area'] = '24'
    if change == 'bounds': fresh['native_bounds'][-2] = '6'
    if change == 'wrong_hole':
        # The same union of final points cannot conceal swapped intermediate holes.
        for row in fresh['native_vertices'][4:8]: row['coordinates']=[str(float(x)+2) if k<2 else x for k,x in enumerate(row['coordinates'])]
        for row in fresh['native_vertices'][8:]: row['coordinates']=[str(float(x)-2) if k<2 else x for k,x in enumerate(row['coordinates'])]
    with pytest.raises((ValueError,KeyError)):
        verify(two_holes)
