from copy import deepcopy
import math
import struct
from types import SimpleNamespace
import pytest
from simulation.adapters.hfss_construction.stl_facets import repair
from simulation.adapters.hfss_construction import stl_recovery as r

A=(0.,0.,0.);B=(2.,0.,0.);C=(0.,2.,0.);D=(0.,0.,2.);M=(1.,0.,0.)
TETRA=[[A,C,B],[A,M,D],[M,B,D],[A,D,C],[B,C,D],[A,M,B]]


def binary(triangles=TETRA):
    return b'test'.ljust(80,b' ')+struct.pack('<I',len(triangles))+b''.join(
        struct.pack('<12fH',0,0,1,*[v for p in t for v in p],0) for t in triangles)


def test_exact_subdivision_preserves_original_vertices_and_oriented_areas():
    raw=binary();candidate,plan=repair(raw)
    assert raw==binary() and len(candidate)==84+50*6
    assert plan['removed_exact_zero_area_facets']==[5]
    assert len(plan['subdivision_steps'])==1
    assert plan['candidate_triangle_count']==6
    assert plan['all_source_triangle_oriented_areas_conserved_exactly'] is True
    assert plan['all_candidate_vertices_from_source'] is True
    assert plan['all_edges_two_opposite_incident_faces'] is True
    import json
    assert json.loads(json.dumps(plan))==plan
    assert repair(candidate)[0]==candidate


@pytest.mark.parametrize('raw',[b'',binary()[:-1],binary()+b'extra',binary([[A,B,C]]),binary([[A,B,C],[C,B,A],[A,B,C]])])
def test_unclosed_or_malformed_source_is_rejected(raw):
    with pytest.raises(ValueError): repair(raw)


def test_nonfinite_and_attributes_are_rejected():
    for offset,fmt,value in [(84,'<f',float('nan')),(84+48,'<H',1)]:
        raw=bytearray(binary());struct.pack_into(fmt,raw,offset,value)
        with pytest.raises(ValueError): repair(bytes(raw))


class Editor:
    def __init__(self,plan):
        self.triangles=[[tuple(p) for p in x['vertices']] for x in plan['candidate_triangles']]
        self.points=sorted({p for t in self.triangles for p in t})
        self.edges=sorted({tuple(sorted((self.points.index(a),self.points.index(b))))
            for t in self.triangles for a,b in zip(t,t[1:]+t[:1])})
    def GetModelUnits(self): return 'mm'
    def GetFaceIDs(self,name): return list(range(len(self.triangles)))
    def GetFaceCenter(self,face): return [sum(p[i] for p in self.triangles[face])/3 for i in range(3)]
    def GetEdgeIDsFromFace(self,face):
        t=self.triangles[face]
        return [self.edges.index(tuple(sorted((self.points.index(a),self.points.index(b))))) for a,b in zip(t,t[1:]+t[:1])]
    def GetVertexIDsFromEdge(self,edge): return self.edges[edge]
    def GetVertexPosition(self,v): return self.points[int(v)]
    def GetEdgeLength(self,e): return math.dist(*(self.points[v] for v in self.edges[e]))
    def GetFaceArea(self,f):
        a,b,c=self.triangles[f];u=[b[i]-a[i] for i in range(3)];v=[c[i]-a[i] for i in range(3)]
        return math.sqrt(sum(x*x for x in (u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0])))/2


def binding():
    _,plan=repair(binary())
    return {'model_unit':'mm','position_budget':r.TOLERANCE,'plan':plan}


def test_complete_native_faces_match_independent_source_triangles():
    b=binding();proof=r.verify_native(Editor(b['plan']),b,['mesh'])
    assert proof['verified'] and proof['face_count']==6 and proof['source_facet_multiset_preserved']
    assert proof['native_faces_planar'] and not proof['native_face_orientation_verified']


@pytest.mark.parametrize('mutation',['missing_face','vertex_displacement','curved_edge','wrong_area','nonplanar','units','duplicate_body'])
def test_native_geometry_changes_fail_closed(mutation):
    b=binding();e=Editor(b['plan']);names=['mesh']
    if mutation=='missing_face': e.GetFaceIDs=lambda name:[0,1,2,3,4]
    if mutation=='vertex_displacement': e.GetVertexPosition=lambda v:(100,100,100)
    if mutation=='curved_edge': e.GetEdgeLength=lambda edge:10
    if mutation=='wrong_area': e.GetFaceArea=lambda face:123
    if mutation=='nonplanar': e.GetFaceCenter=lambda face:None
    if mutation=='units': e.GetModelUnits=lambda:'m'
    if mutation=='duplicate_body': names=['mesh','mesh']
    with pytest.raises((ValueError,TypeError)): r.verify_native(e,b,names)


def test_unselected_route_is_inert_and_other_source_cannot_opt_in():
    assert r.prepare_nodes({},None,None,backend=None)=={}
    with pytest.raises(ValueError): r.prepare_nodes({},None,{'source_id':'another','node_id':r.NODE},backend=None)


def test_reopen_dispatch_keeps_unknown_alternate_receipts_blocked():
    from simulation.adapters.hfss_construction.planar_bridge import verify_reopened
    with pytest.raises(RuntimeError): verify_reopened(None,[{'import_registration':{'alternate_construction':{}}}])
    with pytest.raises(RuntimeError): verify_reopened(None,[{'import_registration':{'alternate_construction':{'stl_facet_binding':{}}}}])


def test_importer_disables_healing_and_never_writes_original(tmp_path):
    original=tmp_path/'original.stl';original.write_bytes(binary());b=binding()
    b.update(node_id=r.NODE,asset_path=str(original))
    calls=[];model=SimpleNamespace(oeditor=Editor(b['plan']))
    model.import_3d_cad=lambda path,**kw: calls.append((path,kw)) or True
    backend=SimpleNamespace(strict_modeler_object_inventory=lambda m,stage: [] if stage.endswith('before') else ['mesh'])
    importer=r.make_importer(b,tmp_path,backend=backend)
    options={'healing':False,'reduce_stl':False,'merge_planar_faces':False,'input_file_unit':'mm'}
    proof=importer(SimpleNamespace(modeler=model),{'id':r.NODE},original,options)
    assert proof['verified'] and original.read_bytes()==binary() and len(calls)==1
    assert (tmp_path/'source-facet-repaired.stl').read_bytes()==repair(binary())[0]
    with pytest.raises(ValueError): importer(None,{'id':r.NODE},original,{**options,'healing':True})
