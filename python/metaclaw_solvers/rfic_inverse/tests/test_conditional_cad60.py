"""Source-bound input and pure mock OCC contributor-map controls; no CAD calls."""
from copy import deepcopy
import gzip
import json
import math
import os
from pathlib import Path

import pytest

from metaclaw_solvers.rfic_inverse import conditional_cad60 as subject
from metaclaw_solvers.rfic_inverse.conditional_interface60 import compile_conditional_interface
from metaclaw_solvers.rfic_inverse.conditional_material_contacts60 import compile_contact_contract


@pytest.fixture(scope='module')
def actual():
    with gzip.open(Path(__file__).parent/'fixtures/conditional_s1_source.json.gz','rt',encoding='utf-8') as f:scene=json.load(f)
    descriptor=compile_conditional_interface(scene)
    contract=compile_contact_contract(descriptor,scene,frequency_hz=60e9)
    return scene,descriptor,contract


def test_actual_complete_input_roster_and_unchanged_radiation_domain(actual):
    scene,descriptor,contract=actual;before=deepcopy(contract)
    record=subject.compile_fragment_inputs(contract,descriptor,scene)
    entries=record['ordered_inputs']
    assert len(entries)==301
    assert [p['kind'] for p in entries]==['domain']+['conductor']*241+['background']*17+['cap']*26+['source']*16
    assert record['boundary']==scene['domain'] and record['boundary']['boundary']=='radiation'
    assert entries[0]['bounds_um']==[-1300.,-1300.,-1453.75,1540.,1480.,1466.1303]
    assert len(record['conductor_unions'])==167
    assert sum(len(g['disjoint_boxes_um']) for g in record['conductor_unions'])==299
    for row,original in zip(entries[1:242],contract['primitive_provenance']):
        assert row['id']==original['id'] and row['bounds_um']==original['bounds_um']
    for row,original in zip(entries[-16:],descriptor['ports']):
        assert row['corners_um']==original['aperture_um']
        assert row['integration_line_um']==original['integration_line_um']
        assert (row['negative_contact'],row['positive_contact'])==(original['negative_node'],original['positive_node'])
        assert subject._rectangle_area(row['corners_um'])>0
    assert contract==before
    assert not record['meshing_executed'] and not record['physical_qualification']
    output=os.environ.get('CONDITIONAL_CAD_OUTPUT')
    if output:
        with (Path(output)/'actual-s1-cad-inputs.json').open('x',encoding='utf-8') as f:json.dump(record,f,indent=2)


@pytest.mark.parametrize('change',['original','primitive','source','material'])
def test_input_recomputation_rejects_forgery_before_cad(actual,change):
    scene,descriptor,contract=actual;c=deepcopy(contract);s=deepcopy(scene)
    if change=='original':s['candidate_id']='wrong'
    if change=='primitive':c['primitive_provenance'][0]['bounds_um'][0]+=.01
    if change=='source':c['sources'][-1]['negative_contact']='other'
    if change=='material':c['primitive_provenance'][0]['material']['sigma_S_m']*=2
    with pytest.raises(ValueError):subject.compile_fragment_inputs(c,descriptor,s)


def mock():
    material=dict(role='conductor',epsilon_F_m=1.,mu_H_m=1.,sigma_S_m=2.)
    background=dict(role='semiconductor',epsilon_F_m=3.,mu_H_m=1.,sigma_S_m=.2)
    domain=[0.,0.,0.,3.,1.,1.];box=[0.,0.,0.,1.,1.,1.]
    entries=[dict(kind='domain',id='domain',dimension=3,bounds_um=domain)]
    for name in ('outer','contained_same_geometry'):
        entries.append(dict(kind='conductor',id=name,dimension=3,bounds_um=deepcopy(box),union_component_id='union',material=deepcopy(material)))
    entries.append(dict(kind='background',id='epi',dimension=3,bounds_um=deepcopy(domain),material=background))
    for kind,name,x in [('cap','cap',1.),('source','port',2.)]:
        entries.append(dict(kind=kind,id=name,dimension=2,corners_um=[[x,0.,0.],[x,1.,0.],[x,1.,1.],[x,0.,1.]],
            original_primitive_id='outer',union_component_id='union'))
    inputs=dict(ordered_inputs=entries,conductor_unions=[dict(id='union',primitive_ids=['outer','contained_same_geometry'],disjoint_boxes_um=[box])],
        vacuum_material=dict(role='vacuum'),limits=deepcopy(subject.DEFAULT_LIMITS))
    raw=dict(entity_count=19,input_maps=[[[3,1],[3,2],[3,3]],[[3,1]],[[3,1]],[[3,1],[3,2],[3,3]],[[2,101]],[[2,102]]],volumes=[],surfaces=[])
    known=set()
    for tag in (1,2,3):
        x0=float(tag-1);x1=float(tag);bounds=[x0,0.,0.,x1,1.,1.]
        faces=[(201 if tag==1 else 99+tag,[[x0,0.,0.],[x0,1.,0.],[x0,1.,1.],[x0,0.,1.]]),
            (203 if tag==3 else 100+tag,[[x1,0.,0.],[x1,1.,0.],[x1,1.,1.],[x1,0.,1.]])]
        for i,y in enumerate((0.,1.)):faces.append((300+10*tag+i,[[x0,y,0.],[x1,y,0.],[x1,y,1.],[x0,y,1.]]))
        for i,z in enumerate((0.,1.)):faces.append((302+10*tag+i,[[x0,0.,z],[x1,0.,z],[x1,1.,z],[x0,1.,z]]))
        raw['volumes'].append(dict(tag=tag,mass=1.,bounds_um=bounds,boundary_surfaces=[t for t,p in faces],embedded_surfaces=[]))
        for t,p in faces:
            if t not in known:raw['surfaces'].append(face(t,p));known.add(t)
    return inputs,raw


def face(tag,points):
    return dict(tag=tag,mass=subject._rectangle_area(points),bounds_um=[min(p[i] for p in points) for i in range(3)]+[max(p[i] for p in points) for i in range(3)],
        surface_type='Plane',boundary_vertices=[dict(tag=i+1,xyz_um=p) for i,p in enumerate(points)],
        boundary_curves=[dict(tag=10+i,type='Line',vertex_tags=[i+1,(i+1)%4+1]) for i in range(4)])


def test_same_material_contributors_replace_background_once_and_keep_all_originals():
    inputs,raw=mock();before=deepcopy((inputs,raw));result=subject._validate_maps(inputs,raw)
    assert result['fragments'][0]['original_conductor_ids']==['outer','contained_same_geometry']
    assert result['fragments'][0]['background_contributor_ids']==['epi']
    assert result['fragments'][0]['background_replaced_once']
    assert result['independent_union_checks'][0]['actual_um3']==1.
    assert [v['actual_um3'] for v in result['original_volume_checks']]==[3.,1.,1.,3.]
    assert len(result['finite_faces'])==2
    assert (inputs,raw)==before
    assert not result['native_execution'] and not result['physical_qualification'] and not result['mesh_geometry_verified']


@pytest.mark.parametrize('defect',['missing_primitive','domain','unknown_tag','duplicate_tag','missing_surface','missing_source_piece','nan_mass','area','volume','nonmanifold','orphan','bad_dimension','bool_tag','material','union','background_overlap'])
def test_corrupt_map_failures(defect):
    inputs,raw=mock()
    if defect=='missing_primitive':raw['input_maps'][2]=[]
    elif defect=='domain':raw['input_maps'][0].pop()
    elif defect=='unknown_tag':raw['input_maps'][2]=[[3,99]]
    elif defect=='duplicate_tag':raw['input_maps'][2]*=2
    elif defect=='missing_surface':raw['surfaces'].pop()
    elif defect=='missing_source_piece':raw['input_maps'][-1]=[]
    elif defect=='nan_mass':raw['volumes'][0]['mass']=float('nan')
    elif defect=='area':next(p for p in raw['surfaces'] if p['tag']==101)['mass']=.5
    elif defect=='volume':raw['volumes'][0]['mass']=.5
    elif defect=='nonmanifold':raw['volumes'][2]['boundary_surfaces'].append(101)
    elif defect=='orphan':raw['volumes'][0]['boundary_surfaces'].remove(201)
    elif defect=='bad_dimension':raw['input_maps'][2]=[[2,1]]
    elif defect=='bool_tag':raw['input_maps'][2]=[[3,True]]
    elif defect=='material':inputs['ordered_inputs'][2]['material']['sigma_S_m']=4.
    elif defect=='union':inputs['ordered_inputs'][2]['union_component_id']='other'
    elif defect=='background_overlap':
        inputs['ordered_inputs'].append(deepcopy(inputs['ordered_inputs'][3]));inputs['ordered_inputs'][-1]['id']='other_epi'
        raw['input_maps'].append(deepcopy(raw['input_maps'][3]))
    with pytest.raises((ValueError,MemoryError)):subject._validate_maps(inputs,raw)


def test_internal_union_cap_is_not_admitted():
    inputs,raw=mock()
    # A true second metal region occupies x=1..2; the cap at x=1 is buried.
    inputs['ordered_inputs'][2]['bounds_um']=[1.,0.,0.,2.,1.,1.]
    raw['input_maps'][2]=[[3,2]]
    inputs['conductor_unions'][0]['disjoint_boxes_um'].append([1.,0.,0.,2.,1.,1.])
    with pytest.raises(ValueError,match='Cap is internal'):subject._validate_maps(inputs,raw)


def test_source_penetration_is_rejected_after_complete_volume_checks():
    inputs,raw=mock()
    inputs['ordered_inputs'][2]['bounds_um']=[2.,0.,0.,3.,1.,1.]
    raw['input_maps'][2]=[[3,3]]
    inputs['conductor_unions'][0]['disjoint_boxes_um'].append([2.,0.,0.,3.,1.,1.])
    with pytest.raises(ValueError,match='Source sheet penetrates'):subject._validate_maps(inputs,raw)


def test_external_cap_and_wrong_original_cap_are_refused():
    inputs,raw=mock();raw['input_maps'][-2]=[[2,201]]
    index=next(i for i,p in enumerate(raw['surfaces']) if p['tag']==201)
    raw['surfaces'][index]=face(201,deepcopy(inputs['ordered_inputs'][-2]['corners_um']))
    with pytest.raises(ValueError,match='two domain volume owners'):subject._validate_maps(inputs,raw)
    inputs,raw=mock();inputs['ordered_inputs'][-2]['original_primitive_id']='absent'
    with pytest.raises((KeyError,ValueError)):subject._validate_maps(inputs,raw)


def test_tilted_rectangle_keeps_exact_area_and_sign_independent_geometry():
    p=[[0.,0.,0.],[1.,1.,0.],[1.,1.,2.],[0.,0.,2.]]
    assert subject._rectangle_area(p)==pytest.approx(2*math.sqrt(2))
    assert subject._rectangle_area(list(reversed(p)))==subject._rectangle_area(p)
    p[2][0]+=.1
    with pytest.raises(ValueError):subject._rectangle_area(p)


def test_equal_mass_shifted_volume_rejected_by_each_contributor_geometry():
    inputs,raw=mock();raw['volumes'][0]['bounds_um']=[.01,0.,0.,1.01,1.,1.]
    for row in raw['surfaces']:
        if row['tag'] in raw['volumes'][0]['boundary_surfaces']:
            for v in row['boundary_vertices']:v['xyz_um'][0]+=.01
    with pytest.raises(ValueError,match='outside original'):subject._validate_maps(inputs,raw)


def test_padded_bbox_is_diagnostic_while_exact_vertices_remain_authoritative():
    inputs,raw=mock()
    for row in raw['volumes']:row['bounds_um']=[x-1.5e-7 for x in row['bounds_um'][:3]]+[x+1.5e-7 for x in row['bounds_um'][3:]]
    result=subject._validate_maps(inputs,raw)
    assert result['native_vertex_bounds'][0]['bounds_um']==[0.,0.,0.,1.,1.,1.]
    assert result['native_vertex_bounds'][0]['padded_bbox_um'][0]==-1.5e-7


@pytest.mark.parametrize('defect',[None,'conductor','missing','multiple','cap','curved_volume'])
def test_explicit_single_volume_embedded_sources_and_refusals(defect):
    inputs,raw=mock()
    # An open interior rectangle at x=1.5 is embedded in the same volume on
    # both sides; this is not two different CAD volumes or a mesh-side proof.
    source=deepcopy(inputs['ordered_inputs'][-1]);source['corners_um']=[[1.5,.1,.1],[1.5,.9,.1],[1.5,.9,.9],[1.5,.1,.9]]
    inputs['ordered_inputs'][-1]=source;raw['surfaces'].append(face(900,deepcopy(source['corners_um'])))
    raw['input_maps'][-1]=[[2,900]];raw['volumes'][1]['embedded_surfaces']=[900];raw['entity_count']+=1
    if defect=='conductor':raw['volumes'][1]['embedded_surfaces']=[];raw['volumes'][0]['embedded_surfaces']=[900]
    elif defect=='missing':raw['volumes'][1]['embedded_surfaces']=[]
    elif defect=='multiple':raw['volumes'][2]['embedded_surfaces']=[900]
    elif defect=='cap':inputs['ordered_inputs'][-1]['kind']='cap'
    elif defect=='curved_volume':raw['surfaces'][0]['surface_type']='BSpline surface'
    if defect:
        with pytest.raises(ValueError):subject._validate_maps(inputs,raw)
    else:
        result=subject._validate_maps(inputs,raw);piece=result['finite_faces'][-1]['pieces'][0]
        assert piece['ownership_kind']=='single_native_embedding_volume'
        assert piece['volume_tags']==[2] and piece['two_sided_mesh_owners_verified'] is False


@pytest.mark.parametrize('change',['shift_plane','in_plane','curved','missing_endpoint','open_boundary'])
def test_equal_area_tilted_piece_cannot_lie_or_leave_original_rectangle(change):
    p=[[0.,0.,0.],[1.,1.,0.],[1.,1.,2.],[0.,0.,2.]];row=face(1,deepcopy(p))
    subject._surface_in_rectangle(row,p,subject.DEFAULT_LIMITS)
    if change=='shift_plane':
        for v in row['boundary_vertices']:v['xyz_um'][0]+=.001;v['xyz_um'][1]-=.001
    elif change=='in_plane':
        for v in row['boundary_vertices']:v['xyz_um'][0]+=.001;v['xyz_um'][1]+=.001
    elif change=='curved':row['boundary_curves'][0]['type']='Circle'
    elif change=='missing_endpoint':row['boundary_vertices'].pop()
    elif change=='open_boundary':row['boundary_curves'].pop()
    with pytest.raises(ValueError):subject._surface_in_rectangle(row,p,subject.DEFAULT_LIMITS)


def test_fixed_occ_coordinate_tolerance_not_fitted_to_result():
    limit=subject.DEFAULT_LIMITS
    subject._inside_box([-1e-7]*3+[1.+1e-7]*3,[0.]*3+[1.]*3,limit,'box')
    with pytest.raises(ValueError):subject._inside_box([-2e-7]*3+[1.+2e-7]*3,[0.]*3+[1.]*3,limit,'box')


def test_raw_failure_is_retained_before_geometric_admission(monkeypatch):
    inputs,raw=mock();raw['volumes'][0]['bounds_um'][0]=-.1
    raw['surfaces'][0]['boundary_vertices'][0]['xyz_um'][0]=-.1
    monkeypatch.setattr(subject,'compile_fragment_inputs',lambda *a,**kw:inputs)
    bydim={3:{v['tag']:v for v in raw['volumes']},2:{v['tag']:v for v in raw['surfaces']}}
    class Occ:
        next_tag=1000
        def allocate(self,*args,**kwargs):self.next_tag+=1;return self.next_tag
        addBox=addPoint=addLine=addCurveLoop=addPlaneSurface=allocate
        def fragment(self,*args,**kwargs):return [(3,t) for t in bydim[3]],raw['input_maps']
        def synchronize(self):pass
        def getMass(self,d,t):return bydim[d][t]['mass']
    class Model:
        occ=Occ();calls=0
        class mesh:
            @staticmethod
            def getEmbedded(d,t):return []
        def getEntities(self):
            self.calls+=1
            return [] if self.calls==1 else [(d,t) for d in (3,2) for t in bydim[d]]
        def getBoundingBox(self,d,t):return bydim[d][t]['bounds_um']
        def getType(self,d,t):return 'Plane' if d==2 else 'Line'
        def getBoundary(self,entities,**kw):
            d,t=entities[0]
            if d==3:return [(2,s) for s in bydim[3][t]['boundary_surfaces']]
            if d==2:return [(1,t*10+i) for i in range(4)]
            face_tag,i=divmod(t,10)
            return [(0,face_tag*10+i),(0,face_tag*10+(i+1)%4)]
        def getValue(self,d,t,params):
            face_tag,i=divmod(t,10);return bydim[2][face_tag]['boundary_vertices'][i]['xyz_um']
    retained=[];events=[]
    with pytest.raises(ValueError,match='outside original'):
        subject.build_fragments(Model(),None,None,None,retain_raw=lambda v:retained.append(deepcopy(v)),event=lambda k,v:events.append(k))
    assert len(retained)==1 and retained[0]['volumes'][0]['bounds_um'][0]==-.1
    assert events==['fragment_enter','fragment_return','readback_retained']


@pytest.mark.parametrize('key,value',[('max_entities',7),('max_volumes',2),('max_surfaces',4),('max_map_entries',5),('memory_budget_bytes',1)])
def test_resource_ceilings_are_enforced(key,value):
    inputs,raw=mock();inputs['limits'][key]=value
    with pytest.raises((MemoryError,ValueError)):subject._validate_maps(inputs,raw)


def test_limits_cannot_be_relaxed():
    limit=deepcopy(subject.DEFAULT_LIMITS);limit['relative_geometry_tolerance']=1e-9
    with pytest.raises(ValueError):subject._limits(limit)
    limit=deepcopy(subject.DEFAULT_LIMITS);limit['max_volumes']=2049
    with pytest.raises(ValueError):subject._limits(limit)


def test_checkpoint_cancellation_and_no_mutation():
    inputs,raw=mock();before=deepcopy(raw)
    def stop():raise TimeoutError('owned deadline')
    with pytest.raises(TimeoutError):subject._validate_maps(inputs,raw,checkpoint=stop)
    assert raw==before


def test_builder_calls_one_fragment_without_any_mesh_api(actual,monkeypatch):
    scene,descriptor,contract=actual
    expected=subject.compile_fragment_inputs(contract,descriptor,scene)
    class Occ:
        def __init__(self):self.calls=[];self.n=0
        def addBox(self,*args):self.calls.append(('box',args));self.n+=1;return self.n
        def addPoint(self,*args):self.calls.append(('point',args));self.n+=1;return self.n
        def addLine(self,*args):self.n+=1;return self.n
        def addCurveLoop(self,*args):self.n+=1;return self.n
        def addPlaneSurface(self,*args):self.calls.append(('surface',args));self.n+=1;return self.n
        def fragment(self,obj,tools,**kwargs):
            self.calls.append(('fragment',obj,tools,kwargs))
            raise RuntimeError('mock stop at native boundary; no OCC called')
    class Model:
        occ=Occ()
        def getEntities(self):return []
    model=Model()
    with pytest.raises(RuntimeError,match='mock stop'):subject.build_fragments(model,contract,descriptor,scene)
    assert len([v for v in model.occ.calls if v[0]=='box'])==259
    assert len([v for v in model.occ.calls if v[0]=='surface'])==42
    calls=[v for v in model.occ.calls if v[0]=='fragment'];assert len(calls)==1
    assert len(calls[0][1])==1 and len(calls[0][2])==300
    boxes=[v[1] for v in model.occ.calls if v[0]=='box']
    for b,p in zip(boxes,[p for p in expected['ordered_inputs'] if p['dimension']==3]):
        q=p['bounds_um'];assert b==tuple(q[:3]+[q[i+3]-q[i] for i in range(3)])


def test_existing_model_rejected_before_mutation(actual):
    scene,descriptor,contract=actual
    class Model:
        def getEntities(self):return [(3,1)]
    with pytest.raises(ValueError,match='empty owned'):subject.build_fragments(Model(),contract,descriptor,scene)
