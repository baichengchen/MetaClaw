"""Whole analytic lines, orientation and holes, independent of kernel sampling."""
from copy import deepcopy
from decimal import Decimal
import re
import pytest
from simulation.adapters.hfss_construction import planar_raw_boundary as r, planar_step as s, planar_protocol


def example(*, hole=False, contracted=False):
    outer = [(0,0,0),(2,0,0),(2,2,0),(0,2,0)]
    rings = [outer] + ([[(.5,.5,0),(.5,1.5,0),(1.5,1.5,0),(1.5,.5,0)]] if hole else [])
    source = deepcopy(rings)
    if contracted: source[0].insert(1,(1,0,0))
    points = [p for ring in source for p in ring]
    plan = {'schema':s.SCHEMA,'encoding':planar_protocol.ENCODING,'asset_sha256':'0'*64,
        'curves_approximated':False,'geometry_healed':False,'original_source_modified':False,
        'face_normal':[0,0,1],'model_unit':'mm','outer_loop_index':0,'hole_count':int(hole),
        'area_model_decimal':'3' if hole else '4','bounds_model_decimal':['0','0','0','2','2','0'],
        'source_uncertainty_model_decimal':'1E-7','loops':[{'points_model_decimal':[[str(v)for v in p]for p in ring],
            'role':'outer'if i==0 else'hole','vertex_count':len(ring)}for i,ring in enumerate(source)]}
    entities=[]
    def entity(value):
        entities.append(value);return '#'+str(len(entities))
    point=lambda p:entity("CARTESIAN_POINT('',("+','.join(str(v)for v in p)+'))')
    direction=lambda p:entity("DIRECTION('',("+','.join(str(v)for v in p)+'))')
    origin=point((0,0,0));z=direction((0,0,1));x=direction((1,0,0))
    axis=entity(f"AXIS2_PLACEMENT_3D('',{origin},{z},{x})")
    plane=entity(f"PLANE('',{axis})");bounds=[]
    for ring in rings:
        cart=[point(p)for p in ring];verts=[entity(f"VERTEX_POINT('',{p})")for p in cart];edges=[]
        for i,a in enumerate(ring):
            j=(i+1)%len(ring);b=ring[j];v=[Decimal(str(y))-Decimal(str(x))for x,y in zip(a,b)]
            dr=direction(v);vector=entity(f"VECTOR('',{dr},1.)")
            line=entity(f"LINE('',{cart[i]},{vector})");edge=entity(f"EDGE_CURVE('',{verts[i]},{verts[j]},{line},.T.)")
            edges.append(entity(f"ORIENTED_EDGE('',*,*,{edge},.T.)"))
        loop=entity("EDGE_LOOP('',("+','.join(edges)+'))');bounds.append(entity(f"FACE_BOUND('',{loop},.T.)"))
    face=entity("ADVANCED_FACE('',("+','.join(bounds)+f'),{plane},.T.)')
    shell=entity(f"OPEN_SHELL('',({face}))");surface=entity(f"SHELL_BASED_SURFACE_MODEL('',({shell}))")
    length=entity('(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.))')
    uncertainty=entity(f"UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1E-5),{length},'','')")
    context=entity(f"(GEOMETRIC_REPRESENTATION_CONTEXT(3)GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT(({uncertainty}))GLOBAL_UNIT_ASSIGNED_CONTEXT(({length}))REPRESENTATION_CONTEXT('',''))")
    shape=entity(f"SHAPE_REPRESENTATION('sheet',({axis}),{context})")
    manifold=entity(f"MANIFOLD_SURFACE_SHAPE_REPRESENTATION('sheet',({surface}),{context})")
    entity(f"SHAPE_REPRESENTATION_RELATIONSHIP('','',{shape},{manifold})")
    mapping=entity(f'REPRESENTATION_MAP({axis},{shape})');entity(f"MAPPED_ITEM('',{mapping},{axis})")
    app=entity("APPLICATION_CONTEXT('test')");dc=entity(f"PRODUCT_DEFINITION_CONTEXT('',{app},'')")
    pc=entity(f"PRODUCT_CONTEXT('',{app},'')");product=entity(f"PRODUCT('sheet','sheet','',({pc}))")
    formation=entity(f"PRODUCT_DEFINITION_FORMATION_WITH_SPECIFIED_SOURCE('','',{product},.NOT_KNOWN.)")
    definition=entity(f"PRODUCT_DEFINITION('','',{formation},{dc})");ps=entity(f"PRODUCT_DEFINITION_SHAPE('','',{definition})")
    entity(f'SHAPE_DEFINITION_REPRESENTATION({ps},{shape})')
    raw=('ISO-10303-21;\nHEADER;ENDSEC;\nDATA;\n'+'\n'.join(f'#{i+1}={v};'for i,v in enumerate(entities))+'\nENDSEC;END-ISO-10303-21;').encode()
    return plan,raw


@pytest.mark.parametrize('hole',[False,True])
@pytest.mark.parametrize('contracted',[False,True])
def test_complete_boundary_and_hole(hole,contracted):
    plan,raw=example(hole=hole,contracted=contracted)
    if contracted:
        with pytest.raises(ValueError,match='contraction'):r.certify(plan,raw,name='sheet')
    proof=r.certify(plan,raw,name='sheet',allow_contractions=contracted)
    assert proof['verified'] and proof['hole_count']==int(hole)
    assert proof['source_vertex_roster_preserved']is not contracted
    assert proof['continuous_edge_shape_verified']and proof['native_face_orientation_verified']
    assert not proof['readiness_granted']and not proof['export_uncertainty_used_for_acceptance']


@pytest.mark.parametrize('fault',['wrong_name','wrong_unit','wrong_face','reversed_loop','curve','duplicate_edge','lost_hole','moved_endpoint'])
def test_invalid_complete_geometry_rejects(fault):
    plan,raw=example(hole=True)
    if fault=='wrong_name':raw=raw.replace(b"'sheet'",b"'other'")
    if fault=='wrong_unit':raw=raw.replace(b'.MILLI.',b'.CENTI.')
    if fault=='wrong_face':raw=re.sub(rb'(ADVANCED_FACE\([^;]+,)\.T\.',rb'\1.F.',raw)
    if fault=='reversed_loop':raw=re.sub(rb'(FACE_BOUND\([^;]+,)\.T\.',rb'\1.F.',raw)
    if fault=='curve':raw=raw.replace(b'LINE(',b'B_SPLINE_CURVE(',1)
    if fault=='duplicate_edge':raw=re.sub(rb'(EDGE_LOOP\(\x27\x27,\()(#[0-9]+),(#[0-9]+)',rb'\1\2,\2',raw,count=1)
    if fault=='lost_hole':plan['hole_count']=0
    if fault=='moved_endpoint':raw=raw.replace(b'(0,0,0)',b'(0,0.001,0)',1)
    with pytest.raises(ValueError):r.certify(plan,raw,name='sheet',allow_contractions=True)


def test_export_tolerance_cannot_expand_source_budget():
    plan,raw=example(contracted=True)
    plan['loops'][0]['points_model_decimal'][1][1]='0.000001'
    plan['area_model_decimal']='3.999999'
    raw=raw.replace(b'LENGTH_MEASURE(1E-5)',b'LENGTH_MEASURE(1000)')
    with pytest.raises(ValueError,match='original STEP uncertainty'):
        r.certify(plan,raw,name='sheet',allow_contractions=True)
