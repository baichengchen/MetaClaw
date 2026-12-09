"""No-native source geometry and refusal tests for the planar STEP subset."""
from decimal import Decimal
import hashlib
import re

import pytest

from simulation.adapters.hfss_construction.planar_step import extract_planar_step
from simulation.adapters.hfss_construction import planar_step


def source(loops=None, *, prefix="MILLI", curve="LINE", normal=(0,0,1), unit="METRE", plane_z=0):
    loops = loops if loops is not None else [[(0,0,0),(4,0,0),(4,3,0),(0,3,0)]]
    entities=[]
    def put(value):
        entities.append(value)
        return "#"+str(len(entities))
    def vector(values): return "("+",".join(str(v) for v in values)+")"
    def point(values): return put("CARTESIAN_POINT('',"+vector(values)+")")
    def axis(z): return put("AXIS2_PLACEMENT_3D('',"+point((0,0,z))+","+put("DIRECTION('',"+vector(normal)+")")+","+put("DIRECTION('',(1,0,0))")+")")
    placement=axis(0);plane=put("PLANE('',"+axis(plane_z)+")")
    context2=put("(GEOMETRIC_REPRESENTATION_CONTEXT(2) PARAMETRIC_REPRESENTATION_CONTEXT() REPRESENTATION_CONTEXT('2D SPACE',''))")
    face_bounds=[]
    for ring in loops:
        vertices=[put("VERTEX_POINT('',"+point(p)+")") for p in ring];edges=[]
        for index,(a,b) in enumerate(zip(ring,ring[1:]+ring[:1])):
            delta=tuple(Decimal(str(y))-Decimal(str(x)) for x,y in zip(a,b))
            direction=put("DIRECTION('',"+vector(delta)+")")
            line=put(curve+"('',"+point(a)+","+put("VECTOR('',"+direction+",1)")+")")
            direction2=put("DIRECTION('',"+vector(delta[:2])+")")
            line2=put("LINE('',"+point(a[:2])+","+put("VECTOR('',"+direction2+",1)")+")")
            definition=put("DEFINITIONAL_REPRESENTATION('',("+line2+"),"+context2+")")
            pcurve=put("PCURVE('',"+plane+","+definition+")")
            surface=put("SURFACE_CURVE('',"+line+",("+pcurve+"),.PCURVE_S1.)")
            edge=put("EDGE_CURVE('',"+vertices[index]+","+vertices[(index+1)%len(ring)]+","+surface+",.T.)")
            edges.append(put("ORIENTED_EDGE('',*,*,"+edge+",.T.)"))
        loop=put("EDGE_LOOP('',("+",".join(edges)+"))")
        face_bounds.append(put("FACE_BOUND('',"+loop+",.T.)"))
    face=put("ADVANCED_FACE('',("+",".join(face_bounds)+"),"+plane+",.T.)")
    shell=put("OPEN_SHELL('',("+face+"))")
    surface=put("SHELL_BASED_SURFACE_MODEL('',("+shell+"))")
    length=put("(LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT("+("$" if prefix is None else "."+prefix+".")+",."+unit+".))")
    radians=put("(NAMED_UNIT(*) PLANE_ANGLE_UNIT() SI_UNIT($,.RADIAN.))")
    steradians=put("(NAMED_UNIT(*) SOLID_ANGLE_UNIT() SI_UNIT($,.STERADIAN.))")
    uncertainty=put("UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-7),"+length+",'distance','source uncertainty')")
    context=put("(GEOMETRIC_REPRESENTATION_CONTEXT(3) GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT(("+uncertainty+")) GLOBAL_UNIT_ASSIGNED_CONTEXT(("+length+","+radians+","+steradians+")) REPRESENTATION_CONTEXT('',''))")
    representation=put("MANIFOLD_SURFACE_SHAPE_REPRESENTATION('',("+placement+","+surface+"),"+context+")")
    app=put("APPLICATION_CONTEXT('mechanical design')")
    pcontext=put("PRODUCT_CONTEXT('',"+app+",'mechanical')")
    product=put("PRODUCT('test','test','',("+pcontext+"))")
    formation=put("PRODUCT_DEFINITION_FORMATION('','',"+product+")")
    dcontext=put("PRODUCT_DEFINITION_CONTEXT('part definition',"+app+",'design')")
    definition=put("PRODUCT_DEFINITION('design','',"+formation+","+dcontext+")")
    product_shape=put("PRODUCT_DEFINITION_SHAPE('','',"+definition+")")
    put("SHAPE_DEFINITION_REPRESENTATION("+product_shape+","+representation+")")
    return ("ISO-10303-21;HEADER;FILE_DESCRIPTION(('test'),'2;1');ENDSEC;DATA;\n"+"\n".join("#%d=%s;"%(i+1,e) for i,e in enumerate(entities))+"\nENDSEC;END-ISO-10303-21;").encode("ascii")


def extract(data, **kwargs):
    return extract_planar_step(data,expected_sha256=hashlib.sha256(data).hexdigest(),model_unit=kwargs.get("model_unit","mm"))


def test_rectangle_exact_geometry_units_and_no_mutation():
    data=source();before=data[:];result=extract(data)
    assert data==before and result["asset_sha256"]==hashlib.sha256(data).hexdigest()
    assert result["area_model_decimal"]=="12" and result["hole_count"]==0
    assert result["loops"][0]["points_model_decimal"]==[["0","0","0"],["4","0","0"],["4","3","0"],["0","3","0"]]
    assert result["bounds_model_decimal"]==["0","0","0","4","3","0"]
    assert result["loops"][0]["perimeter_source_decimal"]=="14"
    assert result["native_constructed"] is False and result["geometry_healed"] is False


def test_hole_exact_area_and_outer_identification_independent_of_order():
    hole=[(1,1,0),(1,2,0),(2,2,0),(2,1,0)]
    result=extract(source([hole,[(0,0,0),(4,0,0),(4,3,0),(0,3,0)]]))
    assert result["outer_loop_index"]==1 and result["hole_count"]==1
    assert result["area_model_decimal"]=="11"
    assert [r["role"] for r in result["loops"]]==["hole","outer"]


@pytest.mark.parametrize("model_unit,area,scale",[("m","0.000012","0.001"),("meter","0.000012","0.001"),("um","12000000","1E+3")])
def test_unit_conversion_retains_decimal_source(model_unit,area,scale):
    result=extract(source(),model_unit=model_unit)
    assert Decimal(result["area_model_decimal"])==Decimal(area)
    assert Decimal(result["source_to_model_scale_decimal"])==Decimal(scale)
    assert result["loops"][0]["points_source_decimal"][1]==["4","0","0"]


@pytest.mark.parametrize("loops",[
    [[(0,0,0),(4,3,0),(4,0,0),(0,3,0)]],
    [[(0,0,0),(4,0,0),(0,0,0),(0,3,0)]],
    [[(0,0,0),(4,0,0),(2,0,0),(2,3,0),(0,3,0)]],
    [[(0,0,0),(4,0,0),(4,3,0),(0,3,0)],[(0,1,0),(1,1,0),(1,2,0),(0,2,0)]],
    [[(0,0,0),(4,0,0),(4,3,0),(0,3,0)],[(8,1,0),(9,1,0),(9,2,0),(8,2,0)]],
    [[(0,0,0),(4,0,0),(4,3,0),(0,3,0)],[(1,1,0),(3,1,0),(3,2,0),(1,2,0)],[(1.2,1.2,0),(2,1.2,0),(2,1.8,0),(1.2,1.8,0)]],
])
def test_invalid_topology_is_not_healed(loops):
    with pytest.raises(ValueError):extract(source(loops))


@pytest.mark.parametrize("kwargs",[{"curve":"CIRCLE"},{"unit":"SECOND"},{"prefix":"UNKNOWN"},{"normal":(1,0,0)},
    {"loops":[[(0,0,0),(4,0,0),(4,3,.01),(0,3,0)]]}])
def test_curve_unit_or_plane_is_rejected(kwargs):
    with pytest.raises(ValueError):extract(source(**kwargs))


def test_wrong_hash_and_unsupported_model_unit_rejected():
    with pytest.raises(ValueError,match="hash"):extract_planar_step(source(),expected_sha256="0"*64,model_unit="mm")
    with pytest.raises(ValueError,match="unit"):extract(source(),model_unit="in")


@pytest.mark.parametrize("transform",[
    lambda b:b.replace(b"END-ISO-10303-21;",b""),
    lambda b:b.replace(b"DATA;",b"DATA;#999999=LINE('',#987654,#876543);DATA;"),
    lambda b:b.replace(b"SI_UNIT(.MILLI.,.METRE.)",b"SI_UNIT(.MILLI.,.METRE.) SI_UNIT($,.METRE.)"),
    lambda b:b.replace(b"LENGTH_MEASURE(1.E-7)",b"LENGTH_MEASURE(-1.E-7)"),
    lambda b:b.replace(b"PCURVE_S1",b"CURVE_3D"),
    lambda b:b.replace(b"GEOMETRIC_REPRESENTATION_CONTEXT(3)",b"GEOMETRIC_REPRESENTATION_CONTEXT(2)"),
])
def test_invalid_container_or_context_rejected(transform):
    with pytest.raises(ValueError):extract(transform(source()))


def test_quoted_fake_entities_and_comments_do_not_create_geometry():
    data=source().replace(b"FILE_DESCRIPTION(('test')",b"FILE_DESCRIPTION(('test; #999=LINE(''fake'');')")
    data=data.replace(b"DATA;",b"DATA;/* #123=SHAPE_DEFINITION_REPRESENTATION(#1,#2); */")
    assert extract(data)["area_model_decimal"]=="12"


def test_metres_are_converted_without_changing_source_coordinates():
    result=extract(source(prefix=None))
    assert Decimal(result["area_model_decimal"])==12000000
    assert result["loops"][0]["points_source_decimal"][1]==["4","0","0"]


@pytest.mark.parametrize("transform",[
    lambda b:b.replace(b"CARTESIAN_POINT('',(0,0))",b"CARTESIAN_POINT('',(0,10))"),
    lambda b:b.replace(b"PARAMETRIC_REPRESENTATION_CONTEXT()",b"PARAMETRIC_REPRESENTATION_CONTEXT(1)"),
    lambda b:re.sub(rb"(UNCERTAINTY_MEASURE_WITH_UNIT\(LENGTH_MEASURE\(1.E-7\),)#\d+",rb"\g<1>#999999",b),
    lambda b:b.replace(b"ENDSEC;END-ISO",b"#999999=SHAPE_DEFINITION_REPRESENTATION(#1,#2);ENDSEC;END-ISO"),
    lambda b:b.replace(b"LENGTH_MEASURE(1.E-7)",b"LENGTH_MEASURE(1.E-999)"),
])
def test_parameter_curve_ambiguity_wrong_context_and_numeric_scope_rejected(transform):
    with pytest.raises(ValueError):extract(transform(source()))


@pytest.mark.parametrize("entity",[
    b"REPRESENTATION_RELATIONSHIP('','',#1,#2)",
    b"(REPRESENTATION_RELATIONSHIP('','',#1,#2) REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION(#3) SHAPE_REPRESENTATION_RELATIONSHIP())",
    b"MAPPED_ITEM('',#1,#2)",b"CARTESIAN_TRANSFORMATION_OPERATOR_3D('',#1,#2,#3,1,#4)",
])
def test_related_or_transformed_representation_cannot_be_silently_ignored(entity):
    data=source().replace(b"ENDSEC;END-ISO",b"#999999="+entity+b";ENDSEC;END-ISO")
    with pytest.raises(ValueError):extract(data)


def test_topology_pair_budget_is_enforced(monkeypatch):
    monkeypatch.setattr(planar_step,"MAX_INTERSECTION_PAIRS",1)
    with pytest.raises(ValueError,match="work exceeds"):extract(source())


def test_dangling_and_wrong_typed_product_definitions_rejected():
    for ref in (b"#999999",b"#1"):
        data=re.sub(rb"PRODUCT_DEFINITION_SHAPE\('','',#\d+\)",b"PRODUCT_DEFINITION_SHAPE('','',"+ref+b")",source())
        with pytest.raises(ValueError):extract(data)


def test_excessive_argument_nesting_returns_bounded_value_error():
    data=source().replace(b"ENDSEC;END-ISO",b"#999999="+b"("*80+b"1"+b")"*80+b";ENDSEC;END-ISO")
    with pytest.raises(ValueError,match="nesting"):extract(data)


def test_separated_edge_comparisons_are_still_budgeted(monkeypatch):
    monkeypatch.setattr(planar_step,"MAX_INTERSECTION_PAIRS",0)
    # The first overlapping-x pair is vertically disjoint, but still costs work.
    rings=[[(Decimal(0),Decimal(y),Decimal(0)),(Decimal(100),Decimal(y),Decimal(0)),
            (Decimal(100),Decimal(y+1),Decimal(0)),(Decimal(0),Decimal(y+1),Decimal(0))] for y in (0,10)]
    with pytest.raises(ValueError,match="work exceeds"):planar_step._topology(rings)
