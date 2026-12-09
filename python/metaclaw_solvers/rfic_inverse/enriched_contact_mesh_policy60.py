"""One prospective source-aware mesh policy for the unchanged capped fixture.

This lowers local source/ribbon/cap-edge sizes while preserving coarse copper
away from those targets. It is separate from every retained ordinary/A/B
policy, and does not assemble or admit a Maxwell solve. Actual mesh counts,
source normal heights, current error and full-field convergence remain gates.
"""
from copy import deepcopy
import numpy as np
from .contact_mesh_policy60 import targets
from .contact_fixture60 import validate_fixture

SCHEMA='metahz.enriched-floating-contact-source-sizing/1'


def policy():
    return dict(schema=SCHEMA,name='enriched_source_1over24_copper_1over8_far_3over8_v1',
        source_h_um=1/24,copper_h_um=.125,maximum_h_um=.375,
        copper_halo_um=.25,source_halo_um=.0625,growth_slope=.5,
        maximum_tetrahedra=150000,maximum_edges=250000,
        geometry_changed=False,material_changed=False,current_source_changed=False,
        physical_qualification=False,native_execution_allowed=False)


def refinement_policy():
    """Separate fourth-level policy; all physical sizes/halos stay unchanged."""
    value=policy()
    value.update(name='enriched_source_1over36_copper_1over8_far_3over8_v1',
                 source_h_um=1/36,maximum_tetrahedra=260000,maximum_edges=420000)
    return value


def _validated(value):
    if type(value) is not dict or value not in (policy(),refinement_policy()):
        raise ValueError('Exact separately named enriched source-sizing policy required')
    # Equal bool/int aliases are not accepted for count and scientific flags.
    expected=policy() if value==policy() else refinement_policy()
    if any(type(value[k]) is not type(v) for k,v in expected.items()):
        raise ValueError('Exact policy scalar types required')
    return deepcopy(value)


def _points(scene,points_um):
    if isinstance(points_um,np.ndarray):
        if points_um.ndim!=2 or points_um.shape[1]!=3 or not 1<=len(points_um)<=131072 or points_um.dtype.kind not in 'fiu':
            raise ValueError('Bounded real mesh-coordinate rows required')
    elif (not isinstance(points_um,(list,tuple)) or not 1<=len(points_um)<=4096
          or any(not isinstance(row,(list,tuple)) or len(row)!=3 for row in points_um)):
        raise ValueError('Bounded real mesh-coordinate rows required')
    elif any(isinstance(v,(bool,np.bool_)) for row in points_um for v in row):
        raise ValueError('Boolean coordinates are not physical lengths')
    if np.iscomplexobj(points_um):raise ValueError('Real mesh coordinates required')
    points=np.asarray(points_um,dtype=np.float64)
    b=np.asarray(scene['domain']['bounds_um'])
    if not np.isfinite(points).all() or np.any(points<b[:3]) or np.any(points>b[3:]):
        raise ValueError('Finite points in the unchanged physical domain required')
    return points


def evaluate(scene,value,points_um):
    scene=validate_fixture(scene);value=_validated(value);points=_points(scene,points_um);roster=targets(scene)
    def distance(items):
        result=np.full(len(points),np.inf)
        for item in items:
            b=np.asarray(item['bounds_um']);delta=np.maximum(np.maximum(b[:3]-points,0.),points-b[3:])
            np.minimum(result,np.sqrt(np.sum(delta*delta,axis=1)),out=result)
        return result
    dc=distance(roster['copper']);ds=distance(roster['source'])
    copper=value['copper_h_um']+value['growth_slope']*np.maximum(0.,dc-value['copper_halo_um'])
    source=value['source_h_um']+value['growth_slope']*np.maximum(0.,ds-value['source_halo_um'])
    result=np.minimum(np.minimum(copper,source),value['maximum_h_um'])
    return dict(h_um=result,copper_only_h_um=np.minimum(.5,copper),distance_copper_um=dc,distance_source_um=ds,
        schema=SCHEMA,physical_qualification=False,native_execution_allowed=False)


def gmsh_expression(scene,value):
    scene=validate_fixture(scene);value=_validated(value);roster=targets(scene)
    def distance(bounds):
        terms=[]
        for axis,lo,hi in zip('xyz',bounds[:3],bounds[3:]):
            term=f'Max(Max(({lo:.17g})-{axis},0),{axis}-({hi:.17g}))'
            terms.append(f'({term})^2')
        return 'Sqrt('+'+'.join(terms)+')'
    def nearest(items):
        parts=[distance(item['bounds_um']) for item in items]
        while len(parts)>1:
            parts=[f'Min({parts[i]},{parts[i+1]})' if i+1<len(parts) else parts[i] for i in range(0,len(parts),2)]
        return parts[0]
    copper=f"({value['copper_h_um']:.17g})+0.5*Max(0,({nearest(roster['copper'])})-0.25)"
    source=f"({value['source_h_um']:.17g})+0.5*Max(0,({nearest(roster['source'])})-0.0625)"
    return f"Min(({value['maximum_h_um']:.17g}),Min({copper},{source}))"


def gmsh_options(value):
    value=_validated(value)
    return {'Mesh.MeshSizeMin':value['source_h_um'],'Mesh.MeshSizeMax':value['maximum_h_um'],
        'Mesh.MeshSizeFromPoints':0,'Mesh.MeshSizeFromCurvature':0,'Mesh.MeshSizeExtendFromBoundary':0}
