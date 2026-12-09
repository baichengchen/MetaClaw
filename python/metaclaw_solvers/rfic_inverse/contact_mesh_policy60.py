"""Prospective source-aware sizing for the unchanged floating-contact fixture.

This is a mesh size field, not geometry, a discretization certificate or a solver.
The three levels refine source/cap neighborhoods while retaining the previous
fine copper/far-vacuum policy. Actual tetrahedron counts must be admitted later.
"""
from copy import deepcopy
import numpy as np

from .contact_fixture60 import validate_fixture

SCHEMA='metahz.floating-contact-source-sizing/2'


def policy(level, vacuum_level=0):
    if type(level) is not int or level not in (1,2,3):
        raise ValueError('One of the three fixed prospective source levels is required')
    if type(vacuum_level) is not int or vacuum_level not in (0,1,2):
        raise ValueError('One of the three fixed prospective vacuum levels is required')
    return dict(schema=SCHEMA,level=level,vacuum_level=vacuum_level,source_h_um={1:.0625,2:.05,3:1/24}[level],
        copper_h_um=.0625,maximum_h_um={0:.5,1:.375,2:.25}[vacuum_level],copper_halo_um=.25,source_halo_um=.0625,
        growth_slope=.5,maximum_tetrahedra=300000,maximum_edges=500000,
        geometry_changed=False,material_changed=False,current_source_changed=False,
        physical_qualification=False,native_execution_allowed=False)


def _validated(value):
    if (type(value) is not dict or type(value.get('level')) is not int
            or type(value.get('vacuum_level')) is not int or value!=policy(value['level'],value['vacuum_level'])):
        raise ValueError('Exact prospective source-sizing policy required')
    return deepcopy(value)


def targets(scene):
    """Exact numerical sizing targets; no new object/material/boundary is added."""
    scene=validate_fixture(scene)
    copper=[dict(id=v['object_id'],kind='copper',bounds_um=list(v['bounds_um'])) for v in scene['conductors']]
    source=[]
    for p in scene['ports']:
        c=np.asarray(p['corners_um']);source.append(dict(id=p['id'],kind='current_sheet',
            bounds_um=np.concatenate((c.min(axis=0),c.max(axis=0))).tolist()))
    for ribbon in scene['source_ribbon_prisms']:
        source.append(dict(id=ribbon['id'],kind='vacuum_ribbon',bounds_um=list(ribbon['bounds_um'])))
    for cap in scene['contacts']:
        corners=np.asarray(cap['corners_um'])
        for edge in range(4):
            pair=corners[[edge,(edge+1)%4]]
            source.append(dict(id=cap['id']+':edge'+str(edge),kind='floating_cap_edge',
                bounds_um=np.concatenate((pair.min(axis=0),pair.max(axis=0))).tolist()))
    return dict(copper=copper,source=source)


def _distance(points,bounds):
    b=np.asarray(bounds);delta=np.maximum(np.maximum(b[:3]-points,0.),points-b[3:])
    return np.sqrt(np.sum(delta*delta,axis=1))


def evaluate(scene, value, points_um):
    """Vectorized micrometre sizes, bounded to131072 point rows per call."""
    value=_validated(value);roster=targets(scene)
    if isinstance(points_um,np.ndarray):
        if points_um.ndim!=2 or points_um.shape[1]!=3 or not 1<=len(points_um)<=131072 or points_um.dtype.kind not in 'fiu':
            raise ValueError('Bounded real point rows required')
    elif (not isinstance(points_um,(list,tuple)) or not 1<=len(points_um)<=10000
            or any(not isinstance(row,(list,tuple)) or len(row)!=3 for row in points_um)):
        raise ValueError('Bounded real point rows required')
    if np.iscomplexobj(points_um):raise ValueError('Real sizing points required')
    points=np.asarray(points_um,dtype=float)
    if points.shape!=(len(points),3) or not np.isfinite(points).all():raise ValueError('Finite sizing points required')
    def minimum_distance(items):
        result=np.full(len(points),np.inf)
        for item in items:np.minimum(result,_distance(points,item['bounds_um']),out=result)
        return result
    dc=minimum_distance(roster['copper']);ds=minimum_distance(roster['source'])
    old=np.minimum(.5,value['copper_h_um']+value['growth_slope']*np.maximum(0,dc-value['copper_halo_um']))
    added=value['source_h_um']+value['growth_slope']*np.maximum(0,ds-value['source_halo_um'])
    return dict(h_um=np.minimum(np.minimum(old,value['maximum_h_um']),added),previous_fine_h_um=old,distance_copper_um=dc,
        distance_source_um=ds,physical_qualification=False)


def gmsh_expression(scene,value):
    """MathEval expression matching evaluate; no Gmsh import or initialization."""
    value=_validated(value);roster=targets(scene)
    def distance(bounds):
        terms=[]
        for axis,lo,hi in zip('xyz',bounds[:3],bounds[3:]):
            term=f'Max(Max(({lo:.17g})-{axis},0),{axis}-({hi:.17g}))'
            terms.append(f'({term})^2')
        return 'Sqrt('+'+'.join(terms)+')'
    def combine(items):
        parts=[distance(item['bounds_um']) for item in items]
        while len(parts)>1:
            parts=[f'Min({parts[i]},{parts[i+1]})' if i+1<len(parts) else parts[i] for i in range(0,len(parts),2)]
        return parts[0]
    old=f"Min(({value['maximum_h_um']:.17g}),0.0625+0.5*Max(0,({combine(roster['copper'])})-0.25))"
    new=f"({value['source_h_um']:.17g})+0.5*Max(0,({combine(roster['source'])})-0.0625)"
    return f'Min({old},{new})'
