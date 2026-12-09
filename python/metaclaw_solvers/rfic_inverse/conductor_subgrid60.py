"""Static conductor-interior/trace inventory for a future 3D Schur reduction.

This does not build, factor, alter or qualify a Maxwell operator. Every native
E edge whose entire dual material support is conductor is a potential interior
DOF; mixed supports and explicitly protected source/observation DOFs remain in
the exterior/interface system. Normal-injection terms and all tangential
derivatives must survive through the FULL original submatrices, never through
independent normal columns. Counts alone do not admit elimination or a grid.
"""
from __future__ import annotations

import itertools
import math

import numpy as np
from scipy.ndimage import label


def plan_conductor_partition(axes_m, conductors, *, protected_edges=(),
                             maximum_planning_cells=12_000_000,
                             memory_budget_bytes=512*2**20, checkpoint=None):
    """Return exact-grid geometry counts and candidate index classes.

    Class 0: no metal support; 1: mixed metal/exterior support; 2: entire
    dual support metal, potentially eliminated; 3: otherwise class2 but an
    explicitly retained source/observation edge. Indices use native x-fast
    Ex/Ey/Ez ordering with tangential boundary edges omitted. Geometry is an
    axis-aligned prism union; duplicate material assignment is NOT resolved
    into an electromagnetic constitutive law by this static union operation.

    The planning-only cap deliberately has a different name from the native
    grid limit. Exceeding 4M is reported and never becomes execution admission.
    """
    if len(axes_m)!=3:
        raise ValueError('three real strictly increasing axes required')
    axes=[]
    for value in axes_m:
        a=np.asarray(value)
        if (np.iscomplexobj(a) or a.ndim!=1 or len(a)<4 or not np.isfinite(a).all() or np.any(np.diff(a)<=0)):
            raise ValueError('finite real strictly increasing axes required')
        axes.append(a.astype(float))
    cells=tuple(len(a)-1 for a in axes);nc=math.prod(cells)
    shapes=[tuple(cells[q] if q==c else cells[q]-1 for q in range(3)) for c in range(3)]
    ne=sum(math.prod(s) for s in shapes)
    if (type(maximum_planning_cells) is not int or not 0<maximum_planning_cells<=12_000_000 or nc>maximum_planning_cells):
        raise ValueError('explicit static planning cell cap exceeded; no native grid admission')
    estimate=16*nc+5*ne+8*2**20
    if type(memory_budget_bytes) is not int or memory_budget_bytes<estimate:
        raise MemoryError('static conductor inventory exceeds prospective array budget')
    if not isinstance(conductors,list) or not conductors:
        raise ValueError('explicit original conductor roster required')
    occupied=np.zeros(cells,dtype=bool)
    ids=set();roster=[];roundoff=0.
    for body in conductors:
        if checkpoint:checkpoint()
        identifier=body.get('object_id')
        if not isinstance(identifier,str) or not identifier or identifier in ids:
            raise ValueError('unique complete conductor object identities required')
        ids.add(identifier)
        raw=np.asarray(body.get('outer_um'))
        if np.iscomplexobj(raw) or raw.shape!=(4,2) or body.get('holes_um'):
            raise ValueError('only exact four-corner prisms; no holes or polygon bounding replacement')
        p=np.asarray(raw,float)
        if not np.isfinite(p).all():raise ValueError('finite original prism required')
        lo,hi=p.min(axis=0),p.max(axis=0)
        if set(map(tuple,p))!=set(itertools.product(*zip(lo,hi))):
            raise ValueError('slanted polygons cannot be replaced by boxes')
        z=body.get('z_min_um');t=body.get('thickness_um')
        if (type(z) not in (int,float) or type(t) not in (int,float) or
                not math.isfinite(z) or not math.isfinite(t) or t<=0):
            raise ValueError('finite positive original thickness required')
        bounds=np.array([lo[0],lo[1],z,hi[0],hi[1],z+t])*1e-6
        indices=[]
        for q in range(6):
            # At most sub-attometre expression roundoff, never geometric
            # snapping across an unresolved feature or an ambiguous plane.
            hits=np.flatnonzero(np.isclose(axes[q%3],bounds[q],rtol=0,atol=1e-18))
            if len(hits)!=1:raise ValueError('every physical face must be one existing unambiguous grid plane')
            k=int(hits[0]);indices.append(k)
            roundoff=max(roundoff,abs(axes[q%3][k]-bounds[q]))
        if any(indices[q]>=indices[q+3] for q in range(3)):
            raise ValueError('positive original prism extents required')
        occupied[tuple(slice(indices[q],indices[q+3]) for q in range(3))]=True
        roster.append(dict(object_id=identifier,indices=indices,bounds_m=bounds.tolist(),
                           conductivity_S_m=body.get('conductivity_S_m'),
                           relative_permittivity=body.get('relative_permittivity')))
    regions,nregions=label(occupied)  # six-connected physical-volume components
    # Fill final arrays directly; do not retain three component copies and
    # concatenate another complete pair on a many-million-edge static grid.
    classes=np.empty(ne,dtype=np.uint8);labels=np.empty(ne,dtype=np.int32);offset=0
    protected=list(protected_edges)
    if any(type(i) is not int or not 0<=i<ne for i in protected) or len(protected)!=len(set(protected)):
        raise ValueError('unique valid native protected edge indices required')
    for c,shape in enumerate(shapes):
        if checkpoint:checkpoint()
        count=np.zeros(shape,dtype=np.uint8);component=np.zeros(shape,dtype=np.int32)
        for sides in itertools.product((0,1),repeat=2):
            transverse=iter(sides)
            cuts=tuple(slice(None) if q==c else slice(next_side:=next(transverse),next_side+cells[q]-1) for q in range(3))
            value=regions[cuts]
            count+=(value>0)
            component=np.maximum(component,value)
        classification=np.where(count==4,2,np.where(count>0,1,0)).astype(np.uint8).ravel(order='F')
        for edge in protected:
            if offset<=edge<offset+len(classification) and classification[edge-offset]==2:
                classification[edge-offset]=3
        components=component.ravel(order='F')
        end=offset+len(classification)
        classes[offset:end]=classification
        labels[offset:end]=np.where(classification==2,components,0)
        offset=end
    sizes=np.bincount(labels,minlength=nregions+1)[1:]
    return dict(schema='metahz.conductor-subgrid-static-partition/1',axis_cells=list(cells),
        total_primary_cells=nc,electric_unknowns=ne,occupied_conductor_cells=int(occupied.sum()),
        volume_connected_conductor_components=nregions,
        exterior_only_edges=int(np.count_nonzero(classes==0)),
        mixed_interface_edges=int(np.count_nonzero(classes==1)),
        protected_interior_edges=int(np.count_nonzero(classes==3)),
        potential_interior_edges=int(np.count_nonzero(classes==2)),
        retained_global_edges=int(np.count_nonzero(classes!=2)),
        interior_edges_by_volume_component=sizes.tolist(),classifications=classes,
        interior_volume_component=labels,protected_edges=protected,conductor_roster=roster,
        maximum_face_coordinate_roundoff_m=roundoff,estimated_array_bytes=estimate,
        original_matrix_required_before_elimination=True,
        native_4M_cell_cap_exceeded=nc>4_000_000,
        static_counts_are_native_admission=False,physical_geometry_qualified=False)
