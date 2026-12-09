"""Fixed-contact point observations with explicit tetrahedral trace ambiguity.

No coordinate moves, chosen favorable elements, fitted phase/scale, factor or
solve are permitted. A directional trace is the limit from a declared direction
at the ORIGINAL point, not an offset evaluation. Without a direction every
containing element is retained. Material interfaces and unresolved same-material
element traces remain explicit; this observer never grants field qualification.
"""
from __future__ import annotations

import math
import sys
import numpy as np
from scipy.spatial import cKDTree

from .contact_fixture60 import fixture_scene, validate_fixture
from .fem_fields60 import project_magnetic_stokes_twofold
from .fem_mixed60 import project_fields_twofold


def _real(value, name):
    if np.iscomplexobj(value) or np.asarray(value).dtype.kind not in 'fiu':
        raise ValueError(name + ' must be real numeric data')
    result = np.asarray(value, dtype=float)
    if not np.isfinite(result).all():
        raise ValueError(name + ' must be finite')
    return result


def _resident_bytes(value, seen=None):
    """Count retained numerical buffers once, without scanning their values."""
    from scipy import sparse
    if seen is None: seen=set()
    if id(value) in seen: return 0
    seen.add(id(value))
    if isinstance(value,np.ndarray): return value.nbytes
    if sparse.issparse(value):
        return sum(_resident_bytes(getattr(value,key),seen) for key in ('data','indices','indptr'))
    if isinstance(value,dict): return sum(_resident_bytes(v,seen) for v in value.values())
    if isinstance(value,(tuple,list)): return sum(_resident_bytes(v,seen) for v in value)
    if hasattr(value,'__dict__'): return _resident_bytes(vars(value),seen)
    return 0


def _finite_blocks(value,checkpoint=None):
    """Bound each new finiteness mask to at most 131072 entries."""
    width=int(np.prod(value.shape[1:]));step=max(1,131072//max(width,1))
    for first in range(0,len(value),step):
        if checkpoint is not None: checkpoint()
        if not np.isfinite(value[first:first+step]).all():
            raise ValueError('Finite retained numerical arrays required')


def observation_plan(scene, grid_points_m=None):
    """Bind exact 27-point set and the original ordered 2496-point HFSS plan.

    The native exporter may order the Cartesian grid differently. Its exact
    returned ordering is preserved after a bijective coordinate-set check;
    jump order must match the original source plan exactly.
    """
    from .hfss60_current import current_jump_plan
    scene = validate_fixture(scene)
    expected = np.asarray([[x,y,z] for x in (-1.5,0.,1.5)
                           for y in (-.6,0.,.6) for z in (-.375,.125,.625)]) * 1e-6
    points = expected.copy() if grid_points_m is None else _real(grid_points_m, 'grid points')
    if points.shape != (27,3):
        raise ValueError('Exactly the frozen 27 grid points are required')
    distances = np.max(abs(points[:,None,:]-expected[None,:,:]), axis=2)
    matches = distances <= 2e-18
    if not np.all(matches.sum(axis=0)==1) or not np.all(matches.sum(axis=1)==1):
        raise ValueError('Grid coordinates must bijectively match the frozen physical roster')
    jump = current_jump_plan()
    jpoints = np.asarray(jump['points_m'], dtype=float)
    if jpoints.shape != (2496,3) or jump['candidate_id'] != scene['study_id']:
        raise ValueError('Frozen HFSS current jump roster changed')
    directions = np.tile([[-1.,0.,0.],[1.,0.,0.]], (len(jpoints)//2,1))
    return dict(schema='metahz.fem-contact-point-plan/1', candidate_id=scene['study_id'],
        fixture=scene, frequency_hz=scene['frequency_hz'], grid_points_m=points.tolist(),
        jump_plan=jump, jump_directional_trace_directions=directions.tolist(),
        grid_trace_policy='retain every containing element; never choose a favorable trace',
        jump_trace_policy='declared outward x direction at each fixed offset point; no coordinate shift',
        source_order=scene['sources']['order'], current_real_A=scene['sources']['currents_real_A'],
        current_imag_A=scene['sources']['currents_imag_A'], field_convention='RMS exp(+j omega t)',
        fem_coherent='third independently solved RHS',
        hfss_coherent='native source-weight superposition of two solved basis columns',
        native_execution=False, physical_qualification=False)


def locate_traces(system, points_m, *, directions=None, memory_budget_bytes,
                  checkpoint=None, maximum_traces=65536):
    """Find every geometrically admissible trace, with optional one-sided limit.

    Bounding boxes only accelerate exact affine barycentric containment; they
    never stand in for a tetrahedron. A point outside the mesh or an overlapping
    pair of strict tetrahedron interiors is rejected. The bounded condition and
    1e-12 barycentric tolerance are numerical location controls, not probe moves.
    """
    # Shape/count/byte admission precedes any full-array scan, cast or mesh copy.
    # Literal point lists are bounded before their small conversion; the actual
    # mesh must already be the original stored float64/int64 ndarray buffers.
    if not isinstance(points_m,np.ndarray):
        if not isinstance(points_m,(tuple,list)) or not 1<=len(points_m)<=10000 or any(not isinstance(r,(tuple,list)) or len(r)!=3 for r in points_m):
            raise ValueError('Bounded explicit physical point rows required')
        points=np.asarray(points_m)
    else: points=points_m
    nodes=system.nodes_m;tets=system.tetrahedra
    if (not isinstance(nodes,np.ndarray) or nodes.dtype!=np.float64
            or not isinstance(tets,np.ndarray) or tets.dtype.kind not in 'iu'
            or not isinstance(points,np.ndarray) or points.dtype.kind not in 'fiu'):
        raise ValueError('Stored real mesh and bounded real point buffers required')
    if (points.ndim != 2 or points.shape[1] != 3 or not 1 <= len(points) <= 10000
            or nodes.ndim != 2 or nodes.shape[1] != 3 or tets.ndim != 2
            or tets.shape[1] != 4 or tets.dtype.kind not in 'iu'
            or not 1 <= len(tets) <= 300000):
        raise ValueError('Bounded explicit physical points and tetrahedra required')
    if type(maximum_traces) is not int or not 1 <= maximum_traces <= 65536:
        raise ValueError('Explicit bounded trace count required')
    # Reject malformed/oversized direction rows before conversion or any value
    # scan. Account both the retained buffer/list and its possible float64 cast.
    direction = None
    direction_bytes = 0
    if directions is not None:
        if isinstance(directions,np.ndarray):
            if directions.shape != points.shape or directions.dtype.kind not in 'fiu':
                raise ValueError('One bounded real direction row per point is required')
            direction = directions
            direction_bytes = direction.nbytes+direction.size*8
        else:
            if (not isinstance(directions,(tuple,list)) or len(directions)!=len(points)
                    or any(not isinstance(row,(tuple,list)) or len(row)!=3 for row in directions)):
                raise ValueError('One bounded real direction row per point is required')
            # At most 10000x3 scalar objects. Validate scalar types without
            # recursing through arbitrary caller-owned nested containers.
            if any(not isinstance(value,(int,float,np.integer,np.floating)) or isinstance(value,(bool,np.bool_))
                   for row in directions for value in row):
                raise ValueError('Bounded real direction scalars required')
            direction = directions
            direction_bytes = (sys.getsizeof(directions)
                +sum(sys.getsizeof(row)+sum(sys.getsizeof(value) for value in row) for row in directions)
                +len(points)*3*8)
    estimate = _resident_bytes(system)+len(tets)*384+maximum_traces*128+points.nbytes*2+direction_bytes+2**20
    if type(memory_budget_bytes) is not int or memory_budget_bytes <= 0 or estimate > memory_budget_bytes:
        raise MemoryError('Point location workspace exceeds its explicit budget')
    _finite_blocks(nodes,checkpoint);_finite_blocks(points,checkpoint)
    if np.any(tets<0) or np.any(tets>=len(nodes)):raise ValueError('Mesh node indices are invalid')
    points=points.astype(float,copy=False)
    if direction is not None:
        direction=np.asarray(direction,dtype=float)
        _finite_blocks(direction,checkpoint)
        if np.max(abs(np.linalg.norm(direction,axis=1)-1.)) > 1e-12:
            raise ValueError('One declared unit approach direction per point is required')
    if checkpoint is not None: checkpoint()
    vertices = nodes[tets]
    low, high = vertices.min(axis=1), vertices.max(axis=1)
    centers = (low+high)/2
    radius = float(np.max(np.linalg.norm((high-low)/2,axis=1)))
    spatial_tolerance = 64*np.finfo(float).eps*max(float(np.max(abs(nodes))), radius, np.finfo(float).tiny)
    tree = cKDTree(centers)
    trace_points, trace_elements, barycentric = [], [], []
    rows = []
    tol = 1e-12
    for pindex, point in enumerate(points):
        if checkpoint is not None: checkpoint()
        candidates = np.asarray(sorted(tree.query_ball_point(point,radius+spatial_tolerance)),dtype=np.int64)
        if len(candidates):
            keep = np.all(low[candidates] <= point+spatial_tolerance,axis=1) & np.all(high[candidates] >= point-spatial_tolerance,axis=1)
            candidates = candidates[keep]
        if not len(candidates): raise ValueError(f'Point {pindex} is outside the tetrahedral mesh')
        v = vertices[candidates]
        jacobian = np.swapaxes(v[:,1:]-v[:,:1],1,2)
        condition = np.linalg.cond(jacobian)
        if not np.isfinite(condition).all() or np.any(condition > 1e8):
            raise ValueError('Ill-conditioned containing-box tetrahedron prevents reliable trace location')
        inverse = np.linalg.inv(jacobian)
        lam = np.empty((len(candidates),4))
        lam[:,1:] = np.einsum('nij,nj->ni',inverse,point-v[:,0])
        lam[:,0] = 1-lam[:,1:].sum(axis=1)
        keep = np.all(lam >= -tol,axis=1) & np.all(lam <= 1+tol,axis=1)
        candidates, lam, inverse = candidates[keep], lam[keep], inverse[keep]
        if not len(candidates): raise ValueError(f'Point {pindex} is outside the tetrahedral mesh')
        if np.count_nonzero(np.all(lam>tol,axis=1)) > 1:
            raise ValueError('Overlapping strict tetrahedron interiors at an observation point')
        coefficients = np.column_stack((system.epsilon_F_m[candidates],system.mu_H_m[candidates],system.sigma_S_m[candidates]))
        material_interface = len(np.unique(coefficients,axis=0)) > 1
        geometric_count = len(candidates)
        if direction is not None:
            derivative = np.empty_like(lam)
            derivative[:,1:] = np.einsum('nij,j->ni',inverse,direction[pindex])
            derivative[:,0] = -derivative[:,1:].sum(axis=1)
            scale = np.max(abs(derivative),axis=1)
            # On each active face the approach derivative must not leave the
            # tetrahedron. A tangent direction retains both traces explicitly.
            keep = np.all((lam>tol) | (derivative >= -1e-12*scale[:,None]),axis=1)
            candidates,lam = candidates[keep],lam[keep]
            if not len(candidates): raise ValueError('Declared direction approaches outside the mesh')
        begin = len(trace_elements)
        if begin+len(candidates) > maximum_traces: raise MemoryError('Retained trace roster exceeds fixed cap')
        trace_points.extend([pindex]*len(candidates));trace_elements.extend(candidates.tolist());barycentric.extend(lam.tolist())
        rows.append(dict(point_index=pindex,trace_slice=[begin,len(trace_elements)],
            geometrically_containing_elements=geometric_count,material_interface=material_interface,
            declared_direction_applied=direction is not None,unique_selected_trace=len(candidates)==1))
    return dict(points_m=points.copy(),point_indices=np.asarray(trace_points,dtype=np.int64),
        element_ids=np.asarray(trace_elements,dtype=np.int64),barycentric=np.asarray(barycentric),
        rows=rows,estimated_workspace_bytes=estimate,coordinate_shift_used=False,
        favorable_trace_selection_used=False,physical_qualification=False)


def require_unique_traces(locations):
    """Explicit refusal for consumers that cannot retain every unresolved trace."""
    if any(not row['unique_selected_trace'] for row in locations['rows']):
        raise ValueError('Unresolved element trace ambiguity; no single field may be selected')
    return np.asarray(locations['element_ids']).copy()


def project_traces(mixed, high, low, locations, *, memory_budget_bytes, checkpoint=None):
    """Project both state components at all original trace locations; no solve."""
    if (not isinstance(high,np.ndarray) or not isinstance(low,np.ndarray)
            or high.dtype!=np.complex128 or low.dtype!=np.complex128
            or high.ndim!=2 or low.shape!=high.shape or high.shape[0]!=mixed.operator.shape[0]
            or not 1<=high.shape[1]<=8):
        raise ValueError('Original complex128 high/low buffers with matching shape required')
    raw_ids=locations['element_ids']
    if not isinstance(raw_ids,np.ndarray) or raw_ids.ndim!=1 or not 1<=len(raw_ids)<=65536:
        raise ValueError('Bounded stored trace indices required')
    for key,shape in [('point_indices',raw_ids.shape),('barycentric',(len(raw_ids),4))]:
        raw=locations[key]
        if not isinstance(raw,np.ndarray) or raw.shape!=shape:
            raise ValueError('Stored bounded point binding arrays required')
    raw_points=locations['points_m']
    if not isinstance(raw_points,np.ndarray) or raw_points.ndim!=2 or raw_points.shape[1]!=3 or not 1<=len(raw_points)<=10000:
        raise ValueError('Stored bounded physical point array required')
    # Include resident mixed/mesh buffers, all outputs and inputs before scans.
    # The 128MiB kernel reserve exceeds the complete legacy finiteness mask
    # (high.size bytes) plus the existing 128-point projector work estimates.
    resident=_resident_bytes(mixed)+_resident_bytes(locations)+high.nbytes+low.nbytes
    output_bytes=len(raw_ids)*3*high.shape[1]*16*3
    reserve=128*2**20+high.size
    estimate=resident+output_bytes+reserve
    if type(memory_budget_bytes) is not int or memory_budget_bytes<estimate:
        raise MemoryError('Aggregate retained point projection exceeds explicit budget')
    _finite_blocks(high,checkpoint);_finite_blocks(low,checkpoint)
    points = _real(locations['points_m'],'located points')
    ids = np.asarray(locations['element_ids'])
    pids = np.asarray(locations['point_indices'])
    lam = _real(locations['barycentric'],'located barycentric coordinates')
    mesh = mixed.electric_system
    if (ids.dtype.kind not in 'iu' or pids.dtype.kind not in 'iu' or ids.ndim != 1
            or pids.shape != ids.shape or not 1 <= len(ids) <= 65536
            or lam.shape != (len(ids),4) or np.any(ids<0) or np.any(ids>=len(mesh.tetrahedra))
            or np.any(pids<0) or np.any(pids>=len(points))):
        raise ValueError('Exact bounded point/element trace binding required')
    reconstructed = np.einsum('ni,nij->nj',lam,mesh.nodes_m[mesh.tetrahedra[ids]])
    tolerance = 128*np.finfo(float).eps*max(float(np.max(abs(mesh.nodes_m))),np.finfo(float).tiny)
    if np.max(abs(reconstructed-points[pids])) > tolerance:
        raise ValueError('Trace coordinates do not bind the original stored mesh point')
    # Existing projectors independently validate both state shapes, finite
    # complex values, original electric/face indexing and the explicit budget.
    kernel_budget=memory_budget_bytes-resident-output_bytes+high.nbytes+low.nbytes
    e = np.empty((len(ids),3,high.shape[1]),complex);h=np.empty_like(e);stokes=np.empty_like(e)
    for first in range(0,len(ids),128):
        if checkpoint is not None: checkpoint()
        end=min(first+128,len(ids))
        observed=project_fields_twofold(mixed,high,low,ids[first:end],lam[first:end],
            memory_budget_bytes=kernel_budget,checkpoint=checkpoint)
        e[first:end]=observed['E_V_m'];h[first:end]=observed['H_A_m']
        stokes[first:end]=project_magnetic_stokes_twofold(mesh,high[:mixed.electric_size],
            low[:mixed.electric_size],ids[first:end],memory_budget_bytes=kernel_budget,checkpoint=checkpoint)
    return dict(E_RMS_V_m=e,H_RMS_A_m=h,Stokes_H_RMS_A_m=stokes,
        points_m=points,point_indices=pids.copy(),element_ids=ids.copy(),barycentric=lam.copy(),rows=locations['rows'],
        state_components_consumed=['high','low'],state_recombined_before_projection=False,
        field_convention='RMS exp(+j omega t)',no_factor_or_solve=True,physical_qualification=False,
        continuous_material_interface_field_qualified=False)


def admit_native_arrays(metadata, arrays, *, source_basis_id):
    """Bind documented peak/RMS arrays to the fixed source/coordinate roster.

    This validates retained data semantics only. Native execution, raw exports,
    source and material proofs must be independently reviewed; labels here can
    never grant that evidence or physical eligibility.
    """
    scene=fixture_scene();order=scene['sources']['order']
    if (metadata.get('schema')!='metaclaw.hfss-floating-current-exports/1'
            or metadata.get('candidate_id')!=scene['study_id']
            or metadata.get('frequency_hz')!=scene['frequency_hz']
            or not isinstance(source_basis_id,str) or not source_basis_id.strip()
            or metadata.get('source_basis_id')!=source_basis_id
            or [r.get('case') for r in metadata.get('cases',[])]!=order
            or metadata.get('source_kind')!='impressed_surface_current'
            or metadata.get('native_modal_sign_map_used') is not False):
        raise ValueError('Native fixture/source/case identity differs')
    from .hfss60_current import documented_normalization
    if metadata.get('documented_conversion')!=documented_normalization():
        raise ValueError('Pinned documented peak/RMS conversion required; no fitted convention')
    plan=observation_plan(scene,arrays['points_m'])
    if not np.array_equal(np.asarray(arrays['jump_points_m']),np.asarray(plan['jump_plan']['points_m'])):
        raise ValueError('Original current jump coordinate order changed')
    currents=(np.asarray(scene['sources']['currents_real_A'])+1j*np.asarray(scene['sources']['currents_imag_A'])).T
    native=np.asarray(arrays['current_native_A'])
    if native.dtype!=np.complex128:raise ValueError('Original complex128 native current channels required')
    if native.shape!=(3,2) or not np.isfinite(native).all() or np.max(abs(native-math.sqrt(2)*currents))>1e-12:
        raise ValueError('Native currents do not match the actual fixed source columns')
    for row,expected in zip(metadata['cases'],native):
        for key in ('source_before','source_after'):
            record=row.get(key,{})
            actual=np.asarray(record.get('actual_native_current_real_A',[]))+1j*np.asarray(record.get('actual_native_current_imag_A',[]))
            if actual.shape!=(2,) or not np.isfinite(actual).all() or np.max(abs(actual-expected))>1e-12:
                raise ValueError('Native before/after current roster is inconsistent')
    result=dict(plan=plan,current_RMS_A=currents,source_order=order,
        fem_coherent='third independently solved RHS',hfss_coherent='native basis-source superposition',
        independent_native_evidence_verified=False,physical_qualification=False)
    for quantity in ('e','h'):
        raw=np.asarray(arrays[quantity+'_native']);rms=np.asarray(arrays[quantity+'_documented_rms'])
        jump=np.asarray(arrays['jump_'+quantity+'_native'])
        if any(v.dtype!=np.complex128 for v in (raw,rms,jump)):
            raise ValueError('Original complex128 signed native field channels required')
        if raw.shape!=(3,27,3) or jump.shape!=(3,2496,3) or not np.isfinite(raw).all() or not np.isfinite(jump).all():
            raise ValueError('Complete signed complex native field columns required')
        if rms.shape!=raw.shape or not np.array_equal(rms,raw/math.sqrt(2)):
            raise ValueError('Retained RMS fields differ from the one documented conversion')
        result[quantity+'_grid_RMS']=rms.copy();result[quantity+'_jump_RMS']=jump/math.sqrt(2)
    return result
