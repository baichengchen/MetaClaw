"""Restricted PNGF update/port channels on the exact common physical grid.

The update support is measured from constitutive operator differences, including
partially occupied edge cells. Port paths are fixed weighted source/measurement
channels rather than thousands of independently retained design columns.
"""
from copy import deepcopy
import numpy as np
from .constitutive import lower_geometry
from .geometry import resolve_seed,compile_candidate
import math


def full_material_scene(lowered):
    scene=deepcopy(lowered['scene'])
    materials={tuple(r[:4]):list(r[4:]) for r in scene['fixed_material_edges']}
    for key,er,sigma in zip(scene['selected_edges'],lowered['contrast_epsilon_r'],lowered['contrast_sigma_S_m']):
        if er or sigma:
            old=materials.get(tuple(key),[4.1,0.])
            epsilon,conductivity=float(old[0]+er),float(old[1]+sigma)
            if epsilon<1-1e-10 or conductivity<-1e-8:raise ValueError('Fresh material replacement is not passive')
            materials[tuple(key)]=[max(1.,epsilon),max(0.,conductivity)]
    scene['fixed_material_edges']=[[*key,*value] for key,value in sorted(materials.items())]
    return scene


def port_projections(lowered,update_indices=()):
    sources=lowered['source_current_density_A_m2'];voltage=lowered['voltage_weights_m']
    indices=list(map(int,update_indices));d=len(indices);p=sources.shape[1]
    source_rows=[[i,k,1.] for i,k in enumerate(indices)]
    measure_rows=deepcopy(source_rows)
    source_rows.extend([int(port)+d,int(edge),float(sources[edge,port])] for edge,port in zip(*np.nonzero(sources)))
    measure_rows.extend([int(port)+d,int(edge),float(voltage[port,edge])] for port,edge in zip(*np.nonzero(voltage)))
    return dict(count=d+p,source_triplets=source_rows,measurement_triplets=measure_rows)


def streamed_projections(lowered,update_indices):
    """Keep only physical port channels in the augmented factorization."""
    value=port_projections(lowered)
    value['stream_update_indices']=list(map(int,update_indices))
    return value


def stream_plan(maxwell_unknowns,update_count,port_count,observation_count,frequencies_Hz,
                *,factor_seconds=None,rhs_seconds=None,build_seconds=None,operation_seconds=1200):
    """Account each frequency's single factor and bounded sequential RHS work.

    Missing timings never mean zero cost. A full frequency block is admitted
    only when actual factor/RHS/build measurements fit its operation allowance.
    """
    values=(maxwell_unknowns,update_count,port_count,observation_count)
    if any(type(v) is not int or v<0 for v in values) or maxwell_unknowns<1 or port_count<1:
        raise ValueError('Explicit positive operator/port and nonnegative projection sizes required')
    frequencies=list(frequencies_Hz)
    if not frequencies or len(set(frequencies))!=len(frequencies) or any(type(f) not in (int,float) or not math.isfinite(f) or f<=0 for f in frequencies):
        raise ValueError('Distinct finite frequency blocks required')
    for duration in (factor_seconds,rhs_seconds,build_seconds):
        if duration is not None and (type(duration) not in (int,float) or not math.isfinite(duration) or duration<0):
            raise ValueError('Measured nonnegative timings required')
    schur=port_count+observation_count;retained=update_count+schur;rhs=update_count+port_count
    measured=all(v is not None for v in (factor_seconds,rhs_seconds,build_seconds))
    seconds=None if not measured else build_seconds+factor_seconds+rhs*rhs_seconds
    return dict(schema='metahz.rfic-streamed-bank-plan/1',maxwell_unknowns=maxwell_unknowns,
        factor_schur_dimension=schur,retained_matrix_dimension=retained,
        full_fixed_material_geometry_retained=True,factorizations_per_frequency=1,
        update_rhs_per_frequency=update_count,port_rhs_per_frequency=port_count,
        maximum_defect_corrections_per_rhs=3,coherent_check_rhs_per_frequency=1,
        resident_full_rhs_vectors=2,maximum_rhs_batch=1,
        full_rhs_workspace_bytes=(maxwell_unknowns+schur)*32,
        retained_bytes_per_frequency=retained**2*16,
        frequencies_Hz=frequencies,frequency_blocks=len(frequencies),
        streamed_rhs_total=rhs*len(frequencies),factorizations_total=len(frequencies),
        projected_seconds_per_frequency=seconds,projected_total_seconds=None if seconds is None else seconds*len(frequencies),
        timings_measured=measured,operation_seconds=operation_seconds,
        single_frequency_fits_operation=bool(measured and seconds<=operation_seconds),
        policy='One exact frequency factor plus streamed RHS per operation; no unmeasured bank launch or cross-operation live factor reuse')


def reduced_candidate(geometry,*,field_samples=1):
    seed=resolve_seed()
    if geometry['revision']!=seed['revision'] or geometry.get('search_revision')!=seed.get('search_revision'):
        raise ValueError('Reduced bank requires the exact admitted seed and width catalogue')
    baseline=lower_geometry(seed,field_samples=field_samples)
    axes=baseline['scene']['axes_m']
    candidate=lower_geometry(geometry,axes_m=axes,field_samples=field_samples)
    maximum=compile_candidate({s['id']:s['maximum'] for s in seed['search_space']})
    envelope=lower_geometry(maximum,axes_m=axes,field_samples=field_samples)
    for other in (candidate,envelope):
        if other['scene']['selected_edges']!=baseline['scene']['selected_edges'] or not np.array_equal(other['source_current_density_A_m2'],baseline['source_current_density_A_m2']) or not np.array_equal(other['voltage_weights_m'],baseline['voltage_weights_m']):
            raise ValueError('Edit changed source/measurement definitions or selected-grid identity')
    delta_sigma=candidate['contrast_sigma_S_m']-baseline['contrast_sigma_S_m']
    delta_epsilon=candidate['contrast_epsilon_r']-baseline['contrast_epsilon_r']
    max_sigma=envelope['contrast_sigma_S_m']-baseline['contrast_sigma_S_m']
    max_epsilon=envelope['contrast_epsilon_r']-baseline['contrast_epsilon_r']
    union=(abs(max_sigma)>1e-8)|(abs(max_epsilon)>1e-12)
    changed=(abs(delta_sigma)>1e-8)|(abs(delta_epsilon)>1e-12)
    if np.any(changed&~union):raise ValueError('Candidate operator extends outside the admitted update union')
    if np.any(delta_sigma < -1e-8):raise ValueError('Initial seed-background catalogue admits conductor additions only')
    if np.any(np.any(baseline['source_current_density_A_m2']!=0,axis=1)&union):
        raise ValueError('Material edit changes an impressed source path; fixed B is not qualified')
    indices=np.flatnonzero(union)
    return dict(lowered=candidate,scene=full_material_scene(baseline),projections=streamed_projections(baseline,indices),
        update_indices=indices,contrast_sigma_S_m=delta_sigma[indices],contrast_epsilon_r=delta_epsilon[indices],
        basis_revision='rfic-seed-background-projected-update-v1',background_parameters=seed['parameters'],
        direct_candidate_scene=full_material_scene(candidate))
