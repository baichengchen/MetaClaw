"""Independent retained-field observations for the finite EPI control.

This module does not execute a solver or authenticate supplied arrays. It keeps
material-side sampling, source sheets, closed-surface current and local voltage
path observations separate from source-normalization and physical admission.
"""
from copy import deepcopy
import math
import numpy as np

from .interface60 import validate_electrode_control
from .bulk_calibration60 import (box_control_surface,partition_control_surface,surface_quadrature,
    observe_surface,power_balance,verify_normalization)
from .field_observations60 import project_points,volume_ohmic_loss,EPSILON_0


def control_observation_plan(record,axes_m,*,offset_um=1.,order=3,basis='collocated'):
    """Freeze physical surfaces away from material jumps and split interpolation cells.

    The source geometry stays unchanged. All node and staggered-center breaks
    partition the quadrature, so polynomial sampling never crosses an unlisted
    interpolation break. Material membership is assigned from actual prisms.
    """
    validate_electrode_control(record)
    if basis not in ('collocated','whitney'):raise ValueError('Explicit admitted field reconstruction basis required')
    if type(offset_um) not in (int,float) or offset_um not in (.25,.5,1.):
        raise ValueError("Prospective observation offsets are .25/.5/1 um")
    axes=[np.asarray(a,float) for a in axes_m]
    if len(axes)!=3 or any(a.ndim!=1 or len(a)<4 or not np.isfinite(a).all() or np.any(np.diff(a)<=0) for a in axes):
        raise ValueError("Exact monotonic native axes required")
    scene=record['scene'];bodies={b['object_id']:b for b in scene['numerical_geometry']['conductors']}
    output=[]
    for observed in record['observations']:
        body=bodies[observed['electrode_object_id']];xy=np.array(body['outer_um']);depth=body['thickness_um']
        lo=xy.min(axis=0);hi=xy.max(axis=0)
        bounds=[lo[0]-offset_um,lo[1]-offset_um,-depth-offset_um,hi[0]+offset_um,hi[1]+offset_um,offset_um]
        if bounds[1]<=1.:raise ValueError("Control surface would intersect impressed source sheet")
        if bounds[0]<=-15 or bounds[3]>=15 or bounds[1]<=-5 or bounds[4]>=10 or bounds[2]<=-3.75:
            raise ValueError("Control surface reaches the finite EPI exterior; choose an admitted smaller offset")
        feed=bodies[observed['feed_object_id']];fxy=np.array(feed['outer_um'])
        surface=box_control_surface([float(v)*1e-6 for v in bounds],feed_face='y-',
            feed_uv_bounds_m=[float(fxy[:,0].min())*1e-6,-depth*1e-6,float(fxy[:,0].max())*1e-6,0.])
        breaks=[sorted(set(a.tolist()+((a[:-1]+a[1:])/2).tolist()+([-depth*1e-6,0.] if q==2 else [])))
                for q,a in enumerate(axes)]
        surface=partition_control_surface(surface,breaks)
        quadrature=surface_quadrature(surface,order=order)
        patches={}
        for patch in surface['patches']:
            q=quadrature[patch['id']];points=q['points_m'];count=len(points)
            # All exterior surfaces are displaced from the electrode; the feed
            # patch is strictly within the actual neck cross-section. Panels
            # have already been split at the horizontal EPI/vacuum interface.
            if patch['role']=='feed':sigma=np.full(count,feed['conductivity_S_m']);eps=np.ones(count)
            else:sigma=np.where(points[:,2]<0.,5.,0.);eps=np.where(points[:,2]<0.,11.9,1.)
            patches[patch['id']]=dict(**q,conductivity_S_m=sigma,dielectric_loss_S_m=np.zeros(count),
                epsilon_real_F_m=eps*EPSILON_0)
        output.append(dict(port_id=observed['port_id'],surface=surface,samples=patches,
            bounds_m=[float(v)*1e-6 for v in bounds],electrode=deepcopy(body)))
    return dict(schema='metahz.rfic60-electrode-observation-plan/1',candidate_id=scene['candidate_id'],
        offset_um=float(offset_um),quadrature_order=order,controls=output,
        field_basis=basis,material_membership='Explicit feed metal; exterior EPI below z=0, vacuum above',
        interpolation_material_error_qualified=False,physical_eligibility=False)


def _interior_paths(body,*,order=6):
    xy=np.array(body['outer_um']);low=np.r_[xy.min(axis=0),body['z_min_um']]*1e-6
    high=np.r_[xy.max(axis=0),body['z_min_um']+body['thickness_um']]*1e-6
    center=(low+high)/2;g,w=np.polynomial.legendre.leggauss(order);paths=[]
    for axis in range(3):
        # The central half avoids interpreting interface-averaged normal E as
        # a pointwise conductor field. It is a sampled interior criterion only.
        a=center.copy();b=center.copy();a[axis]=(3*low[axis]+high[axis])/4;b[axis]=(low[axis]+3*high[axis])/4
        delta=b-a;points=a[None]+(g[:,None]+1)*delta[None]/2
        paths.append(dict(points_m=points,vector_weights_m=w[:,None]*delta[None]/2))
    return paths


def observe_control_fields(record,axes_m,native_eh_operator,state_high,state_low,physical_epsr,
                           frequency_hz,port_voltage_rms_V,*,normalization,offset_um=1.,order=3,
                           checkpoint=None,sample_sink=None,basis='collocated'):
    """Project both retained field components before current/power integration."""
    plan=control_observation_plan(record,axes_m,offset_um=offset_um,order=order,basis=basis)
    if type(frequency_hz) not in (int,float) or not math.isfinite(frequency_hz) or frequency_hz<=0:
        raise ValueError("Direct finite frequency required")
    ids=[p['id'] for p in record['scene']['ports']];count=len(ids)
    voltage=np.asarray(port_voltage_rms_V,complex)
    if voltage.shape!=(count,count) or not np.isfinite(voltage).all():
        raise ValueError("Complete independently retained port voltage matrix required")
    norm=verify_normalization(normalization);scale=norm['amplitude_to_rms']
    rows=[]
    for port_index,control in enumerate(plan['controls']):
        samples=deepcopy(control['samples'])
        # Bounded batching avoids one giant CSR; each field projection contains
        # both high and low compensated state components.
        sample_rows=list(samples.values())
        points=np.concatenate([sample['points_m'] for sample in sample_rows])
        projected=[]
        for begin in range(0,len(points),12000):
            projected.append(project_points(axes_m,points[begin:begin+12000],native_eh_operator,
                state_high,state_low,basis=basis,checkpoint=checkpoint))
            if checkpoint:checkpoint()
        projected=np.concatenate(projected);offset=0
        for sample in sample_rows:
            fields=projected[offset:offset+len(sample['points_m'])];offset+=len(fields)
            sample['E']=fields[:,:3,:].transpose(2,0,1)[None]
            sample['H']=fields[:,3:,:].transpose(2,0,1)[None]
        if sample_sink:sample_sink(control['port_id'],control['surface'],samples)
        flux=observe_surface(control['surface'],[frequency_hz],ids,samples,normalization=normalization)
        loss=volume_ohmic_loss(axes_m,physical_epsr,frequency_hz,state_high,state_low,bounds_m=control['bounds_m'])[None]*scale**2
        if checkpoint:checkpoint()
        balance=power_balance(flux,loss)
        drops=[]
        for path in _interior_paths(control['electrode']):
            fields=project_points(axes_m,path['points_m'],native_eh_operator,state_high,state_low,basis=basis,checkpoint=checkpoint)
            drops.append(np.einsum('pcs,pc->s',fields[:,:3,:]*scale,path['vector_weights_m']))
        drop=np.max(np.abs(drops),axis=0)
        denominator=np.maximum(abs(voltage[port_index]),np.finfo(float).tiny)
        rows.append(dict(port_id=control['port_id'],flux=flux,enclosed_loss_W=loss,power_balance=balance,
            sampled_interior_voltage_drop_V=drop,sampled_interior_nonuniformity_relative=drop/denominator,
            limitations=['Field interpolation near material interfaces still requires refinement',
                'Central-half paths do not establish a maximum over every electrode point',
                'Enclosed dissipation uses the native dual-volume constitutive model, not measured loss']))
    return dict(schema='metahz.rfic60-electrode-field-observations/1',candidate_id=plan['candidate_id'],
        frequency_hz=float(frequency_hz),offset_um=float(offset_um),quadrature_order=order,controls=rows,
        field_basis=basis,
        gates=deepcopy(record['gates']),native_evidence_verified=False,physical_eligibility=False,
        scope='Raw field observations; no artifact provenance or compact-boundary qualification inferred')
