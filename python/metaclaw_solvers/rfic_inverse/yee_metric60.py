"""Source-bound native curl/metric audit; no solve or physical admission.

Physical arrays are never replaced. Positive auxiliary matrices are explicitly
preconditioner proposals and are not used as the outer Maxwell operator.
"""
from __future__ import annotations
import math
import numpy as np
from scipy import sparse
from .field_observations60 import _axes,component_shapes,electric_dual_volumes


def curl_metrics(axes_m, topology_record, *, memory_budget_bytes=1024*2**20):
    axes=_axes(axes_m);t=topology_record;n=np.array([len(a)-1 for a in axes]);nodes=n+1
    es,hs=component_shapes(axes)
    edge_shapes=[tuple(n[q] if q==c else nodes[q] for q in range(3)) for c in range(3)]
    face_shapes=[tuple(nodes[q] if q==c else n[q] for q in range(3)) for c in range(3)]
    eb=np.r_[0,np.cumsum([math.prod(s) for s in edge_shapes])]
    fb=np.r_[0,np.cumsum([math.prod(s) for s in face_shapes])]
    prospective=256*int(fb[-1])+160*int(eb[-1])
    if type(memory_budget_bytes) is not int or prospective>memory_budget_bytes:
        raise MemoryError('Prospective curl topology allocation exceeds RAM ceiling')
    if t['incidence'].shape!=(int(eb[-1]),math.prod(nodes)):
        raise ValueError('Full node/edge topology differs from actual axes')
    rr=[];cc=[];vv=[];selected=[];face_coordinates=[];electric_coordinates=[]
    for c,shape in enumerate(face_shapes):
        xyz=np.indices(shape,dtype=np.int64).reshape((3,-1),order='F');rows=np.arange(math.prod(shape))+fb[c]
        u=(c+1)%3;v=(c+2)%3
        for component,shift,sign in [(u,None,1),(u,v,-1),(v,u,1),(v,None,-1)]:
            idx=xyz.copy()
            if shift is not None:idx[shift]+=1
            s=edge_shapes[component]
            cols=eb[component]+idx[0]+s[0]*(idx[1]+s[1]*idx[2])
            rr.append(rows);cc.append(cols);vv.append(np.full(len(rows),sign,dtype=float))
        actual=np.indices(hs[c],dtype=np.int64).reshape((3,-1),order='F');actual[c]+=1
        selected.append(fb[c]+actual[0]+shape[0]*(actual[1]+shape[1]*actual[2]));face_coordinates.append(actual)
        ex=np.indices(es[c],dtype=np.int64).reshape((3,-1),order='F')
        for q in range(3):
            if q!=c:ex[q]+=1
        electric_coordinates.append(ex)
    full_curl=sparse.csr_matrix((np.concatenate(vv),(np.concatenate(rr),np.concatenate(cc))),shape=(int(fb[-1]),int(eb[-1])))
    selected=np.concatenate(selected);hxyz=np.concatenate(face_coordinates,axis=1);exyz=np.concatenate(electric_coordinates,axis=1)
    native_incidence=full_curl[selected][:,t['native_full_edge_indices']].tocsr()
    coo=native_incidence.tocoo();eb_native=np.r_[0,np.cumsum([math.prod(s) for s in es])];hb_native=np.r_[0,np.cumsum([math.prod(s) for s in hs])]
    ec=np.searchsorted(eb_native[1:],coo.col,side='right');hc=np.searchsorted(hb_native[1:],coo.row,side='right')
    d=3-ec-hc
    if np.any(ec==hc) or np.any(d<0) or np.any(d>2):raise ValueError('Invalid oriented curl incidence')
    de_values=np.empty(len(coo.data));dh_values=np.empty(len(coo.data))
    center_steps=[np.diff((a[:-1]+a[1:])/2) for a in axes]
    for q in range(3):
        mask=d==q
        de_values[mask]=coo.data[mask]/np.diff(axes[q])[hxyz[q,coo.row[mask]]]
        dh_values[mask]=coo.data[mask]/center_steps[q][exyz[q,coo.col[mask]]-1]
    de=sparse.csr_matrix((de_values,(coo.row,coo.col)),shape=native_incidence.shape)
    dh=sparse.csr_matrix((dh_values,(coo.col,coo.row)),shape=native_incidence.shape[::-1])
    ve=electric_dual_volumes(axes);vh=[];areas=[]
    for c,shape in enumerate(hs):
        factors=[center_steps[q] if q==c else np.diff(axes[q]) for q in range(3)]
        volume=factors[0][:,None,None]*factors[1][None,:,None]*factors[2][None,None,:]
        vh.append(volume.ravel(order='F'))
        area=volume/factors[c].reshape(tuple(len(factors[c]) if q==c else 1 for q in range(3)))
        areas.append(area.ravel(order='F'))
    return dict(full_curl_incidence=full_curl,native_curl_incidence=native_incidence,DE=de,DH=dh,
        electric_dual_volumes_m3=ve,magnetic_dual_volumes_m3=np.concatenate(vh),
        native_face_areas_m2=np.concatenate(areas),native_face_full_indices=selected,
        electric_node_indices=exyz,magnetic_node_indices=hxyz,
        center_steps_m=center_steps,prospective_allocation_bytes=prospective,
        dual_width_definition='difference of rounded neighboring arithmetic centers; native operation order',
        physical_qualification=False)


def stretched_materials(axes_m, metric_record, physical_epsr, physical_mur, *,
                        pml_cells, maximum_stretch, stretch_power):
    """Reproduce explicit retained native PML tensors without altering inputs."""
    axes=_axes(axes_m);n=[len(a)-1 for a in axes]
    if (type(pml_cells) is not int or pml_cells<0 or 2*pml_cells>=min(n)
            or not math.isfinite(maximum_stretch) or maximum_stretch<0
            or not math.isfinite(stretch_power) or stretch_power<=0):
        raise ValueError('Explicit finite native PML parameters required')
    exyz=metric_record['electric_node_indices'];hxyz=metric_record['magnetic_node_indices'];es,hs=component_shapes(axes)
    eps=np.asarray(physical_epsr,complex);mu=np.asarray(physical_mur,complex)
    if (eps.shape!=(exyz.shape[1],) or mu.shape!=(hxyz.shape[1],)
            or not np.isfinite(eps).all() or not np.isfinite(mu).all() or np.any(eps==0) or np.any(mu==0)):
        raise ValueError('Complete finite nonzero original constitutive arrays required')
    electrical=[];magnetic=[]
    for count in n:
        ee=np.ones(count+1,dtype=complex);hh=np.ones(count,dtype=complex)
        if pml_cells:
            se=np.array([-maximum_stretch*((pml_cells-i)/pml_cells)**stretch_power for i in range(pml_cells)])
            sh=np.array([-maximum_stretch*((pml_cells-(i+.5))/pml_cells)**stretch_power for i in range(pml_cells)])
            for i in range(count):
                if i<pml_cells:ee[i]+=1j*se[i];hh[i]+=1j*sh[i]
                elif i>=count-pml_cells:
                    if i!=count-pml_cells:ee[i]+=1j*se[count-i]
                    hh[i]+=1j*sh[count-1-i]
        electrical.append(ee);magnetic.append(hh)
    eps=eps.copy();mu=mu.copy();eo=ho=0
    for c in range(3):
        ne=math.prod(es[c]);nh=math.prod(hs[c]);u=(c+1)%3;v=(c+2)%3
        ei=exyz[:,eo:eo+ne];hi=hxyz[:,ho:ho+nh]
        eps[eo:eo+ne]*=(electrical[u][ei[u]]*electrical[v][ei[v]]/magnetic[c][ei[c]])
        mu[ho:ho+nh]*=(magnetic[u][hi[u]]*magnetic[v][hi[v]]/electrical[c][hi[c]])
        eo+=ne;ho+=nh
    return dict(epsr=eps,mur=mu,original_materials_changed=False,physical_qualification=False)
