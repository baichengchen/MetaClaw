"""Coherent field recovery from actual native current-normalized E/H bases."""
import numpy as np


def coherent_fields(basis,scattering,incident,interpolation,*,reference_ohm=50.):
    basis=np.asarray(basis,dtype=complex);scattering=np.asarray(scattering,dtype=complex);incident=np.asarray(incident,dtype=complex)
    if scattering.ndim!=3 or scattering.shape[1]!=scattering.shape[2]:raise ValueError('Full square complex N-port response required')
    f,p=scattering.shape[:2]
    if basis.ndim!=3 or basis.shape[0]!=f or basis.shape[2]!=p or incident.shape!=(f,p):raise ValueError('Coherent basis/frequency/port shapes differ')
    if not all(np.isfinite(v).all() for v in (basis,scattering,incident)) or not np.isfinite(reference_ohm) or reference_ohm<=0:
        raise ValueError('Finite coherent basis and positive reference required')
    outgoing=np.einsum('fij,fj->fi',scattering,incident)
    current=(incident-outgoing)/np.sqrt(reference_ohm)
    raw=np.einsum('fop,fp->fo',basis,current)
    rows=[]
    for entry in interpolation:
        if not entry or any(type(i) is not int or not 0<=i<basis.shape[1] or not np.isfinite(w) or w<0 for i,w in entry):
            raise ValueError('Native collocation weights are invalid')
        if not np.isclose(sum(w for _,w in entry),1,rtol=0,atol=1e-12):raise ValueError('Native collocation weights must sum to one')
        rows.append(sum(raw[:,index]*weight for index,weight in entry))
    if len(rows)%6:raise ValueError('Every collocated point needs all six E/H components')
    values=np.array(rows).T.reshape(f,-1,6)
    return dict(E_V_m=values[:,:,:3],H_A_m=values[:,:,3:],port_current_A=current,
                phase_convention='RMS_exp_positive_j_omega_t')


def phase_snapshot(phasors,phase):
    """Physical instantaneous snapshot from RMS complex phasors, not an FDTD movie."""
    values=np.asarray(phasors,dtype=complex)
    if not np.isfinite(values).all() or not np.isfinite(phase):raise ValueError('Finite phasors and phase required')
    angle=float(phase)%(2*np.pi)
    return np.sqrt(2)*np.real(values*np.exp(1j*angle))
