"""Common RF port reconstruction; no solver dispatch or geometry assumptions."""
import numpy as np


def observables(voltage, current, z0=50.):
    """Stable power-wave reflection, including finite S11 for open/short loads.

    No clipping or phase correction is applied. An exactly vanishing incident
    wave is marked invalid. Infinite impedance is allowed for a nonzero open
    voltage; it does not contaminate the directly calculated reflection.
    """
    if not np.isfinite(z0) or z0 <= 0:
        raise ValueError('Reference impedance must be finite, real and positive')
    v, i = np.broadcast_arrays(np.asarray(voltage, dtype=np.complex128),
                               np.asarray(current, dtype=np.complex128))
    scale = np.maximum(np.abs(v), np.abs(z0*i))
    vn = np.divide(v, scale, out=np.zeros_like(v), where=scale>0)
    zn = np.divide(z0*i, scale, out=np.zeros_like(i), where=scale>0)
    incident = vn+zn
    valid = (scale>0)&(abs(incident)>0)&np.isfinite(v)&np.isfinite(i)
    s11 = np.divide(vn-zn, incident, out=np.full_like(v, np.nan+0j), where=valid)
    impedance = np.divide(v, i, out=np.full_like(v, np.inf+0j), where=i!=0)
    impedance = np.where((v==0)&(i==0), np.nan+0j, impedance)
    return {'voltage':v, 'current':i, 's11':s11, 'impedance_ohm':impedance,
            'incident_wave':(v+z0*i)/(2*np.sqrt(z0)),
            'reflected_wave':(v-z0*i)/(2*np.sqrt(z0)),
            'excitation_valid':valid}

