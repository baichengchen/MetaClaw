"""Complex RMS embedded-field composition with full-sphere power ownership."""
import math
import numpy as np
from metaclaw_core.rfdesign.units import FREE_SPACE_IMPEDANCE_OHM
from metaclaw_solvers.rfic_inverse.coupling import finite_array


def gauss_sphere(theta_count, phi_count):
    """Gauss-Legendre in cos(theta), uniform nonduplicated phi; no pole samples."""
    if type(theta_count) is not int or type(phi_count) is not int or not 2 <= theta_count <= 256 or not 4 <= phi_count <= 2048:
        raise ValueError('Bounded angular counts2..256 by4..2048 required')
    x, weights = np.polynomial.legendre.leggauss(theta_count)
    theta = np.arccos(x[::-1])
    phi = 2*np.pi*np.arange(phi_count)/phi_count
    return {'theta_rad': np.repeat(theta, phi_count), 'phi_rad': np.tile(phi, theta_count),
            'weights_sr': np.repeat(weights[::-1], phi_count)*2*np.pi/phi_count,
            'quadrature': {'method': 'gauss_legendre_cos_theta_uniform_phi',
                           'theta_count': theta_count, 'phi_count': phi_count,
                           'domain': 'full_sphere', 'duplicate_phi_endpoint': False,
                           'pole_policy': 'no poles; local theta_phi basis at each angle'}}


def validate_field_bundle(bundle, antenna_s, *, tolerance=1e-7):
    """Validate one frequency's complete passive network/vector field basis.

The metadata assertion of geometry provenance must come from the admitted
adapter. These tests detect mathematical inconsistency, not forged provenance.
"""
    if not math.isfinite(tolerance) or not 0 < tolerance < .01:
        raise ValueError('Explicit positive numerical power tolerance required')
    normalization = bundle.get('normalization', {})
    expected = {'phasor': 'exp_positive_jwt', 'outgoing': 'exp_negative_jkr',
                'amplitude': 'rms', 'field': 'rE_exp_positive_jkr_per_incident_sqrt_w',
                'unit': 'V/sqrt(W)', 'polarization_components': ['theta','phi'],
                'wave_definition': 'rms_real_reference_power'}
    if normalization != expected:
        raise ValueError('Unknown or inconsistent vector field normalization; explicit adapter conversion required')
    s = finite_array(antenna_s, ndim=2)
    f = finite_array(bundle['fields'], ndim=3)
    ports = bundle['port_ids']
    if len(set(ports)) != len(ports) or s.shape != (len(ports),len(ports)) or f.shape[0] != len(ports) or f.shape[2] != 2:
        raise ValueError('Ordered complete port/vector axes required')
    if bundle.get('network_port_ids') != ports or bundle.get('basis_excitation_port_ids') != ports:
        raise ValueError('Network, field and excitation port ordering differ')
    binding = bundle.get('binding', {})
    required = {'design_id','design_revision_id','architecture','technology_id','analysis_id','geometry_artifact_id','network_artifact_id','field_artifact_id'}
    if set(binding) != required or any(not isinstance(v,str) or not v for v in binding.values()):
        raise ValueError('Explicit design, process, geometry, network and field provenance required')
    if bundle.get('network_binding') != binding:
        raise ValueError('Network and field provenance differ')
    frequency = bundle.get('frequency_hz')
    if not isinstance(frequency,(int,float)) or not math.isfinite(frequency) or frequency <= 0:
        raise ValueError('Positive bound frequency required')
    if bundle.get('network_frequency_hz') != frequency:
        raise ValueError('Network and field frequency differ')
    refs = np.asarray(bundle.get('reference_impedance_ohm'),float)
    if refs.shape != (len(ports),) or not np.all(np.isfinite(refs)) or np.any(refs<=0):
        raise ValueError('Real positive per-port wave reference required')
    planes = bundle.get('reference_plane_ids',[])
    if len(planes)!=len(ports) or len(set(planes))!=len(ports) or not all(isinstance(v,str) and v for v in planes):
        raise ValueError('Explicit distinct port reference planes required')
    origin=np.asarray(bundle.get('phase_origin_m'),float)
    if origin.shape != (3,) or not np.all(np.isfinite(origin)) or bundle.get('coordinate_frame')!='right_handed_cartesian_xyz':
        raise ValueError('Finite common field phase origin and coordinate frame required')
    q = bundle['quadrature']
    expected_grid = gauss_sphere(q['theta_count'], q['phi_count'])
    if q != expected_grid['quadrature']:
        raise ValueError('Unsupported angular integration policy')
    for key in ('theta_rad','phi_rad','weights_sr'):
        values = np.asarray(bundle[key], float)
        expected_values = expected_grid[key]
        if values.shape != expected_values.shape or not np.all(np.isfinite(values)) or not np.allclose(values,expected_values,rtol=0,atol=1e-13):
            raise ValueError('Full-sphere quadrature axes/weights mismatch: '+key)
    if f.shape[1] != len(bundle['weights_sr']):
        raise ValueError('Field angle axis does not match integration samples')
    if bundle.get('exterior') != 'homogeneous_lossless_free_space':
        raise ValueError('This radiation adapter only admits homogeneous free space')
    if bundle.get('evidence_domain') not in ('analytical', 'surrogate', 'em_extracted', 'integrated_cosim', 'measured'):
        raise ValueError('Field evidence domain required')
    owners = bundle['radiation_ownership']
    scope = owners['radiation_scope']
    driven, included, omitted = (set(owners[k]) for k in ('driven_owner_ids','included_owner_ids','omitted_owner_ids'))
    if not driven or included & omitted or included | omitted != driven:
        raise ValueError('Driven radiation owners must be partitioned exactly once')
    if scope == 'complete_assembly':
        if omitted or not owners.get('complete_attachment_basis'):
            raise ValueError('Complete radiation needs all driven owners and their attachment basis')
    elif scope == 'assembly_with_bounded_omissions':
        bound = owners.get('omission_bound', {})
        for key in ('comparison_artifact_id','frequency_hz','word_ids','angular_regions',
                    'absolute_field_error_v','peak_eirp_error_w','cross_polar_error_w','backward_error_w'):
            if key not in bound:
                raise ValueError('Direction-specific omission qualification missing: '+key)
        if not omitted:
            raise ValueError('Bounded omissions require named omitted owners')
        if bound['frequency_hz']!=frequency or not bound['word_ids'] or not bound['angular_regions'] or not bound['comparison_artifact_id']:
            raise ValueError('Omission bound must cover named words, frequency and angular regions')
        for key in ('absolute_field_error_v','peak_eirp_error_w','cross_polar_error_w','backward_error_w'):
            if type(bound[key]) not in (int,float) or not math.isfinite(bound[key]) or bound[key]<0:
                raise ValueError('Finite nonnegative omission error required: '+key)
    elif scope != 'antenna_subsystem':
        raise ValueError('Unknown radiation ownership scope')
    gram = np.einsum('pac,qac,a->pq', f.conj(), f, bundle['weights_sr'])/FREE_SPACE_IMPEDANCE_OHM
    accepted = np.eye(len(ports))-s.conj().T@s
    loss = accepted-gram
    minimums = {'radiation': float(np.linalg.eigvalsh(gram).min()),
                'accepted': float(np.linalg.eigvalsh(accepted).min()),
                'unradiated_loss': float(np.linalg.eigvalsh(loss).min())}
    if min(minimums.values()) < -tolerance:
        raise ValueError('Passive field/network energy inconsistency: '+str(minimums))
    return {'status':'pass','radiation_matrix':gram,'loss_matrix':loss,
            'minimum_eigenvalues':minimums,'tolerance':tolerance,
            'radiation_scope':scope,'physical_qualification':'not_established_by_algebra'}


def reconstruct(bundle, incident, reflected, source_available_power_w=None, *, tolerance=1e-7):
    a,b = finite_array(incident,ndim=1),finite_array(reflected,ndim=1)
    f=finite_array(bundle['fields'],ndim=3)
    if a.shape != b.shape or a.shape != (f.shape[0],):
        raise ValueError('Field and solved wave port counts differ')
    if 'network_s' not in bundle:
        raise ValueError('Field reconstruction requires its bound full passive network')
    validation=validate_field_bundle(bundle,bundle['network_s'],tolerance=tolerance)
    if not np.allclose(b,np.asarray(bundle['network_s'])@a,rtol=1e-10,atol=1e-12):
        raise ValueError('Reflected waves do not belong to bound antenna network')
    field=np.einsum('p,pac->ac',a,f)
    intensity=np.sum(abs(field)**2,axis=1)/FREE_SPACE_IMPEDANCE_OHM
    radiated=float(np.dot(intensity,bundle['weights_sr']))
    matrix_power=float(np.vdot(a,validation['radiation_matrix']@a).real)
    incident_power=float(np.vdot(a,a).real)
    reflected_power=float(np.vdot(b,b).real)
    accepted=incident_power-reflected_power
    if abs(radiated-matrix_power)>tolerance*max(incident_power,1e-20):
        raise ValueError('Direct quadrature and radiation matrix disagree')
    def divided(denominator):
        return None if denominator <= 1e-20 else 4*np.pi*intensity/denominator
    if source_available_power_w is not None and (not math.isfinite(source_available_power_w) or source_available_power_w<=0):
        raise ValueError('Available source power must be finite positive or unavailable')
    return {'field_rms_radius_stripped_v':field,'intensity_w_per_sr':intensity,
            'eirp_w':4*np.pi*intensity,'radiated_power_w':radiated,
            'incident_power_w':incident_power,'reflected_power_w':reflected_power,'accepted_power_w':accepted,
            'unradiated_power_w':accepted-radiated,'radiation_efficiency':None if accepted<=1e-20 else radiated/accepted,
            'directivity':divided(radiated),'accepted_power_gain':divided(accepted),
            'incident_power_realized_gain':divided(incident_power),
            'source_available_power_transfer':None if source_available_power_w is None else divided(source_available_power_w),
            'denominators':{'directivity':'full-sphere radiated power','accepted_power_gain':'net accepted power at this passive basis',
                            'incident_power_realized_gain':'total incident wave power at this passive basis',
                            'source_available_power_transfer':'external available RF source power; includes active gain'},
            'radiation_scope':validation['radiation_scope'],'evidence_domain':bundle['evidence_domain'],
            'theta_rad':np.asarray(bundle['theta_rad']), 'phi_rad':np.asarray(bundle['phi_rad']),
            'power_matrix_agreement_w':abs(radiated-matrix_power),
            'complete_transmitter_claim':validation['radiation_scope']=='complete_assembly'}


def peak_metrics(pattern, target_theta_rad, target_phi_rad, half_angle_rad):
    """Full-domain sector maxima, explicitly not an unresolved local sidelobe claim."""
    if not 0 < half_angle_rad < np.pi/2:
        raise ValueError('Finite main-lobe exclusion cone required')
    if not math.isfinite(target_theta_rad) or not 0<=target_theta_rad<=np.pi or not math.isfinite(target_phi_rad):
        raise ValueError('Finite spherical target direction required')
    theta,phi=np.asarray(pattern['theta_rad']),np.asarray(pattern['phi_rad'])
    power=np.asarray(pattern['eirp_w'])
    def distances(azimuth):
        dot=np.cos(theta)*math.cos(target_theta_rad)+np.sin(theta)*math.sin(target_theta_rad)*np.cos(phi-azimuth)
        return np.arccos(np.clip(dot,-1,1))
    target_distance=distances(target_phi_rad)
    mirror_distance=distances(target_phi_rad+np.pi)
    def maximum(mask):
        indices=np.flatnonzero(mask)
        if len(indices)==0:
            return None
        i=int(indices[np.argmax(power[indices])])
        return {'sample_index':i,'theta_rad':float(theta[i]),'phi_rad':float(phi[i]),'eirp_w':float(power[i])}
    return {'requested_sector_peak':maximum(target_distance<=half_angle_rad),
            'mirrored_sector_peak':maximum(mirror_distance<=half_angle_rad),
            'global_peak':maximum(np.ones(len(theta),bool)),
            'outside_fixed_cone_sector_maximum':maximum(target_distance>half_angle_rad),
            'mask':{'method':'fixed_cone','half_angle_rad':half_angle_rad,'companion_absorbed':False},
            'sidelobe_assessment':{'outcome':'inconclusive','reason_code':'LOCAL_PEAK_BASIN_REFINEMENT_NOT_IMPLEMENTED'},
            'scope':'sampled full sphere; sector maxima are not distinct-local-sidelobe metrics'}
