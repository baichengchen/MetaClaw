"""Compare retained quadratures of the same solved complex embedded basis."""
import math
import numpy as np
from metaclaw_solvers.rfic_assembly import validate_field_bundle


def compare_quadrature(coarse,fine,*,absolute_power_tolerance=.002,relative_matrix_tolerance=.02):
    """Bound sampled radiated-power changes for every coherent incident vector.

    This is a two-grid numerical comparison, not a proven continuous-domain
    error bound. It does not establish peak, sidelobe, mesh or domain convergence.
    """
    for value in (absolute_power_tolerance,relative_matrix_tolerance):
        if type(value) not in (int,float) or not math.isfinite(value) or not 0<value<=.1:
            raise ValueError('Explicit positive refinement tolerances at most0.1 required')
    for key in ('frequency_hz','port_ids','reference_impedance_ohm','reference_plane_ids',
                'phase_origin_m','coordinate_frame','normalization','radiation_ownership'):
        if coarse.get(key)!=fine.get(key):raise ValueError('Refinement physical basis differs: '+key)
    for key in ('design_id','design_revision_id','architecture','technology_id','analysis_id','geometry_artifact_id','network_artifact_id'):
        if coarse['binding'][key]!=fine['binding'][key]:raise ValueError('Refinement source/solve differs: '+key)
    if not np.array_equal(coarse['network_s'],fine['network_s']):raise ValueError('Refinement must reuse exact solved network')
    for key in ('theta_count','phi_count'):
        if fine['quadrature'][key]<2*coarse['quadrature'][key]:raise ValueError('Both angular dimensions must refine by at least2')
    a=validate_field_bundle(coarse,coarse['network_s'])['radiation_matrix']
    b=validate_field_bundle(fine,fine['network_s'])['radiation_matrix']
    delta=b-a
    spectral=float(np.max(abs(np.linalg.eigvalsh(delta))))
    denominator=float(np.linalg.norm(b,'fro'))
    relative=None if denominator<1e-12 else float(np.linalg.norm(delta,'fro')/denominator)
    accepted=spectral<=absolute_power_tolerance and relative is not None and relative<=relative_matrix_tolerance
    return {'schema':'metahz.rfdesign-angular-power-refinement/v1','status':'pass' if accepted else 'not_converged',
        'coarse_quadrature':coarse['quadrature'],'fine_quadrature':fine['quadrature'],
        'maximum_power_change_per_incident_w':spectral,'relative_radiation_matrix_change':relative,
        'absolute_power_tolerance':absolute_power_tolerance,'relative_matrix_tolerance':relative_matrix_tolerance,
        'observed_power_change_bound':'abs(a^H (R_fine-R_coarse) a) <= reported_bound * ||a||^2',
        'continuous_domain_error_bound':False,'peak_and_sidelobe_convergence':'not_evaluated',
        'mesh_and_domain_convergence':'not_evaluated','scientific_qualified':False}
