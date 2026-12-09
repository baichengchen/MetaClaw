"""No-launch physical source package for subsequent admitted aperture lowering."""
from copy import deepcopy
import numpy as np
from metaclaw_core.rfdesign import generate_physical,validate_project


def prepare_aperture_case(project):
    """Keep complete generated geometry and explicit partitions; never solve it.

    A retained full scene is necessary to review cuts, nearby passive conductors,
    and radiation ownership. The candidate partition is not a solver geometry:
    upstream feed cuts and shared returns require an explicit lowering review.
    """
    checked=validate_project(project)
    if any(i['severity']=='error' for i in checked):
        raise ValueError('Invalid canonical project')
    physical=generate_physical(project)
    ports=[p for p in physical['port_map']['ports'] if p['id'].startswith('port_ant_ch_')]
    if [p['id'] for p in ports]!=[f'port_ant_ch_{i:02d}' for i in range(16)]:
        raise ValueError('Complete stable sixteen antenna boundaries required')
    shapes=physical['shapes']
    boxes=np.asarray([s['bbox_m'] for s in shapes if s['realization']=='generated_geometry'])
    extents=boxes[:,3:].max(axis=0)-boxes[:,:3].min(axis=0)
    thicknesses=[float(s['bbox_m'][5]-s['bbox_m'][2]) for s in shapes if s['realization']=='generated_geometry']
    return {'schema':'metahz.rfdesign-aperture-preparation/v1','job_state':'blocked',
            'reason_code':'SOLVER_LOWERING_AND_PHYSICAL_BOUNDARY_REVIEW_REQUIRED',
            'design_id':physical['design_id'],'design_revision_id':physical['design_revision_id'],
            'architecture':physical['architecture'],'technology_id':physical['stackup']['technology_id'],
            'physical_geometry':deepcopy(physical),'antenna_boundaries':deepcopy(ports),
            'geometry_bounds_extent_m':extents.tolist(),'minimum_generated_z_thickness_m':min(thicknesses),
            'candidate_antenna_component_ids':[f'ant_ch_{i:02d}' for i in range(16)],
            'candidate_feed_component_ids':[f'feed_ch_{i:02d}' for i in range(16)],
            'required_reviews':['cut feeds exactly at each retained port reference plane',
                'include actual finite return, substrate, passivation and nearby floating/driven conductors',
                'prevent overlapping circuit and EM ownership of matching, transition and return regions',
                'confirm port sheet contacts, current polarity, mode and reference-plane deembedding',
                'declare radiation scope and all omitted driven owners',
                'bind materials to a specific development or process stack without substitution'],
            'requested_outputs':{'frequencies_hz':[59e9,60e9,61e9],
                'network_shape_per_frequency':[16,16],'independent_basis_excitations':16,
                'field_components':['complex_Ftheta','complex_Fphi'],
                'other_port_termination':'50 ohm real at retained reference planes',
                'field_normalization':'rE exp(+jkr), RMS, per 1 sqrt(W) incident wave',
                'angular_scope':'full sphere with convergence-qualified quadrature'},
            'native_launches':0,'solver_input_admitted':False,'physical_qualified':False}
