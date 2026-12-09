"""Closed analytic modal-sheet discrimination control; no native launcher.

The public PyAEDT boundary builder is callable only from an already owned model
constructor. Its result is argument/source evidence, never solver evidence.
No current fixture, calibration threshold or production profile is changed.
"""
from copy import deepcopy
from datetime import datetime, timedelta
import math
import numpy as np

SCHEMA = 'metaclaw.hfss-modal-sheet-calibration/1'
READBACK = 'metaclaw.hfss-modal-calibration-source-readback/1'
PROFILE = 'analytic_modal_sheet_discrimination_v1'
ZERO_ORDER_PROFILE = 'modal60A_zero_order_lambda004_v1'
EPSILON = 8.8541878188e-12
MU = 1.25663706127e-6
FREQUENCY = 60e9
W, H, LENGTH = .003, .0001, .003
OMEGA = 2*math.pi*FREQUENCY
K = OMEGA*math.sqrt(EPSILON*MU)
R = math.sqrt(MU/EPSILON)*H/W
CASE_IDS = ('L:1', 'L:2', 'R:1', 'R:2')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def _array(value, shape=None, *, real=False):
    require(isinstance(value, np.ndarray) and value.dtype in
            ((np.dtype('float64'),) if real else (np.dtype('float64'), np.dtype('complex128'))),
            'Explicit float64/complex128 array required')
    require(shape is None or value.shape == shape, 'Array shape differs')
    require(np.isfinite(value).all(), 'Finite array required')
    return value


def modal_parameters():
    beta = np.sqrt(K*K-(np.arange(2)*math.pi/W)**2)
    return {'beta_per_m': beta, 'voltage_current_impedance_ohm': OMEGA*MU*H/(W*beta)}


def wave_port_arguments(side):
    """PyAEDT1.0.1 uses [mode-starts, mode-ends], not [line1,line2]."""
    require(side in ('L', 'R'), 'Frozen side required')
    x = -3. if side == 'L' else 3.
    return dict(assignment='wave_'+side, create_port_sheet=False, create_pec_cap=False,
                integration_line=[[[x, 1.5, 0.], [x, .75, 0.]],
                                  [[x, 1.5, .1], [x, .75, .1]]],
                port_on_plane=True, modes=2, impedance=R, name=side,
                renormalize=False, deembed=0,
                characteristic_impedance=['Zwave', 'Zwave'])


def lumped_port_arguments():
    return dict(assignment='lumped_P', create_port_sheet=False,
                integration_line=[[0., 1.5, 0.], [0., 1.5, .1]],
                impedance=R, name='P', renormalize=False, deembed=False)


def fixture(design, *, numerical_profile=None):
    require(design in ('A', 'B'), 'Only frozen baseline A or sheet B exists')
    require(numerical_profile is None or (type(numerical_profile) is str
        and numerical_profile == ZERO_ORDER_PROFILE and design == 'A'), 'Closed A numerical variant required')
    source_names = list(CASE_IDS)+( ['P:1'] if design == 'B' else [] )
    value = dict(schema=SCHEMA, profile=PROFILE, design=design, units='mm',
                frequency_hz=FREQUENCY, phasor='exp(+j omega t)',
                vacuum={'epsilon0_F_m': EPSILON, 'mu0_H_m': MU,
                        'epsilon_r': 1., 'mu_r': 1., 'sigma_S_m': 0., 'loss_tangent': 0.},
                domain_mm=[-3., 0., 0., 3., 3., .1],
                boundaries=[{'id': 'pec_bottom', 'axis': 2, 'position_mm': 0., 'kind': 'Perfect E'},
                            {'id': 'pec_top', 'axis': 2, 'position_mm': .1, 'kind': 'Perfect E'},
                            {'id': 'pmc_left', 'axis': 1, 'position_mm': 0., 'kind': 'Perfect H'},
                            {'id': 'pmc_right', 'axis': 1, 'position_mm': 3., 'kind': 'Perfect H'}],
                wave_ports=[wave_port_arguments(s) for s in ('L', 'R')],
                lumped_port=lumped_port_arguments() if design == 'B' else None,
                source_order=source_names,
                source_columns=[{'id': name, 'native_incident_power_W': [1. if n == name else 0. for n in source_names],
                                 'native_phase_deg': [0.]*len(source_names),
                                 'canonical_incident_rms_sqrtW': [-1. if n == name else 0. for n in source_names]}
                                for name in source_names],
                sign_contract={'native_positive_E_line': 'lower_z_to_upper_z',
                               'canonical_V': 'negative_integral_E_along_native_line',
                               'native_to_canonical_wave_sign': -1,
                               'canonical_into_domain_current_from_Ix': {'L': 1, 'R': -1},
                               'mode_1_phi': '1', 'mode_2_phi': 'sqrt(2)*cos(pi*y/w)',
                               'mode_2_sign_anchor_y_mm': .75,
                               'fitted_phase_permitted': False},
                setup={'solution_type': 'Modal', 'basis_order': 1, 'maximum_passes': 12,
                       'minimum_passes': 3, 'minimum_converged_passes': 2,
                       'max_delta_S': .005, 'percent_refinement': 20,
                       'body_max_length_mm': .1, 'sheet_max_length_mm': .05},
                observation={'x_planes_mm': [-2., -.25, .25, 2.], 'y_gauss_orders': [8, 12],
                             'z_gauss_order': 4, 'all_complex_E_H': True},
                thresholds={'complex_network_max_abs': .03, 'E_relative': .1,
                            'H_relative': .1, 'power_relative': .02,
                            'quadrature_relative': 1e-4,
                            'zero_crossmode_absolute_incident_power_wave': .03},
                physical_amplifier_qualification=False, native_execution_verified=False)
    if numerical_profile is not None:
        value['numerical_profile'] = numerical_profile
        value['setup'].update(basis_order=0, material_lambda_target=.04)
    return value


def validate_fixture(value):
    require(type(value) is dict and value.get('design') in ('A', 'B'), 'Closed calibration fixture required')
    expected = fixture(value['design'], numerical_profile=value.get('numerical_profile'))
    # Exact types also reject True in place of1 and integer source-normalization
    # values; this is a captured scientific contract, not a forgiving UI parser.
    def equal(a, b):
        if type(a) is not type(b): return False
        if isinstance(a, dict): return set(a) == set(b) and all(equal(a[k], b[k]) for k in a)
        if isinstance(a, list): return len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
        return a == b
    require(equal(value, expected), 'Frozen model, points, sources or thresholds differ')
    return deepcopy(expected)


def expected_wave_properties(side):
    a = wave_port_arguments(side)
    modes = {}
    for i in range(2):
        modes['Mode'+str(i+1)] = {'ModeNum': i+1, 'UseIntLine': True,
            'IntLine': {'Start': [str(v)+'mm' for v in a['integration_line'][0][i]],
                        'End': [str(v)+'mm' for v in a['integration_line'][1][i]]},
            'AlignmentGroup': 0, 'CharImp': 'Zwave'}
    return {'Objects': [a['assignment']], 'NumModes': 2, 'UseLineModeAlignment': False,
            'DoDeembed': False, 'RenormalizeAllTerminals': False, 'Modes': modes,
            'ShowReporterFilter': False, 'ReporterFilter': [True, True], 'UseAnalyticAlignment': False}


def create_ports_on_owned_geometry(hfss, scene):
    """No launch/analyze/edit_sources: bind fixed ports on previously read geometry.

    This helper does not replace independent raw BoundarySetup readback or
    managed ownership admission, which remain required by the future runner.
    """
    scene = validate_fixture(scene)
    require(hfss.solution_type == 'Modal' and hfss.modeler.model_units == 'mm',
            'Already owned Modal model in millimetres required')
    expected = {'wave_L', 'wave_R'} | ({'lumped_P'} if scene['design'] == 'B' else set())
    require(expected <= set(hfss.modeler.object_names), 'Exact preconstructed port sheets required')
    records = []
    for side in ('L', 'R'):
        boundary = hfss.wave_port(**wave_port_arguments(side))
        require(boundary is not False and boundary is not None, 'Native wave-port construction failed')
        require(dict(boundary.props) == expected_wave_properties(side), 'PyAEDT independent mode-line binding differs')
        records.append({'id': side, 'requested_arguments': wave_port_arguments(side),
                        'returned_properties': deepcopy(dict(boundary.props))})
    if scene['design'] == 'B':
        boundary = hfss.lumped_port(**lumped_port_arguments())
        require(boundary is not False and boundary is not None, 'Native lumped-port construction failed')
        records.append({'id': 'P', 'requested_arguments': lumped_port_arguments(),
                        'returned_properties': deepcopy(dict(boundary.props))})
    return {'schema': READBACK, 'design': scene['design'], 'ports': records,
            'raw_native_boundary_readback_verified': False, 'native_analysis_performed': False,
            'scientific_qualification': False}


def source_assignments(scene, column):
    scene = validate_fixture(scene)
    require(type(column) is int and 0 <= column < len(scene['source_order']), 'Actual frozen source column required')
    return {name: ('1W' if i == column else '0W', '0deg') for i, name in enumerate(scene['source_order'])}


def analytic_fields(points_m, voltage_coefficients):
    """RMS fields for [mode0/1, +x/-x] physical voltage coefficients at x=0."""
    p = _array(points_m, real=True)
    require(p.ndim == 2 and p.shape[1] == 3 and 0 < len(p) <= 10000, 'Bounded3D points required')
    require(np.all(p >= [-LENGTH, 0., 0.]) and np.all(p <= [LENGTH, W, H]), 'Point outside fixed guide')
    v = _array(voltage_coefficients, (2, 2))
    pars = modal_parameters(); e = np.zeros((len(p), 3), complex); h = e.copy()
    for n in range(2):
        phi = np.ones(len(p)) if n == 0 else math.sqrt(2)*np.cos(math.pi*p[:, 1]/W)
        dphi = np.zeros(len(p)) if n == 0 else -math.sqrt(2)*math.pi/W*np.sin(math.pi*p[:, 1]/W)
        beta, z = pars['beta_per_m'][n], pars['voltage_current_impedance_ohm'][n]
        plus, minus = v[n, 0]*np.exp(-1j*beta*p[:, 0]), v[n, 1]*np.exp(1j*beta*p[:, 0])
        e[:, 2] -= (plus+minus)*phi/H
        h[:, 1] += (plus-minus)*phi/(W*z)
        h[:, 0] -= 1j*(plus+minus)*dphi/(OMEGA*MU*H)
    require(np.isfinite(e).all() and np.isfinite(h).all(), 'Analytic field overflow')
    return e, h


def quadrature_plan():
    points, weights, groups = [], [], []
    z, wz = np.polynomial.legendre.leggauss(4)
    for x_mm in (-2., -.25, .25, 2.):
        for order in (8, 12):
            y, wy = np.polynomial.legendre.leggauss(order)
            start = len(points)
            for j in range(order):
                for k in range(4):
                    points.append([x_mm*1e-3, (y[j]+1)*W/2, (z[k]+1)*H/2])
                    weights.append(wy[j]*wz[k]*W*H/4)
            groups.append({'x_m': x_mm*1e-3, 'y_order': order, 'start': start, 'count': order*4})
    return {'points_m': np.array(points, dtype=np.float64),
            'weights_m2': np.array(weights, dtype=np.float64), 'groups': groups}


def project_plane(points_m, weights_m2, electric, magnetic, *, normalization):
    p = _array(points_m, real=True); w = _array(weights_m2, real=True)
    require(p.ndim == 2 and p.shape[1] == 3 and 1 <= len(p) <= 10000
            and w.shape == (len(p),) and (w > 0).all(), 'Positive bounded area quadrature required')
    require(np.all(p[:, 0] == p[0, 0]) and abs(float(w.sum())-W*H) <= 1e-12*W*H,
            'Exact physical section and complete analytic area required')
    require((p[:, 1] > 0).all() and (p[:, 1] < W).all() and
            (p[:, 2] > 0).all() and (p[:, 2] < H).all(), 'Interior quadrature points required')
    e, h = _array(electric, p.shape), _array(magnetic, p.shape)
    require(normalization in ('native_peak', 'RMS'), 'Explicit field normalization required')
    factor = 1/math.sqrt(2) if normalization == 'native_peak' else 1.
    e, h = e*factor, h*factor
    phi = np.vstack([np.ones(len(p)), math.sqrt(2)*np.cos(math.pi*p[:, 1]/W)])
    voltage = -phi@(w*e[:, 2])/W
    current = phi@(w*h[:, 1])/H
    power = np.sum(w*np.cross(e, h.conj())[:, 0])
    require(np.isfinite(voltage).all() and np.isfinite(current).all() and np.isfinite(power),
            'Nonfinite projected voltage, current or power')
    impedance = modal_parameters()['voltage_current_impedance_ohm']
    return {'V_rms_V': voltage, 'Ix_rms_A': current, 'complex_power_toward_x_W': complex(power),
            'V_plus_rms_V': (voltage+impedance*current)/2,
            'V_minus_rms_V': (voltage-impedance*current)/2,
            'peak_to_rms_conversions_applied': int(normalization == 'native_peak')}


def into_domain_current(ix, side):
    require(side in ('L', 'R'), 'Frozen guide side required')
    return _array(ix)*(1 if side == 'L' else -1)


def hypotheses():
    """External4x4 power-wave hypotheses at x=0; source order L0,L1,R0,R1."""
    values = {}
    for name, g, clamp in [('transparent', 0., False), ('single_shunt_natural', 1., False),
                            ('double_shunt_natural', 2., False), ('single_shunt_clamp', 1., True),
                            ('double_shunt_clamp', 2., True)]:
        r, t = -g/(2+g), 2/(2+g)
        s = np.zeros((4, 4), np.complex128)
        s[0, 0] = s[2, 2] = r; s[0, 2] = s[2, 0] = t
        if clamp: s[1, 1] = s[3, 3] = -1
        else: s[1, 3] = s[3, 1] = 1
        values[name] = {'external_S': s, 'TEM_internal_outflow_fraction': 4*g/(2+g)**2}
    return values


def classify_external_matrix(matrix):
    s = _array(matrix, (4, 4))
    distances = {k: float(np.max(abs(s-v['external_S']))) for k, v in hypotheses().items()}
    accepted = [k for k, d in distances.items() if d <= .03]
    return {'hypothesis_distances': distances,
            'unique_external_hypothesis': accepted[0] if len(accepted) == 1 else None,
            'complete_source_power_qualification': False,
            'general_weak_operator_proven': False, 'scientific_qualification': False}


def relative_error(actual, reference, *, incident_scale):
    a, b = _array(actual), _array(reference)
    require(a.shape == b.shape and a.size > 0, 'Complete comparison arrays required')
    require(type(incident_scale) is float and math.isfinite(incident_scale) and incident_scale > 0,
            'Positive independently bound incident scale required')
    scale = float(np.linalg.norm(b))
    # Zero cross-mode components have absolute incoming-wave normalization;
    # the tolerance is never used as a denominator or fitted to observations.
    return {'error': float(np.linalg.norm(a-b)/(scale if scale > 0 else incident_scale)),
            'normalization': 'reference_norm' if scale > 0 else 'incident_absolute'}


def verify_receipt_layers(native, host, controller):
    """Operational wrappers may report a different stage from their native child."""
    require(all(type(v) is dict for v in (native, host, controller)), 'Three distinct receipt layers required')
    require(type(native.get('run_id')) is str and native['run_id'] and
            host.get('execution_id') == controller.get('execution_id') == native['run_id'], 'Run identity differs')
    require(all(type(v.get('success')) is bool for v in (native, host, controller)), 'Boolean execution statuses required')
    require(host['success'] == controller['success'], 'Controller/host status disagrees')
    require(not host['success'] or native['success'], 'Wrapper cannot promote native failure')
    for v in (native, host, controller):
        require(type(v.get('stage')) is str and v['stage'], 'Actual stage required')
    return {'native_stage': native['stage'], 'host_stage': host['stage'],
            'controller_stage': controller['stage'], 'scientific_qualification': False}


def operation_plan():
    return {'schema': 'metaclaw.hfss-modal-calibration-operation-proposal/1',
            'profile': PROFILE, 'design_order': ['A', 'B'], 'actual_native_rhs': {'A': 4, 'B': 5},
            'aggregate_seconds': 4800, 'phase_cutoffs_seconds': [1800, 3600, 4500, 4800],
            'phase_names': ['admission', 'analysis', 'export', 'cleanup'],
            'cores': 4, 'gpus': 0, 'sampled_owned_rss_bytes': 32*2**30,
            'sampling_interval_seconds': 1., 'minimum_available_memory_bytes': 64*2**30,
            'minimum_disk_bytes': 16*2**30, 'maximum_export_bytes': 256*2**20,
            'native_authorized': False, 'issued_at_utc': None, 'deadline_utc': None,
            'automatic_retry_permitted': False, 'old_unused_time_transferred': False,
            'separate_design_adaptation': True, 'same_mesh_claimed': False,
            'required_route': 'existing_owned_SimIR_HfssPyaedtAdapter',
            'integration_pending': ['closed_multimode_source_dispatch', 'raw_native_boundary_readback',
                                    'owned_two_design_lifecycle', 'all_source_export_readback']}


def validate_field_bank(scene, *, points_m, electric_peak, magnetic_peak, metadata, source_states):
    """Refuse incomplete/reordered exports; metadata labels grant no native proof."""
    scene = validate_fixture(scene)
    q = quadrature_plan(); count = len(scene['source_order'])
    p = _array(points_m, q['points_m'].shape, real=True)
    require(np.array_equal(p, q['points_m']), 'Complete original point order differs')
    e = _array(electric_peak, (320, 3, count)); h = _array(magnetic_peak, e.shape)
    expected = {'schema': 'metaclaw.hfss-modal-calibration-field-bank/1',
                'profile': PROFILE, 'design': scene['design'], 'frequency_hz': FREQUENCY,
                'phasor': 'exp(+j omega t)', 'native_field_normalization': 'peak',
                'source_order': scene['source_order'], 'component_order': ['x', 'y', 'z'],
                'electric_unit': 'V/m', 'magnetic_unit': 'A/m',
                'peak_to_rms_scale': 1/math.sqrt(2)}
    if scene.get('numerical_profile') is not None:expected['numerical_profile']=scene['numerical_profile']
    require(type(metadata) is dict and metadata == expected, 'Exact exported field-bank convention required')
    require(type(source_states) is list and len(source_states) == count, 'Every before/after source state required')
    for i, state in enumerate(source_states):
        wanted = {key: list(value) for key, value in source_assignments(scene, i).items()}
        require(type(state) is dict and set(state) == {'source_id', 'before', 'after'}
                and state['source_id'] == scene['source_order'][i]
                and state['before'] == state['after'] == wanted,
                'Actual original source order, powers or phases differ')
    require(np.linalg.norm(e) > 0 and np.linalg.norm(h) > 0, 'Zero whole-bank field cannot establish normalization')
    require(all(np.linalg.norm(e[:,:,i])>0 and np.linalg.norm(h[:,:,i])>0 for i in range(count)),
            'Every driven column requires nonzero vector E and H; zero individual components remain valid')
    return {'schema': 'metaclaw.hfss-modal-calibration-field-bank-readback/1',
            'design': scene['design'], 'point_count': 320, 'source_count': count,
            'original_fields_retained': True, 'labels_are_native_evidence': False,
            'native_execution_verified': False, 'scientific_qualification': False}


def field_bank_metadata(scene):
    scene = validate_fixture(scene)
    value = {'schema': 'metaclaw.hfss-modal-calibration-field-bank/1',
            'profile': PROFILE, 'design': scene['design'], 'frequency_hz': FREQUENCY,
            'phasor': 'exp(+j omega t)', 'native_field_normalization': 'peak',
            'source_order': scene['source_order'], 'component_order': ['x', 'y', 'z'],
            'electric_unit': 'V/m', 'magnetic_unit': 'A/m',
            'peak_to_rms_scale': 1/math.sqrt(2)}
    if scene.get('numerical_profile') is not None:value['numerical_profile']=scene['numerical_profile']
    return value


def freeze_packet(destination):
    """Create reviewable model/points/source/API files; never issue a native job."""
    from pathlib import Path
    from metaclaw_core import yaml_io
    path = Path(destination)
    path.mkdir(parents=True, exist_ok=False)
    q = quadrature_plan()
    yaml_io.write_yaml(path/'owned-wrapper-policy.yaml', operation_plan())
    yaml_io.write_yaml(path/'quadrature-groups.yaml', q['groups'])
    np.savez(path/'quadrature.npz', points_m=q['points_m'], weights_m2=q['weights_m2'])
    h = hypotheses()
    np.savez(path/'fixed-hypotheses.npz', **{name: row['external_S'] for name, row in h.items()})
    yaml_io.write_yaml(path/'hypothesis-power.yaml',
                      {name: row['TEM_internal_outflow_fraction'] for name, row in h.items()})
    for design in ('A', 'B'):
        scene = fixture(design)
        yaml_io.write_yaml(path/('model-'+design+'.yaml'), scene)
        yaml_io.write_yaml(path/('field-bank-'+design+'.yaml'), field_bank_metadata(scene))
        yaml_io.write_yaml(path/('native-arguments-'+design+'.yaml'),
                          {'wave': scene['wave_ports'], 'lumped': scene['lumped_port']})
        yaml_io.write_yaml(path/('source-columns-'+design+'.yaml'),
            [{'source_id': name, 'assignments': {key: list(value) for key, value in source_assignments(scene, i).items()}}
             for i, name in enumerate(scene['source_order'])])
    yaml_io.write_yaml(path/'review-state.yaml', {'schema': 'metaclaw.hfss-modal-source-packet/1',
        'model_and_point_rosters_frozen': True, 'native_execution_authorized': False,
        'native_wrapper_integrated': False, 'native_model_created': False,
        'raw_native_API_readback_available': False, 'scientific_qualification': False})
    return path


class PhaseCutoffs:
    """Source-only clock policy for the existing owned-host cancellation callback."""
    def __init__(self, issued_at, deadline):
        require(isinstance(issued_at, datetime) and isinstance(deadline, datetime)
                and issued_at.tzinfo is not None and deadline.tzinfo is not None
                and deadline-issued_at == timedelta(seconds=4800), 'One exact prospective aggregate required')
        self.issued, self.deadline, self.highest_phase = issued_at, deadline, 0

    def reason(self, now, phase):
        names = ('admission', 'analysis', 'export', 'cleanup')
        require(phase in names and isinstance(now, datetime) and now.tzinfo is not None, 'Explicit phase/UTC time required')
        rank = names.index(phase)
        require(rank >= self.highest_phase and now >= self.issued, 'Phase or operation clock regressed')
        self.highest_phase = rank
        elapsed = (now-self.issued).total_seconds()
        return (phase+'_cutoff') if elapsed >= (1800, 3600, 4500, 4800)[rank] else None
