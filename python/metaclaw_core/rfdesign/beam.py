"""Ideal analytical array-factor evaluation of a binary word.

This is an explicitly ideal preview: sixteen identical isotropic elements at
the generated element centres, equal magnitudes and exact +1/-1 signs. It is
not physical RF evidence. It contains no element pattern, mutual coupling,
phase-cell or amplifier response, distribution imbalance or loss, and it
cannot satisfy a requirement that asks for circuit or EM evidence.

Convention: AF(u) = sum_i s_i exp(+j k r_i.u); steering seed exp(-j k r_i.u_t).
"""
from __future__ import annotations

import cmath
import math

from .budget import metric_result
from .conventions import (CHANNEL_COUNT, CHANNEL_IDS, COLUMNS, CONVENTION_RECORD, ROWS, WORD_COUNT,
                          angular_separation, bits_from_word, direction, ideal_sign,
                          mirrored_direction, validate_bits, wavenumber, word_from_bits, word_hex)
from .records import RfDesignError, closed, complex_record, finite_number
from .units import quantity

BEAM_SCHEMA = 'metahz.rfdesign-analytical-beam/v1'
SEARCH_SCHEMA = 'metahz.rfdesign-analytical-word-search/v1'
MODEL = {
    'element': 'isotropic_identical_ideal',
    'weights': 'equal_magnitude_ideal_sign',
    'omits': ['element pattern and polarization', 'mutual coupling and active reflection',
              'characterized phase-cell response (actual phase and loss of each state)',
              'amplifier gain, compression and bias', 'distribution loss and path-length imbalance',
              'conductor, dielectric and substrate loss', 'finite ground and die/package edges'],
    'statement': 'Ideal array factor. Not a field result and not physical RF evidence; the '
                 'multiplication by +1/-1 does not represent a designed switch.',
}


def element_positions(spacing_m):
    """Row-major (x, y) centres; channel i at ((c-1.5)*dx, (r-1.5)*dy)."""
    dx, dy = spacing_m
    return [((c - (COLUMNS - 1)/2.0)*dx, (r - (ROWS - 1)/2.0)*dy)
            for r in range(ROWS) for c in range(COLUMNS)]


def element_phasors(positions, frequency_hz, u):
    """exp(+j k r_i.u): far-field phase of element i toward unit vector u."""
    k = wavenumber(frequency_hz)
    return [cmath.exp(1j*k*(x*u[0] + y*u[1])) for x, y in positions]


def steering_seed(positions, frequency_hz, theta_rad, phi_rad):
    """Ideal continuous seed a_i = exp(-j k r_i.u_target)."""
    return [phasor.conjugate() for phasor in
            element_phasors(positions, frequency_hz, direction(theta_rad, phi_rad))]


def array_factor(bits, positions, frequency_hz, theta_rad, phi_rad):
    """Unnormalized AF = sum_i s_i exp(+j k r_i.u), |AF| <= N."""
    validate_bits(bits)
    phasors = element_phasors(positions, frequency_hz, direction(theta_rad, phi_rad))
    return sum(ideal_sign(bit)*phasor for bit, phasor in zip(bits, phasors))


def isotropic_power_integral(bits, positions, frequency_hz):
    """(1/4pi) * integral |AF|^2 dOmega = sum_ij s_i s_j sinc(k |r_i - r_j|), closed form."""
    validate_bits(bits)
    k = wavenumber(frequency_hz)
    total = 0.0
    for i, (xi, yi) in enumerate(positions):
        for j, (xj, yj) in enumerate(positions):
            x = k*math.hypot(xi - xj, yi - yj)
            total += ideal_sign(bits[i])*ideal_sign(bits[j])*(1.0 if x == 0 else math.sin(x)/x)
    return total


def quantize_seed(positions, frequency_hz, theta_rad, phi_rad, reference_steps=180):
    """One-bit quantization of the steering seed over a swept common phase."""
    seed = steering_seed(positions, frequency_hz, theta_rad, phi_rad)
    phasors = [value.conjugate() for value in seed]
    best = None
    for step in range(reference_steps):
        rotation = cmath.exp(1j*math.pi*step/reference_steps)
        bits = [0 if (value*rotation).real >= 0 else 1 for value in seed]
        power = abs(sum(ideal_sign(b)*p for b, p in zip(bits, phasors)))**2
        word = word_from_bits(bits)
        if best is None or power > best[0]*(1 + 1e-12) or (
                abs(power - best[0]) <= 1e-12*max(1.0, best[0]) and word < best[1]):
            best = (power, word)
    return best[1], best[0]


def exhaustive_word(positions, frequency_hz, theta_rad, phi_rad):
    """Maximize |AF(u_target)|^2 over all 65,536 words (Gray-code walk).

    Returns (word, power, tie_count). Ties are broken toward the smallest
    register word; a word and its bitwise complement always tie.
    """
    phasors = element_phasors(positions, frequency_hz, direction(theta_rad, phi_rad))
    signs = [1.0]*CHANNEL_COUNT
    total = sum(phasors)
    best_power, best_word, ties = abs(total)**2, 0, 1
    for n in range(1, WORD_COUNT):
        bit = (n & -n).bit_length() - 1
        signs[bit] = -signs[bit]
        total += 2.0*signs[bit]*phasors[bit]
        word = n ^ (n >> 1)
        power = abs(total)**2
        tolerance = 1e-9*max(1.0, best_power)
        if power > best_power + tolerance:
            best_power, best_word, ties = power, word, 1
        elif abs(power - best_power) <= tolerance:
            ties += 1
            best_word = min(best_word, word)
    return best_word, best_power, ties


def _ratio(value):
    return quantity(value, '1', 'linear_power_ratio')


def _target(request, spec, path):
    if 'beam_request_id' in request:
        match = next((b for b in spec['beam_requests'] if b['id'] == request['beam_request_id']), None)
        if match is None:
            raise RfDesignError('UNKNOWN_REFERENCE', 'beam request is not declared in the system spec',
                                path + '.beam_request_id')
        if 'target' in request:
            raise RfDesignError('UNKNOWN_FIELD', 'give either target or beam_request_id', path)
        return match['theta_rad'], match['phi_rad'], match['id']
    if 'target' not in request:
        raise RfDesignError('MISSING_FIELD', 'target or beam_request_id is required', path)
    target = closed(request['target'], path + '.target', ('theta_rad', 'phi_rad'))
    theta = finite_number(target['theta_rad'], path + '.target.theta_rad')
    phi = finite_number(target['phi_rad'], path + '.target.phi_rad')
    if not 0.0 <= theta <= math.pi/2:
        raise RfDesignError('OUT_OF_DOMAIN', 'target theta must lie in the forward hemisphere '
                            '[0, pi/2]', path + '.target.theta_rad')
    return theta, phi % (2.0*math.pi), None


def evaluate(spacing_m, bits, frequency_hz, theta_rad, phi_rad, *, sector_half_angle_rad,
             theta_count, phi_count, provenance, include_cuts=True, positions_m=None):
    """Evaluate one word on the complete forward-hemisphere grid."""
    bits = validate_bits(bits)
    frequency_hz = finite_number(frequency_hz, 'frequency_hz')
    if frequency_hz <= 0:
        raise RfDesignError('OUT_OF_DOMAIN', 'frequency must be positive', 'frequency_hz')
    if type(theta_count) is not int or type(phi_count) is not int or \
            not 3 <= theta_count <= 721 or not 4 <= phi_count <= 1440:
        raise RfDesignError('OUT_OF_DOMAIN', 'grid needs 3..721 theta and 4..1440 phi samples', 'grid')
    half = finite_number(sector_half_angle_rad, 'sector_half_angle_rad')
    if not 0 < half <= math.pi/2:
        raise RfDesignError('OUT_OF_DOMAIN', 'sector half angle in (0, pi/2]', 'sector_half_angle_rad')
    positions = element_positions(spacing_m) if positions_m is None else positions_m
    if len(positions) != CHANNEL_COUNT or any(len(p) != 2 for p in positions):
        raise RfDesignError('INVALID_POSITIONS', 'sixteen (x,y) positions required')
    positions = [tuple(finite_number(v, 'positions_m') for v in p) for p in positions]
    k = wavenumber(frequency_hz)
    signs = [ideal_sign(b) for b in bits]
    n = CHANNEL_COUNT

    def af(theta, phi):
        u = direction(theta, phi)
        return sum(s*cmath.exp(1j*k*(x*u[0] + y*u[1])) for s, (x, y) in zip(signs, positions))

    u_target = direction(theta_rad, phi_rad)
    theta_m, phi_m = mirrored_direction(theta_rad, phi_rad)
    u_mirror = direction(theta_m, phi_m)
    overlap = angular_separation(u_target, u_mirror) < 2*half
    best = {'global': None, 'sector': None, 'mirror': None}
    for it in range(theta_count):
        theta = (math.pi/2)*it/(theta_count - 1)
        for ip in range(1 if it == 0 else phi_count):
            phi = 2.0*math.pi*ip/phi_count
            power = abs(af(theta, phi))**2
            u = direction(theta, phi)
            for key, centre in (('global', None), ('sector', u_target), ('mirror', u_mirror)):
                if centre is not None and angular_separation(u, centre) > half:
                    continue
                if best[key] is None or power > best[key][0] + 1e-12*n*n:
                    best[key] = (power, theta, phi)
    integral = isotropic_power_integral(bits, positions, frequency_hz)

    def point(metric_id, entry, coverage):
        if entry is None:
            return {'response': metric_result(metric_id, None, 'unavailable', provenance, coverage,
                                              'NO_GRID_SAMPLE_IN_SECTOR'),
                    'theta_rad': None, 'phi_rad': None}
        power, theta, phi = entry
        return {'response': metric_result(metric_id, _ratio(power/(n*n)), 'valid', provenance, coverage),
                'array_factor_power_gain': power/n,
                'array_factor_directivity': power/integral if integral > 1e-12 else None,
                'theta_rad': theta, 'phi_rad': phi}

    af_target, af_mirror = af(theta_rad, phi_rad), af(theta_m, phi_m)
    requested = point('requested_direction_response', (abs(af_target)**2, theta_rad, phi_rad), 'exact_direction')
    requested['array_factor'] = complex_record(af_target)
    mirrored = point('mirrored_direction_response', (abs(af_mirror)**2, theta_m, phi_m), 'exact_direction')
    mirrored['array_factor'] = complex_record(af_mirror)
    sector = point('requested_sector_peak', best['sector'], 'forward_hemisphere_grid')
    if best['sector'] is None:
        pointing = metric_result('requested_sector_pointing_error', None, 'unavailable', provenance,
                                 'forward_hemisphere_grid', 'NO_GRID_SAMPLE_IN_SECTOR')
    else:
        pointing = metric_result(
            'requested_sector_pointing_error',
            quantity(angular_separation(u_target, direction(best['sector'][1], best['sector'][2])),
                     'rad', 'angle'), 'valid', provenance, 'forward_hemisphere_grid')
    result = {
        'schema': BEAM_SCHEMA,
        'evidence_domain': 'analytical',
        'physical_rf_evidence': False,
        'label': 'Ideal analytical array-factor preview (not physical RF)',
        'model': dict(MODEL, omits=list(MODEL['omits'])),
        'radiation_scope': 'not_a_field_bundle',
        'conventions': {key: CONVENTION_RECORD[key] for key in
                        ('phasor', 'outgoing_wave', 'array_factor_phase', 'steering_seed_phase',
                         'theta', 'phi', 'channel_index', 'register_word')},
        'frequency_hz': frequency_hz,
        'spacing_m': list(spacing_m),
        'phase_bits': bits, 'register_word': word_from_bits(bits),
        'register_word_hex': word_hex(word_from_bits(bits)),
        'weights': [{'channel_id': CHANNEL_IDS[i], 'bit': bits[i], 'ideal_sign': signs[i],
                     'nominal_phase_rad': 0.0 if bits[i] == 0 else math.pi,
                     'position_m': list(positions[i])} for i in range(n)],
        'weights_note': 'nominal labels of an ideal state; characterized phase and loss do not exist yet',
        'requested': {'theta_rad': theta_rad, 'phi_rad': phi_rad,
                      'mirrored_theta_rad': theta_m, 'mirrored_phi_rad': phi_m,
                      'sector_half_angle_rad': half, 'sectors_overlap': overlap},
        'normalization': {
            'response': '|AF|^2 / N^2 with AF = sum_i s_i exp(+j k r_i.u); 1 means all sixteen '
                        'ideal elements add in phase',
            'array_factor_power_gain': '|AF|^2 / N: relative to one isotropic element carrying the '
                                       'same total incident power (maximum N = 16)',
            'array_factor_directivity': '|AF|^2 / sum_ij s_i s_j sinc(k r_ij): directivity of the '
                                        'ideal isotropic-element array factor only',
            'not_reported': ['EIRP', 'realized gain', 'radiation efficiency', 'absolute field']},
        'isotropic_power_integral': integral,
        'metrics': {
            'requested_direction': requested,
            'mirrored_direction': mirrored,
            'requested_sector_peak': sector,
            'mirrored_sector_peak': point('mirrored_sector_peak', best['mirror'], 'forward_hemisphere_grid'),
            'global_peak': point('global_peak', best['global'], 'forward_hemisphere_grid'),
            'requested_sector_pointing_error': pointing,
            'conjugate_pair': {
                'expected': True,
                'relation': '|AF(-ux,-uy)| = |AF(ux,uy)| for real signed weights',
                'magnitude_residual': abs(abs(af_target) - abs(af_mirror)),
                'note': 'the mirrored lobe is an architecture property and is always reported'}},
        'domain': {'coverage': 'forward hemisphere 0 <= theta <= pi/2, all phi',
                   'theta_count': theta_count, 'phi_count': phi_count,
                   'theta_step_rad': (math.pi/2)/(theta_count - 1), 'phi_step_rad': 2*math.pi/phi_count,
                   'phi_wraps': True, 'duplicate_phi_endpoint_retained': False,
                   'pole_sampled_once': True,
                   'back_hemisphere': 'the ideal planar array factor is even in uz; it says nothing '
                                      'about physical back radiation',
                   'peak_resolution_note': 'peaks are grid maxima; angular resolution is one grid step'},
        'provenance': provenance,
    }
    if include_cuts:
        result['cuts'] = [_cut(af, n, name, phi) for name, phi in
                          (('x_cut', 0.0), ('y_cut', math.pi/2), ('target_phi_cut', phi_rad))]
    return result


def _cut(af, n, name, phi, count=181):
    """Signed-theta cut: negative theta is the phi + pi side, so both lobes appear."""
    samples = []
    for index in range(count):
        signed = -math.pi/2 + math.pi*index/(count - 1)
        theta, azimuth = (signed, phi) if signed >= 0 else (-signed, (phi + math.pi) % (2*math.pi))
        samples.append(abs(af(theta, azimuth))**2/(n*n))
    return {'id': name, 'phi_rad': phi, 'signed_theta_start_rad': -math.pi/2,
            'signed_theta_step_rad': math.pi/(count - 1), 'count': count,
            'quantity': 'response = |AF|^2 / N^2 (linear, ideal array factor)',
            'response': samples}


def validate_beam_request(request, spec, path='request', search=False):
    optional = ('frequency_hz', 'target', 'beam_request_id', 'sector_half_angle_rad', 'grid',
                'include_cuts') + (('method',) if search else ('phase_bits', 'register_word'))
    closed(request, path, (), optional)
    theta, phi, request_id = _target(request, spec, path)
    grid = closed(request.get('grid', {}), path + '.grid', (), ('theta_count', 'phi_count'))
    include = request.get('include_cuts', True)
    if type(include) is not bool:
        raise RfDesignError('INVALID_TYPE', 'include_cuts is a boolean', path + '.include_cuts')
    return {'theta_rad': theta, 'phi_rad': phi, 'beam_request_id': request_id,
            'frequency_hz': request.get('frequency_hz', spec['frequency']['center_hz']),
            'sector_half_angle_rad': request.get('sector_half_angle_rad', math.radians(10.0)),
            'theta_count': grid.get('theta_count', 91), 'phi_count': grid.get('phi_count', 72),
            'include_cuts': include}


def resolve_bits(request, default_bits, path='request'):
    if 'phase_bits' in request and request['phase_bits'] is not None:
        if 'register_word' in request:
            raise RfDesignError('UNKNOWN_FIELD', 'give phase_bits or register_word, not both', path)
        return validate_bits(request['phase_bits'], path + '.phase_bits'), 'request'
    if 'register_word' in request:
        return bits_from_word(request['register_word'], path + '.register_word'), 'request'
    return list(default_bits), 'project_operating_state'
