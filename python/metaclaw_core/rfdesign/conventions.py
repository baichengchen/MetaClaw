"""Shared conventions `shared_v1`: indexing, bit word, coordinates, phasors.

Right-handed coordinates, aperture in xy, broadside +z. Theta is the polar
angle from +z, phi the azimuth from +x toward +y. Zero-based row r and column
c; channel index i = 4*r + c; column increases +x, row increases +y. Phasor
exp(+j*omega*t), outgoing exp(-j*k*r); far-field array factor uses
exp(+j*k*r_i.u) and the ideal steering seed is exp(-j*k*r_i.u_target).
"""
from __future__ import annotations

import math

from .records import RfDesignError, finite_number
from .units import SPEED_OF_LIGHT_M_S

COORDINATE_CONVENTION = 'shared_v1'
ROWS = 4
COLUMNS = 4
CHANNEL_COUNT = ROWS*COLUMNS
WORD_COUNT = 1 << CHANNEL_COUNT
NOMINAL_PHASE_STATES_RAD = (0.0, math.pi)
LOGICAL_CHANNEL_ORDER = 'row_major_y_then_x'

CONVENTION_RECORD = {
    'coordinate_convention': COORDINATE_CONVENTION,
    'handedness': 'right',
    'aperture_plane': 'xy',
    'broadside_axis': '+z',
    'theta': 'polar_from_+z',
    'phi': 'azimuth_from_+x_toward_+y',
    'phasor': 'exp_positive_jwt',
    'outgoing_wave': 'exp_negative_jkr',
    'array_factor_phase': 'exp_positive_jk_r_dot_u',
    'steering_seed_phase': 'exp_negative_jk_r_dot_u_target',
    'channel_index': 'i=4*r+c',
    'column_axis': '+x',
    'row_axis': '+y',
    'bit_meaning': {'0': 'nominal reference phase', '1': 'nominal +pi relative phase'},
    'register_word': 'sum(bits[i] << i)',
    'wire_order': 'declared by the hardware interface, not by the logical word',
    'wave_definition': 'rms_real_reference_power',
    'current_direction': 'into_component',
}


def channel_index(row, column):
    for name, value, limit in (('row', row, ROWS), ('column', column, COLUMNS)):
        if type(value) is not int or not 0 <= value < limit:
            raise RfDesignError('INVALID_CHANNEL', f'{name} must be an integer 0..{limit - 1}', name)
    return COLUMNS*row + column


def row_column(index):
    if type(index) is not int or not 0 <= index < CHANNEL_COUNT:
        raise RfDesignError('INVALID_CHANNEL', 'channel index must be an integer 0..15', 'index')
    return divmod(index, COLUMNS)


def channel_id(index):
    row_column(index)
    return f'ch_{index:02d}'


CHANNEL_IDS = tuple(channel_id(i) for i in range(CHANNEL_COUNT))


def channel_index_from_id(value, path='channel_id'):
    if not isinstance(value, str) or value not in CHANNEL_IDS:
        raise RfDesignError('INVALID_CHANNEL', 'expected ch_00 .. ch_15', path)
    return CHANNEL_IDS.index(value)


def channel_position(index, dx_m, dy_m):
    """Centered element position (x, y) = ((c-1.5)*dx, (r-1.5)*dy)."""
    row, column = row_column(index)
    return ((column - (COLUMNS - 1)/2.0)*dx_m, (row - (ROWS - 1)/2.0)*dy_m)


def validate_bits(bits, path='phase_bits'):
    if not isinstance(bits, (list, tuple)) or len(bits) != CHANNEL_COUNT:
        raise RfDesignError('INVALID_PHASE_WORD', 'exactly sixteen bits are required', path)
    for index, bit in enumerate(bits):
        if type(bit) is not int or bit not in (0, 1):
            raise RfDesignError('INVALID_PHASE_WORD', 'each bit is the integer 0 or 1', f'{path}[{index}]')
    return list(bits)


def word_from_bits(bits):
    return sum(bit << index for index, bit in enumerate(validate_bits(bits)))


def bits_from_word(word, path='word'):
    if type(word) is not int or not 0 <= word < WORD_COUNT:
        raise RfDesignError('INVALID_PHASE_WORD', 'register word must be an integer 0..65535', path)
    return [(word >> index) & 1 for index in range(CHANNEL_COUNT)]


def word_hex(word):
    bits_from_word(word)
    return f'0x{word:04X}'


def ideal_sign(bit):
    """Nominal multiplier of an *ideal* state; not a characterized phase cell."""
    return 1.0 if bit == 0 else -1.0


def free_space_wavelength(frequency_hz):
    frequency_hz = finite_number(frequency_hz, 'frequency_hz')
    if frequency_hz <= 0:
        raise RfDesignError('OUT_OF_DOMAIN', 'frequency must be positive', 'frequency_hz')
    return SPEED_OF_LIGHT_M_S/frequency_hz


def wavenumber(frequency_hz):
    return 2.0*math.pi/free_space_wavelength(frequency_hz)


def direction(theta_rad, phi_rad):
    theta_rad = finite_number(theta_rad, 'theta_rad')
    phi_rad = finite_number(phi_rad, 'phi_rad')
    if not 0.0 <= theta_rad <= math.pi:
        raise RfDesignError('OUT_OF_DOMAIN', 'theta is the polar angle in [0, pi]', 'theta_rad')
    s = math.sin(theta_rad)
    return (s*math.cos(phi_rad), s*math.sin(phi_rad), math.cos(theta_rad))


def mirrored_direction(theta_rad, phi_rad):
    """Transverse mirror (-ux, -uy, +uz): same theta, phi + pi wrapped to [0, 2*pi)."""
    return theta_rad, (phi_rad + math.pi) % (2.0*math.pi)


def angular_separation(u, v):
    dot = max(-1.0, min(1.0, sum(a*b for a, b in zip(u, v))))
    return math.acos(dot)


def continuous_grating_lobe_spacing_limit(max_frequency_hz, max_scan_theta_rad):
    """One-dimensional continuous-phase screen d <= lambda_min/(1+sin(theta_max)).

    A screening metric only: binary quantization lobes, coupling and substrate
    modes are not addressed by it.
    """
    return free_space_wavelength(max_frequency_hz)/(1.0 + math.sin(max_scan_theta_rad))
