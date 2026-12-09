"""Score retained WEB-076 native large-signal results for the reference amplifier."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import math
from numbers import Real

from metaclaw_solvers.rfic_amplifier.ports import PHASOR_CONVENTION
from metaclaw_solvers.rfic_amplifier.validation import model_limits

from .gate_artifacts import check

HARMONICS = (1, 2, 3, 4, 5)
GAIN_REFINEMENT_LIMIT_DB = 0.2
LOW_DRIVE_MAGNITUDE_LIMIT = 0.01
LOW_DRIVE_PHASE_LIMIT_DEG = 1.0
AC_NULL_FLOOR_V = 1e-12
TRANSIENT_SETTLING_LIMIT = 0.01
EXTREMA = ('VBE_V', 'VCE_V', 'collector_current_A', 'junction_temperature_C')


@dataclass(frozen=True)
class SweepSetup:
    """Frozen case, supply set and qualified passive-network RF band."""

    circuit_revision: str
    passive_model_id: str
    carrier_hz: float
    load_ohms: float
    drive_dbm: tuple[float, ...]
    supply_ids: tuple[str, ...]
    passive_band_hz: tuple[float, float]
    phasor_convention: str = PHASOR_CONVENTION


@dataclass(frozen=True)
class DrivePoint:
    drive_dbm: float
    input_voltage_rms_v: complex
    input_current_into_rms_a: complex
    output_harmonics_rms_v: Mapping[int, complex]
    dc_supply_power_w: Mapping[str, float]
    device_extrema: Mapping[str, tuple[float, float]]
    settling_relative_change: float | None = None


@dataclass(frozen=True)
class NativeSweep:
    run_id: str
    setup: SweepSetup
    engine_id: str
    native_complete: bool
    converged: bool
    points: tuple[DrivePoint, ...]
    hb_order: int | None = None
    maximum_step_s: float | None = None
    settling_cycles: int | None = None


@dataclass(frozen=True)
class SmallSignalRun:
    run_id: str
    setup: SweepSetup
    native_complete: bool
    drive_dbm: float
    output_rms_v: complex  # Scaled to the first sweep point's drive and source phase.


def _real(value):
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def _phasor(value):
    if not isinstance(value, (Real, complex)) or isinstance(value, bool):
        raise ValueError('Expected a finite RMS phasor')
    value = complex(value)
    if not math.isfinite(value.real) or not math.isfinite(value.imag):
        raise ValueError('Expected a finite RMS phasor')
    return value


def _identity(value):
    return isinstance(value, str) and bool(value.strip())


def _method(run):
    if run.hb_order is not None:
        if (type(run.hb_order) is not int or run.hb_order < HARMONICS[-1]
                or run.maximum_step_s is not None or run.settling_cycles is not None):
            raise ValueError('HB requires a declared order covering the reported harmonics')
        return 'hb'
    if (not _real(run.maximum_step_s) or run.maximum_step_s <= 0
            or type(run.settling_cycles) is not int or run.settling_cycles <= 0):
        raise ValueError('Transient requires a positive maximum step and settling window')
    return 'transient'


def _metrics(setup, point, method):
    if (not all(type(order) is int for order in point.output_harmonics_rms_v)
            or set(point.output_harmonics_rms_v) != set(HARMONICS)):
        raise ValueError('Expected the five declared RMS output harmonics')
    output = {order: _phasor(point.output_harmonics_rms_v[order]) for order in HARMONICS}
    if (set(point.dc_supply_power_w) != set(setup.supply_ids)
            or not all(_real(value) for value in point.dc_supply_power_w.values())):
        raise ValueError('Expected finite signed power from every declared DC supply')
    if set(point.device_extrema) != set(EXTREMA):
        raise ValueError('Expected VBE, VCE, collector current and junction temperature extrema')
    for extrema in point.device_extrema.values():
        if len(extrema) != 2 or not all(map(_real, extrema)) or extrema[0] > extrema[1]:
            raise ValueError('Expected finite ordered device extrema')
    vbe, vce, ic, tj = (point.device_extrema[key] for key in EXTREMA)
    violations = sorted(set(model_limits(vbe[0], vce[0], ic[0]) + model_limits(vbe[1], vce[1], ic[1])))
    if tj[0] < -40 or tj[1] > 125:
        violations.append('Junction temperature outside model-valid -40..125 C')

    settled = True
    if method == 'transient':
        drift = point.settling_relative_change
        if not _real(drift) or drift < 0:
            raise ValueError('Transient requires a finite nonnegative settling comparison')
        settled = drift < TRANSIENT_SETTLING_LIMIT
    available = 10 ** (point.drive_dbm / 10 - 3)
    vin = _phasor(point.input_voltage_rms_v)
    iin = _phasor(point.input_current_into_rms_a)
    pin = (vin * iin.conjugate()).real
    harmonic_power = {order: (abs(volts) / math.sqrt(setup.load_ohms)) ** 2 for order, volts in output.items()}
    pout = harmonic_power[1]
    pdc = math.fsum(point.dc_supply_power_w[supply] for supply in setup.supply_ids)
    if not all(map(math.isfinite, (available, pin, pdc, *harmonic_power.values()))) or available <= 0:
        raise ValueError('Expected representable RF and DC powers')
    valid = not violations and settled and min(pin, pout, pdc) > 0
    gain = 10 * (math.log10(pout) - math.log10(available)) if valid else None
    efficiency = pout / pdc if valid else None
    pae = (pout - pin) / pdc if valid else None
    if valid and not all(map(math.isfinite, (efficiency, pae))):
        raise ValueError('Expected representable efficiency metrics')
    return dict(available_source_power_dBm=point.drive_dbm, available_source_power_W=available,
                net_input_fundamental_W=pin, output_fundamental_W=pout, dc_total_delivered_W=pdc,
                dc_supply_powers_delivered_W=dict(point.dc_supply_power_w), output_harmonic_power_W=harmonic_power,
                device_extrema=dict(point.device_extrema), model_limit_violations=violations,
                settling_passed=settled, performance_valid=valid, transducer_gain_dB=gain,
                fundamental_efficiency=efficiency, fundamental_PAE=pae)


def _compression(points):
    target = points[0]['transducer_gain_dB'] - 1
    for left, right in zip(points, points[1:]):
        gain_left, gain_right = left['transducer_gain_dB'], right['transducer_gain_dB']
        if gain_left > target >= gain_right:
            fraction = (gain_left - target) / (gain_left - gain_right)
            lo, hi = left['available_source_power_dBm'], right['available_source_power_dBm']
            return lo + fraction * (hi - lo)
    return None


def evaluate(setup: SweepSetup, sweep: NativeSweep | None, refined: NativeSweep | None,
             small_signal: SmallSignalRun | None) -> dict:
    """Score native sweep, resolution repeat and low-drive AC evidence.

    Missing runs or passive coverage block evaluation. Invalid native results
    fail and contradictory bindings raise ValueError. The caller owns native
    provenance, device extrema collection and passive-band qualification.
    """
    if (not all(map(_identity, (setup.circuit_revision, setup.passive_model_id, *setup.supply_ids)))
            or not setup.supply_ids or len(set(setup.supply_ids)) != len(setup.supply_ids)
            or len(setup.drive_dbm) < 2 or not all(map(_real, setup.drive_dbm))
            or any(a >= b for a, b in zip(setup.drive_dbm, setup.drive_dbm[1:]))
            or not _real(setup.carrier_hz) or setup.carrier_hz <= 0
            or not _real(setup.load_ohms) or setup.load_ohms <= 0
            or len(setup.passive_band_hz) != 2 or not all(map(_real, setup.passive_band_hz))
            or not 0 <= setup.passive_band_hz[0] < setup.passive_band_hz[1]
            or setup.phasor_convention != PHASOR_CONVENTION):
        raise ValueError('Expected a frozen G7 setup with ordered drives, supply identities and RMS convention')

    runs = {'sweep': sweep, 'refined': refined, 'small_signal': small_signal}
    missing = tuple(name for name, run in runs.items() if run is None)
    if missing:
        return {'status': 'blocked', 'missing_runs': missing}
    run_ids = {name: run.run_id for name, run in runs.items()}
    if not all(map(_identity, run_ids.values())) or len(set(run_ids.values())) != len(runs):
        raise ValueError('Expected separate native run identities')
    if any(run.setup != setup for run in runs.values()):
        raise ValueError('Run setup differs from the declared G7 setup')
    if not _identity(sweep.engine_id) or refined.engine_id != sweep.engine_id:
        raise ValueError('Resolution repeat must use the same identified native engine')
    if (any(run.native_complete is not True for run in runs.values())
            or sweep.converged is not True or refined.converged is not True):
        return {'status': 'fail', 'run_ids': run_ids, 'reason': 'Native completion or convergence failed'}

    method = _method(sweep)
    if _method(refined) != method:
        raise ValueError('Native sweep and resolution repeat must use the same method')
    if method == 'hb':
        resolution_increased = refined.hb_order > sweep.hb_order
        highest_order = refined.hb_order
    else:
        if sweep.maximum_step_s >= 0.5 / HARMONICS[-1] / setup.carrier_hz:
            raise ValueError('Native transient maximum step must resolve the highest reported harmonic')
        resolution_increased = (refined.maximum_step_s < sweep.maximum_step_s
                                and refined.settling_cycles > sweep.settling_cycles)
        highest_order = HARMONICS[-1]
    if not resolution_increased:
        raise ValueError('Expected increased HB order or both tighter transient steps and a longer window')
    low, high = setup.passive_band_hz
    highest_hz = setup.carrier_hz * highest_order
    if not math.isfinite(highest_hz):
        raise ValueError('Expected a representable highest harmonic frequency')
    if low > setup.carrier_hz or high < highest_hz:
        return {'status': 'blocked', 'run_ids': run_ids, 'reason': 'Passive model lacks harmonic coverage',
                'required_frequency_hz': (setup.carrier_hz, highest_hz)}

    if (any(not _real(point.drive_dbm) for point in (*sweep.points, *refined.points))
            or tuple(point.drive_dbm for point in sweep.points) != setup.drive_dbm
            or len(refined.points) != 1 or refined.points[0].drive_dbm not in setup.drive_dbm[1:]
            or not _real(small_signal.drive_dbm) or small_signal.drive_dbm != setup.drive_dbm[0]):
        raise ValueError('Native results must cover the frozen sweep, low drive and a driven resolution repeat')
    try:
        points = [_metrics(setup, point, method) for point in sweep.points]
        repeat = _metrics(setup, refined.points[0], method)
    except OverflowError as exc:
        raise ValueError('Expected representable RF and DC powers') from exc
    valid = all(point['performance_valid'] for point in (*points, repeat))
    result = dict(status='fail', run_ids=run_ids, method=method, circuit_revision=setup.circuit_revision,
                  passive_model_id=setup.passive_model_id, carrier_hz=setup.carrier_hz,
                  points=points, refined_point=repeat,
                  checks=[check('g7.valid_points', valid, 'bool', True,
                                'All points are settled and inside the model and power envelope')],
                  p1dB_available_dBm=None, p1dB_status='not evaluated')
    if not valid:
        return result

    expected = _phasor(small_signal.output_rms_v)
    actual = _phasor(sweep.points[0].output_harmonics_rms_v[1])
    if abs(expected) < AC_NULL_FLOOR_V:
        return {**result, 'status': 'blocked', 'reason': 'Low-drive AC reference is at a voltage null'}
    magnitude_error = abs(abs(actual) / abs(expected) - 1)
    phase = math.atan2(actual.imag, actual.real) - math.atan2(expected.imag, expected.real)
    phase_error = abs(math.remainder(math.degrees(phase), 360))
    base = points[setup.drive_dbm.index(refined.points[0].drive_dbm)]
    gain_change = abs(repeat['transducer_gain_dB'] - base['transducer_gain_dB'])
    result['checks'].extend([
        check('g7.low_drive_magnitude', magnitude_error, '<=', LOW_DRIVE_MAGNITUDE_LIMIT,
              'Low-drive RMS magnitude relative to native small signal'),
        check('g7.low_drive_phase', phase_error, '<=', LOW_DRIVE_PHASE_LIMIT_DEG,
              'Wrapped low-drive phase difference from native small signal', units='deg'),
        check('g7.refined_gain', gain_change, '<=', GAIN_REFINEMENT_LIMIT_DB,
              'Change in transducer gain at the matched drive', units='dB'),
    ])
    if all(row['status'] == 'pass' for row in result['checks']):
        crossing = _compression(points)
        result.update(status='pass', p1dB_available_dBm=crossing,
                      p1dB_status=('crossing_interpolated' if crossing is not None
                                   else 'not reached in the simulated valid range'))
    return result
