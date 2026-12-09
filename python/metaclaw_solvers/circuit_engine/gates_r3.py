"""R3 driven Xyce HB qualification against independently settled ngspice FFTs.

R3-A1 evaluates significant-bin plateaus and admits the documented Xyce 7.10
collocation/harmonic-order binding. NUMTPTS remains output reconstruction only;
engines without an admitted internal grid or binding remain blocked.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import time
import traceback

import numpy as np

from metaclaw_solvers.circuit_engine.gate_artifacts import check, environment, stamp, write
from .contracts import (CircuitRunSpec, HBAnalysis, OPAnalysis, PACAnalysis, PNoiseAnalysis,
                        PSSHBAnalysis, PSSShootingAnalysis, NoiseAnalysis)
from .gates_r4 import diode_fixture
from .netlist import Device, Model, Netlist, serialize
from .ngspice import NgspiceAdapter
from .pss import SineDrive, NgspiceFlow, sample_period, waveform_difference, harmonic_powers
from .xyce import XyceAdapter, CAPABILITIES, probe_capabilities

REPO = Path(__file__).resolve().parents[3]
CHECK_IDS = ('r3.engine_capability_probe', 'r3.hb_harmonic_order_convergence',
             'r3.hb_vs_refined_transient', 'r3.aft_oversampling_convergence',
             'r3.solver_tolerance_refinement', 'r3.unsupported_modes_refused',
             'r3.same_model_both_engines')
ORDERS = (3, 5, 9, 15, 31, 63, 127)
# The first retained 15-bin run exposed significant diode harmonics 16..20.
# Extend the reporting band rather than silently omit those bins. The native
# 31/63/127 levels provide two changes even at the highest reported order.
HARMONICS = 31
REFERENCE_STEPS = (4096, 8192, 12288)
REFERENCE_PERIODS = 64
HB_OPTIONS = dict(reltol=1e-8, abstol=1e-12, hb_reltol=1e-7, hb_abstol=1e-12, hb_rhstol=1e-10,
                  hb_startup_periods=16)
SOURCE_REFERENCES = {
    'reference_guide': 'https://xyce.sandia.gov/download/2068/?tmstv=1754510749',
    'hb_implementation': 'https://raw.githubusercontent.com/Xyce/Xyce/Release-7.10.0/src/AnalysisPKG/N_ANP_HB.C',
    'aft_control_limitation': 'HB::init lines 333-344, 400-416: single-tone transform has 2K+1 points; '
        'prepareHBOutput lines 970 onward reconstructs NUMTPTS output; metadata lines 2834-2847 '
        'contains no independent AFT oversampling option',
}


@dataclass(frozen=True)
class Fixture:
    name: str
    circuit: Netlist
    drive: SineDrive
    output: str
    resistance_ohms: float
    initial: tuple[float, ...]
    admission: str

    @property
    def period_s(self):
        return 1/self.drive.frequency_hz


def fixtures():
    """Generic inline cards only; neither fixture admits a foundry process."""
    amplifier = Netlist('Generic charge-free NPN common-emitter nonlinear fixture',
        ('vcc', 'base', 'out', 'emitter'), (
            Device('VCC', ('vcc', '0'), dc=5.), Device('VB', ('base', '0'), dc=.7, ac=(1., 0.)),
            Device('RC', ('vcc', 'out'), value=1000.), Device('RE', ('emitter', '0'), value=100.),
            Device('RL', ('out', '0'), value=10000.), Device('CL', ('out', '0'), value=1e-8),
            Device('Q1', ('out', 'base', 'emitter'), model='generic_npn')), models=(
                Model('generic_npn', 'NPN', (('IS', 1e-15), ('BF', 100.), ('VAF', 100.),
                    ('CJE', 0.), ('CJC', 0.), ('TF', 0.), ('TR', 0.))),))
    return (
        Fixture('diode_rc', diode_fixture(), SineDrive('V1', 0., 1.2, 1e3), 'v(out)', 1e4, (0.,),
                'R4 generic diode; IS=1e-14 N=1.2 RS=CJO=TT=0; same R4 RC topology'),
        Fixture('generic_npn_ce', amplifier, SineDrive('VB', .7, .02, 1e3), 'v(out)', 1e4, (0.,),
                'generic inline Gummel-Poon NPN; native OP/HB and transient plumbing only; no PDK admission'),
    )


def _powers(values):
    array = np.asarray(values, dtype=np.float64)
    if array.ndim != 1 or not len(array) or not np.isfinite(array).all() or np.any(array <= 0):
        raise ValueError('Finite positive resolved harmonic powers required')
    return array


def db_changes(first, second):
    a, b = _powers(first), _powers(second)
    if a.shape != b.shape:
        raise ValueError('Matching harmonic power bins required')
    return abs(10*np.log10(b/a))


def spectral_powers(result, fundamental_hz, output, resistance_ohms, harmonics):
    """Native HB numbers are complex Fourier coefficients, not peak phasors."""
    if result.state != 'accepted':
        raise ValueError('Accepted native HB result required: '+str(result.diagnostics))
    if (not np.isfinite(fundamental_hz) or fundamental_hz <= 0
            or not np.isfinite(resistance_ohms) or resistance_ohms <= 0
            or type(harmonics) is not int or harmonics < 1):
        raise ValueError('Positive frequency/resistance and integer harmonic count required')
    f = np.asarray(result.vectors['frequency']).real
    values = np.asarray(result.vectors[output], dtype=np.complex128)
    if (f.ndim != 1 or values.shape != f.shape or not np.isfinite(f).all()
            or not np.isfinite(values).all() or np.any(np.diff(f) <= 0)):
        raise ValueError('Complete ordered native frequency/complex-vector pairs required')
    requested = fundamental_hz*np.arange(harmonics+1, dtype=np.float64)
    positions = np.searchsorted(f, requested)
    if (np.any(positions >= len(f)) or not np.allclose(f[positions], requested, rtol=1e-10, atol=1e-9)):
        raise ValueError('Every requested native harmonic must exist; no interpolation or zero fill')
    power = abs(values[positions])**2/resistance_ohms
    power[1:] *= 2
    return _powers(power)


def order_metrics(orders, powers, reference_power, harmonics=HARMONICS):
    """Compare each bin only where represented, retaining every coarse change."""
    orders = tuple(orders)
    if (len(orders) < 4 or tuple(sorted(set(orders))) != orders
            or any(type(k) is not int or k < 1 for k in orders)
            or not {3, 5, 9, 15}.issubset(orders) or len(powers) != len(orders)):
        raise ValueError('Ordered native 3/5/9/15 harmonic ladder required')
    if type(harmonics) is not int or not 1 <= harmonics <= orders[-2]:
        raise ValueError('Reported harmonics must exist on both finest native levels')
    rows = [_powers(row) for row in powers]
    if any(len(row) != order+1 for order, row in zip(orders, rows)):
        raise ValueError('Each ladder row must contain its complete DC/positive harmonic spectrum')
    reference = _powers(reference_power)
    if reference.shape != (harmonics+1,):
        raise ValueError('Matching refined transient reference power bins required')
    mask = reference >= reference[1]*1e-6
    mask[0] = True
    changes, monotone, enough = {}, True, True
    for harmonic in range(harmonics+1):
        values = np.asarray([row[harmonic] for order, row in zip(orders, rows) if order >= harmonic])
        delta = abs(10*np.diff(np.log10(values)))
        changes[str(harmonic)] = delta.tolist()
        enough = enough and len(delta) >= 2
        monotone = monotone and bool(len(delta) >= 2 and np.all(np.diff(delta) < 0))
    final = db_changes(rows[-2][:harmonics+1], rows[-1][:harmonics+1])
    significant = np.flatnonzero(mask).tolist()
    plateau = [max(changes[str(k)][-2:]) for k in significant]
    return dict(orders=list(orders), reported_harmonics=list(range(harmonics+1)),
        successive_db_by_harmonic=changes, every_harmonic_decreasing=monotone,
        every_harmonic_has_two_changes=enough, finest_per_harmonic_change_db=final.tolist(),
        finest_maximum_change_db=float(np.max(final)), amendment='R3-A1',
        reference_power_w=reference.tolist(), compared_harmonics=significant,
        significance_cut_dbc=-60, every_significant_harmonic_has_two_changes=all(
            len(changes[str(k)]) >= 2 for k in significant),
        last_two_maximum_change_db_by_significant_harmonic=dict(zip(map(str, significant), plateau)),
        last_two_significant_maximum_change_db=float(max(plateau)),
        finest_significant_maximum_change_db=float(np.max(final[mask])))


def transient_metrics(hb_power, reference_powers, period_changes, *, full_reference_power=None):
    """Refuse an unsettled/unrefined reference and test all bins above -60 dBc."""
    hb = _powers(hb_power)
    refs = [_powers(row) for row in reference_powers]
    if len(refs) < 3 or any(row.shape != hb.shape for row in refs):
        raise ValueError('At least three matching transient FFT refinements required')
    drift = np.asarray(period_changes, dtype=np.float64)
    if drift.shape != (len(refs),) or not np.isfinite(drift).all() or np.any(drift < 0):
        raise ValueError('Measured nonnegative period drift required for each transient')
    reference = refs[-1]
    mask = reference >= reference[1]*1e-6
    mask[0] = True
    errors = db_changes(hb, reference)
    refinement = [float(np.max(db_changes(a, b)[mask])) for a, b in zip(refs[:-1], refs[1:])]
    full = reference if full_reference_power is None else np.asarray(full_reference_power, dtype=np.float64)
    if (full.ndim != 1 or len(full) < len(hb) or not np.isfinite(full).all()
            or np.any(full < 0)):
        raise ValueError('Complete finite nonnegative reference FFT required for coverage')
    outside = np.flatnonzero(full[len(hb):] >= reference[1]*1e-6)+len(hb)
    return dict(harmonics=list(range(len(hb))), compared_harmonics=np.flatnonzero(mask).tolist(),
        hb_power_w=hb.tolist(), reference_power_w=reference.tolist(),
        harmonic_error_db=errors.tolist(), maximum_error_db=float(np.max(errors[mask])),
        reference_period_changes=drift.tolist(), reference_finest_period_change=float(drift[-1]),
        reference_successive_change_db=refinement,
        reference_refinement_decreasing=bool(np.all(np.diff(refinement) < 0)),
        significant_unreported_harmonics=outside.tolist(),
        reference_finest_change_db=refinement[-1])


def reference_matches(measured):
    return bool(measured['maximum_error_db'] <= .2 and measured['reference_finest_period_change'] < 1e-6
        and measured['reference_refinement_decreasing'] and measured['reference_finest_change_db'] <= .01
        and not measured['significant_unreported_harmonics'])


def model_cards(deck):
    """Inline fixture model lines are compared literally across executed decks."""
    return tuple(line for line in deck.splitlines() if line.lstrip().lower().startswith('.model '))


def same_models(first, second):
    a, b = model_cards(first), model_cards(second)
    return bool(a and a == b)


def aft_admitted(record):
    """R3-A1 requires an internal grid control or a documented engine binding."""
    binding = record.get('collocation_binding', {})
    orders = record.get('harmonic_orders', ())
    bound = bool(binding.get('engine') == 'xyce' and binding.get('version') == 'XyceNF Release 7.10.0'
        and binding.get('length') == '2*K+1' and binding.get('source') == SOURCE_REFERENCES['hb_implementation']
        and len(orders) >= 3 and tuple(sorted(set(orders))) == tuple(orders)
        and record.get('collocation_grid_sizes') == [2*k+1 for k in orders])
    if bound:
        rows = record.get('harmonic_order', {})
        return bool(rows and all(row['every_significant_harmonic_has_two_changes']
            and row['finest_significant_maximum_change_db'] <= .01 for row in rows.values()))
    return bool(record.get('internal_aft_grid_control_probed') is True
        and len(set(record.get('internal_aft_grid_sizes', ()))) >= 3
        and record.get('finest_internal_harmonic_change_db', float('inf')) <= .01)


def engine_probe_matches(rows):
    return all(rows.get(key, {}).get('status') == 'supported'
        and 'XyceNF Release 7.10.0' in rows[key].get('provenance', {}).get('version_text', '')
        and bool(rows[key].get('raw_artifacts')) for key in ('op', 'dc', 'ac', 'tran', 'hb'))


def unsupported_matches(rows):
    return bool(rows and all(row['state'] == 'unsupported'
        and row['diagnostics']['code'] == 'unsupported_analysis'
        and row['no_numbers'] and row['no_launch'] for row in rows))


class R3Suite:
    def __init__(self, raw):
        self.raw = Path(raw).resolve()
        self.raw.mkdir(parents=True, exist_ok=False)
        self.fixtures = fixtures()
        self.checks, self.measurements, self.hb, self.errors, self.references = [], {}, {}, {}, {}
        self.adapter = XyceAdapter(self.raw/'xyce')
        self.paths = {}
        for fixture in self.fixtures:
            path = self.raw/(fixture.name+'.cir')
            path.write_text(serialize(fixture.circuit), encoding='ascii')
            self.paths[fixture.name] = path

    def measure(self, identity, comparator, threshold, operation):
        try:
            value, detail, kwargs = operation()
            self.checks.append(check(identity, value, comparator, threshold, detail, raw=[self.raw], **kwargs))
        except Exception as exc:
            (self.raw/(identity+'.failure.txt')).write_text(traceback.format_exc(), encoding='utf-8')
            self.checks.append(check(identity, None, comparator, threshold,
                f'{type(exc).__name__}: {exc}', raw=[self.raw]))
        print(identity, self.checks[-1]['status'], self.checks[-1]['value'], flush=True)

    def run_hb(self, fixture, order, **options):
        spec = CircuitRunSpec(HBAnalysis(), self.paths[fixture.name], engine='xyce',
            required_outputs=(fixture.output,), options=dict(HB_OPTIONS, hb_harmonics=order, **options),
            limits=dict(wall_seconds=90., memory_bytes=1024*1024**2, artifact_bytes=256*1024**2))
        result = self.adapter.run(spec, drives=(fixture.drive,))
        self.measurements.setdefault('native_runs', []).append(dict(fixture=fixture.name, order=order,
            options=spec.options, state=result.state, diagnostics=result.diagnostics,
            provenance=result.provenance, raw_artifacts=result.raw_artifacts))
        if result.state != 'accepted':
            raise RuntimeError(str(result.diagnostics))
        np.savez(self.raw/(fixture.name+f'-hb-{order}-{len(self.measurements["native_runs"])}.npz'), **result.vectors)
        return result

    def probe(self):
        measured = probe_capabilities(self.raw/'capability-probe')
        self.measurements['engine_probe'] = measured
        # Native OP is an additional admission check for the amplifier card.
        fixture_probes = {}
        for fixture in self.fixtures:
            runs = []
            for engine, adapter in (('xyce', self.adapter), ('ngspice', NgspiceAdapter(self.raw/'ngspice-op'))):
                result = adapter.run(CircuitRunSpec(OPAnalysis(), self.paths[fixture.name], engine=engine,
                    required_outputs=(fixture.output,)))
                runs.append(dict(engine=engine, state=result.state, provenance=result.provenance,
                    diagnostics=result.diagnostics, raw_artifacts=result.raw_artifacts,
                    bias_v=float(result.vectors[fixture.output][0].real) if result.state == 'accepted' else None))
            result = self.run_hb(fixture, 15)
            fixture_probes[fixture.name] = dict(op=runs, hb_state=result.state, scope=fixture.admission)
        self.measurements['fixture_probes'] = fixture_probes
        # probe_capabilities is a measured receipt; the package record cannot
        # substitute for the actual native runs in this gate.
        rows = measured.get('analyses', measured)
        supported = engine_probe_matches(rows)
        admitted = all(all(row['state'] == 'accepted' for row in item['op'])
            and item['hb_state'] == 'accepted' for item in fixture_probes.values())
        return bool(supported and admitted), json.dumps(dict(probe=measured, fixtures=fixture_probes)), {'units': 'boolean'}

    def solve(self, fixture):
        if fixture.name in self.hb:
            return self.hb[fixture.name]
        if fixture.name in self.errors:
            raise RuntimeError(self.errors[fixture.name])
        results = []
        try:
            for order in ORDERS:
                results.append(self.run_hb(fixture, order))
        except Exception as exc:
            self.errors[fixture.name] = str(exc)
            raise
        self.hb[fixture.name] = results
        return results

    def convergence(self):
        measured = {}
        for fixture in self.fixtures:
            results = self.solve(fixture)
            powers = [spectral_powers(result, fixture.drive.frequency_hz, fixture.output,
                fixture.resistance_ohms, order) for order, result in zip(ORDERS, results)]
            reference = self.measurements['refined_transient'][fixture.name]['reference_power_w']
            measured[fixture.name] = order_metrics(ORDERS, powers, reference)
        self.measurements['harmonic_order'] = measured
        return max(row['last_two_significant_maximum_change_db'] for row in measured.values()), 'R3-A1: '+json.dumps(measured), {
            'units': 'dB', 'extra_conditions': [(name+': significant bins have two changes and finest <= 0.05 dB',
                row['every_significant_harmonic_has_two_changes'] and row['finest_significant_maximum_change_db'] <= .05)
                for name, row in measured.items()]}

    def reference(self):
        measured = {}
        for fixture in self.fixtures:
            hb = spectral_powers(self.solve(fixture)[-1], fixture.drive.frequency_hz, fixture.output,
                fixture.resistance_ohms, HARMONICS)
            flow = NgspiceFlow(fixture.circuit, (fixture.drive,), fixture.period_s,
                self.raw/(fixture.name+'-reference'), wall_seconds=120., artifact_bytes=512*1024**2,
                options=dict(reltol=1e-10, abstol=1e-15, vntol=1e-12, trtol=3., chgtol=1e-20))
            powers, drifts, decks = [], [], []
            for steps in REFERENCE_STEPS:
                vectors, receipt = flow.transient(fixture.initial, fixture.period_s/steps, REFERENCE_PERIODS)
                deck_path = Path(receipt['raw_directory'])/'circuit.cir'
                if deck_path.is_file():
                    self.references[fixture.name] = str(deck_path)
                if receipt['state'] != 'accepted':
                    raise RuntimeError(str(receipt))
                _, previous = sample_period(vectors, fixture.period_s, REFERENCE_PERIODS-2, 16384, (fixture.output,))
                grid, wave = sample_period(vectors, fixture.period_s, REFERENCE_PERIODS-1, 16384, (fixture.output,))
                power = harmonic_powers(wave[0], fixture.resistance_ohms, HARMONICS)
                full = harmonic_powers(wave[0], fixture.resistance_ohms, len(wave[0])//2-1)
                powers.append(power)
                drifts.append(waveform_difference(previous, wave))
                decks.append(str(Path(receipt['raw_directory'])/'circuit.cir'))
                np.savez(self.raw/(fixture.name+f'-reference-{steps}.npz'), uniform_time_s=grid,
                    waveform_v=wave, previous_v=previous, harmonic_power_w=power, full_power_w=full)
            row = transient_metrics(hb, powers, drifts, full_reference_power=full)
            row.update(periods=REFERENCE_PERIODS, steps_per_period=list(REFERENCE_STEPS),
                samples_per_period=16384, runs=flow.runs, model_decks=decks,
                reference_engine='ngspice-47', temperature_k=flow.temperature)
            measured[fixture.name] = row
            self.measurements['refined_transient'] = measured
        self.measurements['refined_transient'] = measured
        return max(row['maximum_error_db'] for row in measured.values()), json.dumps(measured), {
            'units': 'dB', 'extra_conditions': [(name+': settled/refined and no significant omitted bins',
                reference_matches(row)) for name, row in measured.items()]}

    def aft(self):
        measured = dict(amendment='R3-A1', internal_aft_grid_control_probed=False, internal_aft_grid_sizes=[],
            source_references=SOURCE_REFERENCES, output_reconstruction_only={})
        for fixture in self.fixtures:
            powers, sizes = [], []
            for count in (257, 513, 1025):
                result = self.run_hb(fixture, ORDERS[-1], hb_num_time_points=count)
                powers.append(spectral_powers(result, fixture.drive.frequency_hz, fixture.output,
                    fixture.resistance_ohms, HARMONICS))
                sizes.append(len(result.spectra['hb_td:time']))
            delta = [float(np.max(db_changes(a, b))) for a, b in zip(powers[:-1], powers[1:])]
            measured['output_reconstruction_only'][fixture.name] = dict(requested_points=[257, 513, 1025],
                saved_points=sizes, successive_harmonic_change_db=delta,
                warning='NUMTPTS output density is not the nonlinear AFT evaluation grid')
        # R3-A1 binds this source-backed rule only to the actually probed version.
        if (CAPABILITIES['engine'] == 'xyce' and CAPABILITIES['version'] == 'XyceNF Release 7.10.0'
                and engine_probe_matches(self.measurements.get('engine_probe', {}))):
            measured.update(collocation_binding=dict(engine='xyce', version=CAPABILITIES['version'],
                length='2*K+1', source=SOURCE_REFERENCES['hb_implementation']),
                harmonic_orders=list(ORDERS), collocation_grid_sizes=[2*k+1 for k in ORDERS],
                harmonic_order=self.measurements['harmonic_order'])
        self.measurements['aft'] = measured
        if 'collocation_binding' not in measured:
            return None, json.dumps(measured), {'units': 'dB', 'blocked':
                'R3-A1: no documented collocation binding for the probed engine/version and no independently '
                'adjustable internal AFT grid; NUMTPTS is reconstruction only. The 0.01 dB threshold is unchanged.'}
        value = max(row['finest_significant_maximum_change_db'] for row in measured['harmonic_order'].values())
        return value, json.dumps(measured), {'units': 'dB', 'extra_conditions': [(
            'R3-A1: documented 2*K+1 collocation binding and significant-bin finest change <= 0.01 dB',
            aft_admitted(measured))]}

    def tolerance(self):
        measured = {}
        for fixture in self.fixtures:
            baseline = self.solve(fixture)[-1]
            options = {key: HB_OPTIONS[key]/10 for key in ('hb_reltol', 'hb_abstol', 'hb_rhstol')}
            refined = self.run_hb(fixture, ORDERS[-1], **options)
            powers = [spectral_powers(item, fixture.drive.frequency_hz, fixture.output,
                fixture.resistance_ohms, HARMONICS) for item in (baseline, refined)]
            delta = db_changes(*powers)
            measured[fixture.name] = dict(baseline={key: HB_OPTIONS[key] for key in options}, refined=options,
                per_harmonic_change_db=delta.tolist(), maximum_change_db=float(np.max(delta)))
        self.measurements['newton_tolerance'] = measured
        return max(row['maximum_change_db'] for row in measured.values()), json.dumps(measured), {'units': 'dB'}

    def unsupported(self):
        fixture = self.fixtures[0]
        modes = [PSSHBAnalysis(), PSSShootingAnalysis(), PACAnalysis(), PNoiseAnalysis(),
                 NoiseAnalysis('out', 'V1', 1., 1e6)]
        measured = []
        for analysis in modes:
            result = self.adapter.run(CircuitRunSpec(analysis, self.paths[fixture.name], engine='xyce'))
            measured.append(dict(mode=analysis.kind, state=result.state, diagnostics=result.diagnostics,
                no_numbers=not result.vectors, no_launch=not result.raw_artifacts))
        for name, drives, options in (
            ('autonomous_hb', (), {}),
            ('multi_tone_hb', (fixture.drive, SineDrive('V1', 0., .1, 1414.213562373095)), {}),
            ('internal_aft_oversampling', (fixture.drive,), dict(hb_oversample=2))):
            result = self.adapter.run(CircuitRunSpec(HBAnalysis(), self.paths[fixture.name], engine='xyce',
                options=options), drives=drives)
            measured.append(dict(mode=name, state=result.state, diagnostics=result.diagnostics,
                no_numbers=not result.vectors, no_launch=not result.raw_artifacts))
        self.measurements['unsupported'] = measured
        return unsupported_matches(measured), json.dumps(measured), {'units': 'boolean'}

    def model_identity(self):
        measured = {}
        for fixture in self.fixtures:
            hb = self.solve(fixture)[-1]
            # Literal deck identity is independent of reference settlement or
            # FFT acceptance, but still requires an actual transient deck.
            reference = Path(self.references[fixture.name])
            hb_path = Path(hb.raw_artifacts['circuit.cir'])
            first, second = hb_path.read_text(encoding='ascii'), reference.read_text(encoding='ascii')
            measured[fixture.name] = dict(identical_model_cards=same_models(first, second),
                hb_deck=str(hb_path), reference_deck=str(reference),
                model_cards=list(model_cards(first)), admission=fixture.admission,
                temperature_k=300.15, same_source_topology=Path(hb.raw_artifacts['source.cir']).read_text(
                    encoding='ascii') == serialize(fixture.circuit))
        self.measurements['same_models'] = measured
        return all(row['identical_model_cards'] and row['same_source_topology'] for row in measured.values()), json.dumps(measured), {'units': 'boolean'}

    def execute(self):
        operations = (self.probe, self.convergence, self.reference, self.aft,
                      self.tolerance, self.unsupported, self.model_identity)
        comparisons = (('bool', True), ('<=', .05), ('<=', .2), ('<=', .01),
                       ('<=', .01), ('bool', True), ('bool', True))
        # Both R3-A1 checks use the exact reference significance cut. Run that
        # independent reference first, retaining the original artifact check order.
        for index in (0, 2, 1, 3, 4, 5, 6):
            identity, operation = CHECK_IDS[index], operations[index]
            comparator, threshold = comparisons[index]
            self.measure(identity, comparator, threshold, operation)
            (self.raw/'measurements.json').write_text(json.dumps(self.measurements,
                indent=2, allow_nan=False)+'\n', encoding='utf-8')
        self.checks.sort(key=lambda row: CHECK_IDS.index(row['id']))
        return self.checks


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('tmp/harp/handover/artifacts'))
    args = parser.parse_args(argv)
    started = time.perf_counter()
    suite = R3Suite(REPO/'tmp/harp/handover/raw'/stamp()/'R3')
    checks = suite.execute()
    path = write('R3', checks, args.out, started=started, env=environment(), repo=REPO)
    print(json.dumps(dict(artifact=str(path), raw=str(suite.raw), checks=[
        dict(id=row['id'], status=row['status'], value=row['value']) for row in checks]), indent=2), flush=True)
    return 0 if all(row['status'] == 'pass' for row in checks) else 1


if __name__ == '__main__':
    raise SystemExit(main())
