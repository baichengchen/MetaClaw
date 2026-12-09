"""R4 driven shooting qualification; gate artifacts use the shared writer only."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time
import traceback

import numpy as np

from metaclaw_solvers.circuit_engine.gate_artifacts import check, environment, stamp, write
from .netlist import Device, Model, Netlist
from .pss import (CAPABILITIES, SineDrive, NgspiceFlow, shooting_newton, relative_closure,
                  sample_period, waveform_difference, harmonic_powers)

REPO = Path(__file__).resolve().parents[3]
CHECK_IDS = ('r4.capability_probe_recorded', 'r4.driven_period_closure',
             'r4.matches_long_transient_steady_state', 'r4.waveform_refinement',
             'r4.startup_transient_not_mistaken', 'r4.autonomous_status_explicit')


def diode_fixture():
    return Netlist('Driven generic diode RC rectifier; no hidden junction storage', ('in', 'anode', 'out'), (
        Device('V1', ('in', '0'), dc=0.), Device('RS', ('in', 'anode'), value=100.),
        Device('D1', ('anode', 'out'), model='generic_d'), Device('RL', ('out', '0'), value=1e4),
        Device('C1', ('out', '0'), value=1e-7)), models=(
            Model('generic_d', 'D', (('IS', 1e-14), ('N', 1.2), ('RS', 0.), ('CJO', 0.), ('TT', 0.))),))


def probe_recorded(receipt):
    """Native failure/timeout is useful evidence; an unversioned banner is not."""
    root = Path(receipt.get('raw_directory', ''))
    return bool(receipt.get('native_pss') is True and receipt.get('state') in ('accepted', 'failed', 'timeout')
                and 15 < receipt.get('wall_limit_seconds', 0) <= 120
                and receipt.get('pss_command', '').startswith('pss ')
                and 'ngspice-47' in receipt.get('version_text', '')
                and all((root/name).is_file() for name in ('circuit.cir', 'version.log', 'native.log', 'receipt.json')))


def comparison_metrics(pss_wave, reference_wave, reference_previous, resistance=1e4):
    pss_power = harmonic_powers(pss_wave[0], resistance, 7)
    ref_power = harmonic_powers(reference_wave[0], resistance, 7)
    if np.any(pss_power <= 0) or np.any(ref_power <= 0):
        raise ValueError('All declared DC/harmonic power bins must be resolved and positive')
    return dict(reference_period_change=waveform_difference(reference_previous, reference_wave),
                waveform_relative_error=waveform_difference(reference_wave, pss_wave),
                harmonic_power_db_error=float(np.max(abs(10*np.log10(pss_power/ref_power)))),
                pss_power_w=pss_power.tolist(), reference_power_w=ref_power.tolist(), harmonics=list(range(8)))


def reference_matches(metrics):
    return bool(metrics['reference_period_change'] < 1e-6 and metrics['waveform_relative_error'] <= 1e-3
                and metrics['harmonic_power_db_error'] <= .2)


def refinement_metrics(powers):
    a = np.asarray(powers, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] < 4 or a.shape[1] < 2 or not np.isfinite(a).all() or np.any(a <= 0):
        raise ValueError('Four levels (three refinements) and resolved harmonic powers required')
    amplitudes = np.sqrt(a[:, 1:])
    per_harmonic = abs(np.diff(amplitudes, axis=0))/amplitudes[-1]
    changes = np.max(per_harmonic, axis=1)
    return dict(successive_relative_amplitude_changes=changes.tolist(),
                per_harmonic_relative_amplitude_changes=per_harmonic.tolist(),
                decreasing=bool(np.all(np.diff(per_harmonic, axis=0) < 0)), refinements=len(a)-1)


def autonomous_explicit(capabilities):
    return all(str(capabilities.get(key, '')).startswith('unsupported:')
               for key in ('autonomous_pss', 'periodic_noise', 'hb', 'pac'))


class R4Suite:
    def __init__(self, raw):
        self.raw = Path(raw).resolve(); self.raw.mkdir(parents=True, exist_ok=False)
        self.measurements, self.checks = {}, []
        self.flow = NgspiceFlow(diode_fixture(), (SineDrive('V1', 0., 1.2, 1e3),), 1e-3,
            self.raw/'diode', wall_seconds=60., options={'reltol': 1e-7, 'trtol': 3.})
        self.solutions = []
        self.solve_error = None

    def measure(self, identity, comparator, threshold, operation):
        try:
            value, detail, kwargs = operation()
            self.checks.append(check(identity, value, comparator, threshold, detail, raw=[str(self.raw)], **kwargs))
        except Exception as exc:
            (self.raw/(identity+'.failure.txt')).write_text(traceback.format_exc(), encoding='utf-8')
            self.checks.append(check(identity, None, comparator, threshold,
                f'{type(exc).__name__}: {exc}', raw=[str(self.raw)]))

    def probe(self):
        _, receipt = self.flow.transient([.1], self.flow.period_s/256, wall_seconds=60., native_pss=True)
        self.measurements['native_probe'] = receipt
        return probe_recorded(receipt), ('Driven diode native experimental '+receipt.get('pss_command', '')+
            f'; outcome={receipt["state"]}; measured wall={receipt["wall_seconds"]}; '+receipt.get('message', '')+
            '; this check records the probe, not native PSS admission'), {}

    def solve(self):
        if self.solutions: return self.solutions
        if self.solve_error: raise RuntimeError(self.solve_error)
        records, powers, solutions = [], [], []
        for denominator in (512, 1024, 2048, 4096):
            solution = shooting_newton(self.flow, [.1], self.flow.period_s/denominator, samples=4096)
            record = dict(steps_per_period=denominator, state=solution.state,
                diagnostics=solution.diagnostics, history=solution.history,
                initial=solution.initial.tolist(), final=solution.final.tolist())
            records.append(record)
            if solution.state != 'accepted':
                self.measurements['shooting'] = records
                self.solve_error = str(record)
                raise RuntimeError(str(record))
            _, wave = sample_period(solution.vectors, self.flow.period_s, 1, 4096, ('v(out)',))
            power = harmonic_powers(wave[0], 1e4, 7)
            powers.append(power.tolist())
            np.savez(self.raw/f'shooting-{denominator}.npz', **solution.vectors,
                     initial=solution.initial, final=solution.final, uniform_waveform=wave, harmonic_power_w=power)
            solutions.append(solution)
        self.measurements['shooting'], self.measurements['powers'] = records, powers
        self.solutions = solutions
        return self.solutions

    def closure(self):
        solutions = self.solve()
        value = max(s.diagnostics['closure'] for s in solutions)
        self.measurements['state_identification'] = [asdict(s) for s in self.flow.states]
        return value, ('All four shooting integrations, explicit C1 voltage; finite-difference Newton with continuous '
                       'two-period state and complete-waveform closure; internal device storage CJO=TT=0'), {
            'extra_conditions': [('four accepted levels', len(solutions) == 4)]}

    def reference(self):
        solution = self.solve()[-1]
        vectors, receipt = self.flow.transient([0.], self.flow.period_s/4096, 64)
        if receipt['state'] != 'accepted': raise RuntimeError(str(receipt))
        _, previous = sample_period(vectors, self.flow.period_s, 62, 4096, ('v(out)',))
        grid, reference = sample_period(vectors, self.flow.period_s, 63, 4096, ('v(out)',))
        _, pss = sample_period(solution.vectors, self.flow.period_s, 1, 4096, ('v(out)',))
        measured = comparison_metrics(pss, reference, previous)
        measured.update(periods=64, max_step_s=self.flow.period_s/4096, initial_state=[0.])
        self.measurements['long_transient'] = measured
        np.savez(self.raw/'long-transient.npz', **vectors, uniform_time_s=grid,
                 reference=reference, previous=previous, shooting=pss)
        return measured['waveform_relative_error'], json.dumps(measured), {
            'extra_conditions': [('reference period change <1e-6', measured['reference_period_change'] < 1e-6),
                                 ('all harmonics 0..7 within 0.2 dB', measured['harmonic_power_db_error'] <= .2)]}

    def refinement(self):
        self.solve()
        measured = refinement_metrics(self.measurements['powers'])
        self.measurements['refinement'] = measured
        return measured['decreasing'], json.dumps(measured), {'series': measured['successive_relative_amplitude_changes'],
            'extra_conditions': [('at least three refinements', measured['refinements'] >= 3)]}

    def startup(self):
        vectors, receipt = self.flow.transient([0.], self.flow.period_s/2048, 2)
        if receipt['state'] != 'accepted': raise RuntimeError(str(receipt))
        first, second = (self.flow.state_at(vectors, p*self.flow.period_s) for p in (1, 2))
        residual = relative_closure(first, second)
        _, a = sample_period(vectors, self.flow.period_s, 0, 4096, ('v(out)',))
        _, b = sample_period(vectors, self.flow.period_s, 1, 4096, ('v(out)',))
        measured = dict(short_periods=2, state_closure=residual, waveform_closure=waveform_difference(a, b),
                        first_endpoint=first.tolist(), second_endpoint=second.tolist())
        self.measurements['startup'] = measured
        np.savez(self.raw/'startup.npz', **vectors, first=a, second=b)
        return residual, json.dumps(measured)+'; deliberately unsteady startup is rejected', {}

    def optional_ihp(self):
        """Supplementary low-frequency plumbing; never upgrades PDK model status."""
        admission = json.loads((REPO/'docs/harp/PDK_ADMISSION.json').read_text(encoding='utf-8'))
        row = next(r for r in admission['verified_devices'] if r['device'] == 'npn13G2')
        if row['status'] != 'verified': raise ValueError('IHP bias fixture is not admitted')
        model = Path(row['model_root'])/'cornerHBT.lib'
        bias = row['bias']
        # Clamped 0.85 V base/1.5 V collector R0 bias, with a small 100 Hz input.
        # Series collector R produces CE voltage gain and remains below VCE max.
        circuit = Netlist('IHP npn13G2 driven CE, verified-bias-only', ('vcc', 'b', 'c'), (
            Device('VCC', ('vcc', '0'), dc=bias['vce_v']), Device('VB', ('b', '0'), dc=bias['vbe_v']),
            Device('RC', ('vcc', 'c'), value=10.), Device('CL', ('c', '0'), value=1e-6),
            Device('XQ', ('c', 'b', '0', '0'), model='npn13G2', parameters=(('Nx', bias['nx']),))),
            libraries=((str(model), row['corner']),))
        flow = NgspiceFlow(circuit, (SineDrive('VB', bias['vbe_v'], 1e-3, 100.),), .01,
            self.raw/'ihp', model_manifest=(model,), options={'reltol': 1e-7}, wall_seconds=30.)
        solution = shooting_newton(flow, [1.49], .01/1024, samples=2048)
        measured = dict(status='verified-bias-only', state=solution.state, diagnostics=solution.diagnostics,
                        history=solution.history, limitation='100 Hz plumbing only; inaccessible internal VBIC charge is approximated')
        reference, receipt = flow.transient([1.49], .01/2048, 16)
        if receipt['state'] != 'accepted': raise RuntimeError(str(receipt))
        _, previous = sample_period(reference, .01, 14, 2048, ('v(c)',))
        _, last = sample_period(reference, .01, 15, 2048, ('v(c)',))
        measured['long_reference_period_change'] = waveform_difference(previous, last)
        measured['reference_initial_state'] = [1.49]
        measured['observed_ranges'] = {name: [float(values.real.min()), float(values.real.max())]
            for name, values in reference.items() if name in ('v(c)', 'v(b)', 'i(vcc)', 'i(vb)')}
        collector, base = reference['v(c)'].real, reference['v(b)'].real
        measured['forward_active_bias_observed'] = bool(np.all(collector > base) and np.all(collector <= bias['vce_v'])
            and np.all(base > 0) and np.all(base < 1.2) and np.all(-reference['i(vcc)'].real > 0))
        np.savez(self.raw/'ihp-reference.npz', **reference, last=last, previous=previous)
        if solution.state == 'accepted':
            _, pss = sample_period(solution.vectors, .01, 1, 2048, ('v(c)',))
            measured['comparison'] = comparison_metrics(bias['vce_v']-pss, bias['vce_v']-last,
                                                       bias['vce_v']-previous, 10.)
            np.savez(self.raw/'ihp-comparison.npz', **solution.vectors, reference=last, previous=previous, shooting=pss)
        self.measurements['ihp'] = measured
        self.measurements['ihp_runs'] = flow.runs

    def execute(self):
        self.measure(CHECK_IDS[0], 'bool', True, self.probe)
        self.measure(CHECK_IDS[1], '<=', 1e-6, self.closure)
        self.measure(CHECK_IDS[2], '<=', 1e-3, self.reference)
        self.measure(CHECK_IDS[3], 'bool', True, self.refinement)
        self.measure(CHECK_IDS[4], '>', 1e-6, self.startup)
        self.measure(CHECK_IDS[5], 'bool', True, lambda: (autonomous_explicit(CAPABILITIES), json.dumps(CAPABILITIES), {}))
        try: self.optional_ihp()
        except Exception as exc:
            self.measurements['ihp'] = dict(state='failed', status='verified-bias-only', message=str(exc))
            (self.raw/'ihp.failure.txt').write_text(traceback.format_exc(), encoding='utf-8')
        self.measurements.update(capabilities=CAPABILITIES, native_runs=self.flow.runs)
        (self.raw/'measurements.json').write_text(json.dumps(self.measurements, indent=2, allow_nan=False)+'\n', encoding='utf-8')
        return self.checks


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('tmp/harp/handover/artifacts'))
    args = parser.parse_args(argv)
    started = time.perf_counter()
    suite = R4Suite(REPO/'tmp/harp/handover/raw'/stamp()/'R4')
    checks = suite.execute()
    path = write('R4', checks, args.out, started=started, env=environment(), repo=REPO)
    print(json.dumps(dict(artifact=str(path), raw=str(suite.raw), checks=[dict(id=c['id'], status=c['status'], value=c['value']) for c in checks]), indent=2))
    return 0 if all(c['status'] == 'pass' for c in checks) else 1


if __name__ == '__main__':
    raise SystemExit(main())
