"""R1 native circuit admission. Run as a module; all gate writes use the shared writer."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import time
import traceback

import numpy as np

from metaclaw_solvers.circuit_engine.gate_artifacts import check, environment, stamp, write
from .analytic import (rc_transfer, rlc_transfer, fit_rc_pole, fit_rlc_resonance,
                       kcl_scaled_residual, rc_pulse_response, rlc_pulse_response,
                       refinement_metrics, diode_conductance, two_port_scattering)
from .contracts import (OPAnalysis, ACAnalysis, TransientAnalysis, CircuitRunSpec, NGSPICE)
from .netlist import Device, Model, Subcircuit, Netlist, serialize, parse, graph_identity
from .ngspice import NgspiceAdapter

REPO = Path(__file__).resolve().parents[3]
PDK = REPO/'docs/harp/PDK_ADMISSION.json'


def bias_fixture_matches(row, measured_current, ac_current):
    """R0 bias-only admission cannot be upgraded by a label or empty AC array."""
    reference = row['measured_voltage_source_current_a']
    ac = np.asarray(ac_current, dtype=np.complex128)
    return bool(row['status'] == 'verified' and np.isfinite(measured_current) and reference != 0
                and abs(measured_current/reference-1) <= 1e-6 and ac.size
                and np.isfinite(ac).all() and np.any(abs(ac) > 0))


def hicum_remains_excluded(row):
    return row['status'] == 'experimental' and bool(row['ignored_parameters'])


def passive(kind='rc', *, pulse=None):
    source = Device('V1', ('in', '0'), dc=1. if pulse is None else pulse[0],
                    ac=(1., 0.), pulse=pulse)
    if kind == 'rc':
        return Netlist('R1 RC 1k 1n capacitor output', ('in', 'out'), (
            source, Device('R1', ('in', 'out'), value=1e3), Device('C1', ('out', '0'), value=1e-9)))
    return Netlist('R1 series RLC 10ohm 1u 1n capacitor output', ('in', 'mid', 'out'), (
        source, Device('R1', ('in', 'mid'), value=10.), Device('L1', ('mid', 'out'), value=1e-6),
        Device('C1', ('out', '0'), value=1e-9)))


class R1Suite:
    def __init__(self, raw):
        self.raw = Path(raw).resolve()
        self.raw.mkdir(parents=True, exist_ok=False)
        (self.raw/'inputs').mkdir()
        self.adapter = NgspiceAdapter(self.raw/'native')
        self.runs = []
        self.measurements = {}
        self.checks = []

    def solve(self, name, netlist, analysis, **kwargs):
        path = self.raw/'inputs'/f'{name}.cir'
        path.write_text(serialize(netlist), encoding='ascii')
        result = self.adapter.run(CircuitRunSpec(analysis, path, **kwargs))
        self.runs.append({'name': name, 'state': result.state, 'diagnostics': result.diagnostics,
                          'provenance': result.provenance, 'artifacts': result.raw_artifacts})
        if result.state != 'accepted':
            raise RuntimeError(f'{name}: {result.state}: {result.diagnostics}; raw={result.raw_artifacts}')
        np.savez(self.raw/f'{name}.npz', **result.vectors)
        return result

    def measure(self, identity, comparator, threshold, operation):
        try:
            value, detail, kwargs = operation()
            self.checks.append(check(identity, value, comparator, threshold, detail,
                                     raw=[str(self.raw.relative_to(REPO))], **kwargs))
        except Exception as exc:
            (self.raw/f'{identity}.failure.txt').write_text(traceback.format_exc(), encoding='utf-8')
            self.checks.append(check(identity, None, comparator, threshold,
                f'Attempted check failed: {type(exc).__name__}: {exc}', raw=[str(self.raw.relative_to(REPO))]))

    def roundtrip(self):
        hierarchy = Netlist('Ordered hierarchy and model fixture', ('out', 'in', 'ground_ref'), (
            Device('Xtop', ('in', 'out', '0'), model='cell'),), subcircuits=(
                Subcircuit('cell', ('p', 'q', 'g'), (Device('Xinner', ('p', 'q'), model='nested'),
                    Device('D1', ('q', 'g'), model='local_d'))),
                Subcircuit('nested', ('a', 'b'), (Device('R1', ('a', 'b'), value=123.4),))),
            models=(Model('local_d', 'D', (('IS', 1e-14), ('N', 1.2))),))
        circuits = [passive(), passive('rlc'), hierarchy]
        records = json.loads(PDK.read_text(encoding='utf-8'))
        circuits += [self.device_fixture(row)[0] for row in records['verified_devices']]
        identities = []
        for i, circuit in enumerate(circuits):
            text = serialize(circuit)
            (self.raw/'inputs'/f'roundtrip-{i}.cir').write_text(text, encoding='ascii')
            restored = parse(text)
            identities.append(graph_identity(circuit) == graph_identity(restored) and serialize(restored) == text)
        mutation = replace(hierarchy, nodes=('in', 'out', 'ground_ref'))
        detected = graph_identity(mutation) != graph_identity(hierarchy)
        self.measurements['graph'] = {'fixtures': len(circuits), 'equal': sum(identities),
                                      'node_order_mutation_detected': detected}
        return all(identities) and detected, f'{sum(identities)}/{len(circuits)} ordered graph roundtrips; node-order mutation detected={detected}', {}

    def kcl(self):
        circuit = Netlist('Independent resistor KCL', ('in', 'mid'), (
            Device('V1', ('in', '0'), value=1.), Device('R1', ('in', 'mid'), value=1e3),
            Device('R2', ('mid', '0'), value=2e3), Device('R3', ('in', '0'), value=3e3)))
        result = self.solve('dc-kcl', circuit, OPAnalysis(), required_outputs=('v(in)', 'v(mid)', 'i(v1)'))
        v = {n: float(result.nodes[f'v({n})'][0].real) for n in circuit.nodes}
        branches = [(d.pins[0], d.pins[1], (v.get(d.pins[0], 0.)-v.get(d.pins[1], 0.))/d.value)
                    for d in circuit.devices if d.name.startswith('R')]
        branches.append(('in', '0', float(result.nodes['i(v1)'][0].real)))
        residual = kcl_scaled_residual(v, branches)
        self.measurements['kcl'] = {'node_voltages_v': v, 'branches_a': branches, 'scaled_residual': residual}
        return residual, 'KCL independently recomputed from resistor laws and native voltage-source branch current; scale=sum abs incident currents per node', {}

    def ac_fixtures(self):
        if 'ac' not in self.measurements:
            measurements = {}
            for name, ref in [('rc', rc_transfer), ('rlc', rlc_transfer)]:
                result = self.solve(name+'-ac', passive(name), ACAnalysis(1e3, 1e8, 100),
                                    required_outputs=('frequency', 'v(out)', 'v(in)'))
                f = result.vectors['frequency'].real
                h = result.nodes['v(out)']/result.nodes['v(in)']
                expected = ref(f)
                error = float(np.max(abs(h-expected)))
                fitted = fit_rc_pole(f, h) if name == 'rc' else fit_rlc_resonance(f, h)
                target = 1/(2*np.pi*(1e-6 if name == 'rc' else np.sqrt(1e-6*1e-9)))
                measurements[name] = {'rows': len(f), 'fit_hz': fitted, 'analytic_hz': target,
                    'relative_error': abs(fitted-target)/target, 'max_complex_error': error}
                np.savez(self.raw/(name+'-ac-comparison.npz'), frequency_hz=f, transfer=h, analytic=expected)
            self.measurements['ac'] = measurements
        return self.measurements['ac']

    def pole(self, kind):
        measured = self.ac_fixtures()[kind]
        return measured['relative_error'], json.dumps(measured)+(
            '; resonance is the undamped natural frequency fitted from the full complex denominator, not the damped capacitor amplitude peak'
            if kind == 'rlc' else '; pole fitted to full complex AC'), {}

    def complex_ac(self):
        measured = self.ac_fixtures()
        columns_v, columns_i = [], []
        for column in range(2):
            circuit = Netlist('Two-port unequal reference resistor', ('p1', 'p2'), (
                Device('V1', ('p1', '0'), dc=0., ac=(float(column == 0), 0.)),
                Device('V2', ('p2', '0'), dc=0., ac=(float(column == 1), 0.)),
                Device('R1', ('p1', 'p2'), value=100.)))
            result = self.solve(f'port-column-{column}', circuit, ACAnalysis(1e3, 1e6, 3),
                                required_outputs=('v(p1)', 'v(p2)', 'i(v1)', 'i(v2)'))
            columns_v.append(np.stack([result.nodes['v(p1)'], result.nodes['v(p2)']], axis=-1))
            columns_i.append(-np.stack([result.nodes['i(v1)'], result.nodes['i(v2)']], axis=-1))
        v, i = np.stack(columns_v, axis=-1), np.stack(columns_i, axis=-1)
        z1, z2, resistance = 37., 83., 100.
        scattering = two_port_scattering(v, i, (z1, z2))
        expected = np.array([[resistance+z2-z1, 2*np.sqrt(z1*z2)],
                             [2*np.sqrt(z1*z2), resistance+z1-z2]], dtype=np.complex128)/(resistance+z1+z2)
        port_error = float(np.max(abs(scattering-expected)))
        np.savez(self.raw/'unequal-reference-ports.npz', voltage=v, current=i,
                 zref_ohm=np.array([z1, z2]), scattering=scattering, analytic=expected)
        self.measurements['ports'] = {'zref_ohm': [z1, z2], 'max_complex_error': port_error}
        return max(row['max_complex_error'] for row in measured.values()), json.dumps(measured)+f'; unequal-Zref native two-port max |dS|={port_error}', {
            'extra_conditions': [('native unequal-reference S <= 0.01', port_error <= .01)]}

    def transient(self):
        ladders = {}
        for kind, steps, pulse, stop, reference in [
            ('rc', [2e-7, 1e-7, 5e-8, 2.5e-8], (0., 1., 1e-6, 2e-7, 2e-7, 3e-6, 9e-6), 8e-6, rc_pulse_response),
            ('rlc', [8e-9, 4e-9, 2e-9, 1e-9], (0., 1., 1e-7, 5e-8, 5e-8, 5e-7, 2e-6), 1e-6, rlc_pulse_response)]:
            errors, rows = [], []
            for index, step in enumerate(steps):
                result = self.solve(f'{kind}-transient-{index}', passive(kind, pulse=pulse),
                    TransientAnalysis(step, stop, step), required_outputs=('time', 'v(out)'),
                    options={'reltol': .05, 'vntol': .01, 'abstol': 1e-9, 'trtol': 100., 'method': 'trap', 'maxord': 2})
                t, actual = result.vectors['time'].real, result.nodes['v(out)'].real
                expected = reference(t, pulse=pulse)
                error = float(np.max(abs(actual-expected)))
                errors.append(error)
                rows.append({'max_step_s': step, 'max_absolute_error_v': error, 'native_rows': len(t)})
                np.savez(self.raw/f'{kind}-transient-{index}-comparison.npz', time_s=t, actual=actual, analytic=expected)
            metrics = refinement_metrics(steps, errors)
            ladders[kind] = {'levels': rows, **metrics}
        self.measurements['transient'] = ladders
        value = min(row['observed_order'] for row in ladders.values())
        return value, json.dumps(ladders)+'; exact finite-slope pulse references at native timestamps; fixed loose LTE settings expose maximum-step refinement; adapter defaults remain tight', {
            'extra_conditions': [(kind+' strict monotone decrease and >=3 levels',
                                  row['monotone'] and len(row['levels']) >= 3) for kind, row in ladders.items()],
            'series': [{'fixture': kind, **level} for kind, row in ladders.items() for level in row['levels']]}

    def diode(self):
        def fixture(bias):
            return Netlist('Explicit generic diode zero series resistance', ('d',), (
                Device('VB', ('d', '0'), dc=bias, ac=(1., 0.)), Device('D1', ('d', '0'), model='DGEN')),
                models=(Model('DGEN', 'D', (('IS', 1e-14), ('N', 1.2), ('RS', 0.), ('CJO', 0.), ('TT', 0.))),))
        bias, delta, temperature = .65, 1e-5, 300.15
        center = self.solve('diode-op', fixture(bias), OPAnalysis(), options={'gmin': 1e-18})
        current = -float(center.nodes['i(vb)'][0].real)
        conductance = diode_conductance(current, 1.2, temperature)
        values = []
        for name, voltage in [('minus', bias-delta), ('plus', bias+delta)]:
            point = self.solve('diode-'+name, fixture(voltage), OPAnalysis(), options={'gmin': 1e-18})
            values.append(-float(point.nodes['i(vb)'][0].real))
        fd = (values[1]-values[0])/(2*delta)
        ac = self.solve('diode-ac', fixture(bias), ACAnalysis(1., 1., 1, 'lin'), options={'gmin': 1e-18})
        ac_g = -ac.nodes['i(vb)'][0]/ac.nodes['v(d)'][0]
        relative = max(abs(fd/conductance-1), abs(ac_g/conductance-1))
        self.measurements['diode'] = {'solved_bias_v': float(center.nodes['v(d)'][0].real),
            'current_a': current, 'temperature_k': temperature, 'ideality': 1.2, 'series_resistance_ohm': 0.,
            'fd_delta_v': delta, 'analytic_conductance_s': conductance, 'fd_conductance_s': fd,
            'ac_conductance_s': [float(ac_g.real), float(ac_g.imag)], 'max_relative_error': float(relative)}
        return float(relative), json.dumps(self.measurements['diode']), {}

    def nonconvergence(self):
        circuit = Netlist('Deliberately inconsistent ideal supply loop', ('a',), (
            Device('V1', ('a', '0'), value=1.), Device('V2', ('a', '0'), value=2.)))
        path = self.raw/'inputs'/'singular.cir'
        path.write_text(serialize(circuit), encoding='ascii')
        result = self.adapter.run(CircuitRunSpec(OPAnalysis(), path))
        self.runs.append({'name': 'singular', 'state': result.state, 'diagnostics': result.diagnostics,
                          'provenance': result.provenance, 'artifacts': result.raw_artifacts})
        log = Path(result.raw_artifacts['native.log']).read_text(encoding='utf-8', errors='replace')
        native_diagnostic = 'singular matrix' in log.lower() or 'failed to converge' in log.lower()
        valid = result.state == 'failed' and native_diagnostic and not result.vectors and not result.ports
        self.measurements['nonconvergence'] = {'state': result.state, 'native_diagnostic': native_diagnostic,
            'normalized_vector_count': len(result.vectors), 'diagnostics': result.diagnostics}
        return valid, json.dumps(self.measurements['nonconvergence'])+'; raw native output retained but never exposed as accepted numbers', {}

    @staticmethod
    def device_fixture(row):
        bias = row['bias']
        root = Path(row['model_root'])
        if row['family'] == 'VBIC':
            circuit = Netlist('R1 IHP nominal VBIC bias and AC, not RF qualification', ('c', 'b'), (
                Device('VC', ('c', '0'), dc=bias['vce_v'], ac=(0., 0.)),
                Device('VB', ('b', '0'), dc=bias['vbe_v'], ac=(1., 0.)),
                Device('XQ', ('c', 'b', '0', '0'), model=row['device'], parameters=(('Nx', bias['nx']),))),
                libraries=((str(root/'cornerHBT.lib'), row['corner']),))
            return circuit, (root/'cornerHBT.lib',), (), 'i(vc)'
        corner_file = 'cornerMOSlv.lib' if '_lv_' in row['device'] else 'cornerMOShv.lib'
        modules = tuple(NGSPICE.parent.parent/'lib/ngspice'/name for name in ('psp103.osdi', 'psp103_nqs.osdi'))
        circuit = Netlist('R1 IHP nominal PSP NQS bias and AC, not RF qualification', ('d', 'g'), (
            Device('VD', ('d', '0'), dc=bias['vds_v'], ac=(0., 0.)),
            Device('VG', ('g', '0'), dc=bias['vgs_v'], ac=(1., 0.)),
            Device('X1', ('d', 'g', '0', '0'), model=row['device'], parameters=(
                ('w', bias['width_m']), ('l', bias['length_m']), ('ng', bias['gates']), ('rfmode', bias['rfmode'])))),
            libraries=((str(root/corner_file), row['corner']),))
        return circuit, (root/corner_file, *modules), modules, 'i(vd)'

    def models(self):
        admission = json.loads(PDK.read_text(encoding='utf-8'))
        rows, accepted = [], True
        for row in admission['verified_devices']:
            circuit, files, modules, current_name = self.device_fixture(row)
            kwargs = dict(model_manifest=files, osdi_files=modules, corner=row['corner'],
                          temperature_k=row['bias']['temperature_c']+273.15)
            # R0 used ngspice's default reltol=1e-3. Replay that exact baseline
            # before recording a separate tighter solve; do not compare mixed tolerances.
            op = self.solve(row['device']+'-bias', circuit, OPAnalysis(), required_outputs=(current_name,),
                            options={'reltol': 1e-3}, **kwargs)
            refined = self.solve(row['device']+'-bias-refined', circuit, OPAnalysis(),
                                 required_outputs=(current_name,), options={'reltol': 1e-8}, **kwargs)
            ac = self.solve(row['device']+'-ac', circuit, ACAnalysis(1e3, 1e6, 3), required_outputs=(current_name,), **kwargs)
            current = float(op.nodes[current_name][0].real)
            reference = row['measured_voltage_source_current_a']
            delta = abs(current/reference-1)
            nonzero_ac = bool(np.any(abs(ac.nodes[current_name]) > 0))
            item = {'device': row['device'], 'r0_status': row['status'], 'status': 'verified-bias-only',
                'scope': row['scope'], 'corner': row['corner'], 'terminal_order': row['terminal_order'],
                'bias_current_a': current, 'r0_bias_current_a': reference, 'bias_relative_difference': delta,
                'baseline_reltol': 1e-3, 'refined_reltol': 1e-8,
                'refined_bias_current_a': float(refined.nodes[current_name][0].real),
                'bias_refinement_relative_change': abs(float(refined.nodes[current_name][0].real)/current-1),
                'native_bias_state': op.state, 'native_ac_state': ac.state,
                'ac_rows': len(ac.nodes[current_name]), 'nonzero_complex_ac': nonzero_ac,
                'rf_qualification': False}
            rows.append(item)
            accepted &= bias_fixture_matches(row, current, ac.nodes[current_name])
        # The generic BSIM example remains outside IHP process admission.
        root = NGSPICE.parent.parent
        card = root/'examples/osdi/bsimbulk/Modelcards/model.l'
        module = root/'lib/ngspice/BSIMBULK107.osdi'
        circuit = Netlist('Generic BSIM BULK107 plumbing, not IHP', ('d', 'g'), (
            Device('VD', ('d', '0'), dc=.5, ac=(0., 0.)),
            Device('VG', ('g', '0'), dc=1., ac=(1., 0.), pulse=(1., 1.01, 1e-9, 1e-10, 1e-10, 2e-9, 5e-9)),
            Device('N1', ('d', 'g', '0', '0'), model='BSIMBULK_osdi_N', parameters=(('w', 5e-7), ('l', 9e-8)))),
            includes=(str(card),))
        generic = []
        for name, analysis in [('op', OPAnalysis()), ('ac', ACAnalysis(1e3, 1e6, 3)),
                               ('transient', TransientAnalysis(1e-10, 5e-9, 1e-10))]:
            result = self.solve('generic-bsim-'+name, circuit, analysis,
                                model_manifest=(card, module), osdi_files=(module,))
            generic.append({'analysis': name, 'state': result.state})
        hicum = next(row for row in admission['generic_examples'] if row['family'] == 'HICUM L0')
        excluded = hicum_remains_excluded(hicum)
        rows.append({'device': hicum['device'], 'status': 'experimental', 'excluded': True,
                     'reason': hicum['scope'], 'ignored_parameters': hicum['ignored_parameters'], 'native_runs': 0})
        self.measurements['models'] = {'ihp_and_excluded': rows, 'generic_bsim': generic,
            'generic_bsim_status': 'verified-bias-only; additional AC/transient plumbing remains experimental outside IHP'}
        return bool(accepted and excluded), json.dumps(self.measurements['models']), {}


def run(out):
    started = time.perf_counter()
    raw = REPO/'tmp/harp/handover/raw'/stamp()/'R1'
    suite = R1Suite(raw)
    suite.measure('r1.netlist_roundtrip_graph_identity', 'bool', True, suite.roundtrip)
    suite.measure('r1.dc_kcl_scaled_residual', '<=', 1e-8, suite.kcl)
    suite.measure('r1.rc_pole_relative_error', '<', .005, lambda: suite.pole('rc'))
    suite.measure('r1.rlc_resonance_relative_error', '<', .005, lambda: suite.pole('rlc'))
    suite.measure('r1.ac_complex_vs_analytic', '<=', .01, suite.complex_ac)
    suite.measure('r1.transient_timestep_convergence', '>=', .9, suite.transient)
    suite.measure('r1.diode_differential_conductance', '<=', .01, suite.diode)
    suite.measure('r1.nonconvergence_reported_not_fabricated', 'bool', True, suite.nonconvergence)
    suite.measure('r1.model_status_recorded', 'bool', True, suite.models)
    required = json.loads((REPO/'docs/harp/contracts/GATE_REQUIREMENTS.json').read_text())['gates']['R1']['required_checks']
    if [row['id'] for row in suite.checks] != required:
        raise ValueError('R1 check roster changed; coordinator review required')
    # Human-readable details contain no compact model cards or secret environment.
    (raw/'measurements.json').write_text(json.dumps(suite.measurements, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    (raw/'runs.json').write_text(json.dumps(suite.runs, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    path = write('R1', suite.checks, out, started=started, env=environment(), repo=REPO)
    for row in suite.checks:
        print(f"{row['status']}: {row['id']} = {row['value']}")
    print('artifact:', path)
    print('raw:', raw)
    return path, suite


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('tmp/harp/handover/artifacts'))
    args = parser.parse_args()
    _, suite = run(args.out)
    return 0 if all(row['status'] == 'pass' for row in suite.checks) else 1


if __name__ == '__main__':
    raise SystemExit(main())
