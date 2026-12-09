"""R2 exact sampled-frequency passive HARP/ngspice AC co-simulation gates."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import time
import traceback
from types import SimpleNamespace

import numpy as np

from metaclaw_solvers.circuit_engine.gate_artifacts import check, environment, stamp, write
from .contracts import ACAnalysis, OPAnalysis, CircuitRunSpec
from .netlist import Device, Netlist, serialize
from .ngspice import NgspiceAdapter
from .network import NetworkData, read_network, write_network
from .cosim import PassiveEMBlock, ExactACRunner, EMBlockCache

REPO = Path(__file__).resolve().parents[3]


def scattering_from_y(y, zref):
    """Independent analytic fixture construction, with real unequal power refs."""
    d = np.sqrt(np.asarray(zref, dtype=np.float64))
    normalized = d[:, None]*np.asarray(y)*d[None, :]
    unit = np.eye(len(d))
    return np.linalg.solve(unit+normalized, unit-normalized)


def reference_y(network, index):
    """Wave equations, independently assembled for the comparison oracle."""
    s = network.scattering[index]
    d = np.diag(np.sqrt(network.reference_ohms))
    voltage = d@(np.eye(len(d))+s)
    current = np.linalg.solve(d, np.eye(len(d))-s)
    return np.linalg.solve(voltage.T, current.T).T


def relative_error(actual, expected):
    actual, expected = np.asarray(actual), np.asarray(expected)
    if actual.shape != expected.shape or not actual.size or not np.isfinite(actual).all() or not np.isfinite(expected).all():
        raise ValueError('finite aligned nonempty comparison arrays required')
    return float(np.max(abs(actual-expected)/np.maximum(abs(expected), 1e-30)))


def load_harp_network(artifact_root):
    """Recover accepted measured G-RF arrays; never synthesize missing S entries."""
    candidates = []
    for path in Path(artifact_root).glob('G-RF/*.json'):
        record = json.loads(path.read_text(encoding='utf-8'))
        candidates.append((record['created_at'], path, record))
    if not candidates:
        raise ValueError('accepted G-RF artifact is absent')
    _, artifact, record = max(candidates, key=lambda row: row[0])
    row = next(c for c in record['checks'] if c['id'] == 'rf.two_port_full_complex_matrix')
    if row['status'] != 'pass' or any(c['status'] != 'pass' for c in record['checks']):
        raise ValueError('newest G-RF evidence is not fully accepted')
    sources = [REPO/Path(p) for p in row['raw'] if Path(p).name == 'two-port-n40.npz']
    if len(sources) != 1:
        raise ValueError('one measured two-dipole network required')
    source = sources[0]
    with np.load(source, allow_pickle=False) as data:
        s = data['S'].copy()
        frequency = np.atleast_1d(data['frequency_hz']).astype(np.float64)
        zref = data['reference_ohms'].copy()
        positions = data['source_positions_m'].tolist()
        # Independently recover both columns from retained incident/reflected waves.
        reextracted = np.linalg.solve(data['incident_basis'].T, data['reflected_basis'].T).T
        if s.shape != (2, 2) or not np.allclose(s, reextracted, rtol=0, atol=1e-14):
            raise ValueError('measured independent excitation binding failed')
    identity = 'G-RF/two-short-edge-dipoles/n40/'+source.relative_to(REPO).as_posix()
    network = NetworkData(frequency, s[None], ('dipole_left', 'dipole_right'), zref,
        frequency_unit='GHz', reference_plane=('left numerical z-edge terminal', 'right numerical z-edge terminal'),
        provenance={'source_engine': 'harp_v1 native CPU Direct', 'analysis_mode': 'time-domain native DFT +jwt',
                    'network_identity': identity, 'geometry': {'cells_per_axis': 40, 'extent_m': .36,
                    'source_positions_m': positions, 'background': 'vacuum', 'physical_conductors': 'none'},
                    'termination': 'both numerical edge ports terminated in 50 ohm every independent run',
                    'deembedding': 'none', 'source': source.relative_to(REPO).as_posix(),
                    'source_bytes': source.stat().st_size, 'gate_artifact': artifact.relative_to(REPO).as_posix(),
                    'git_revision': record['git_sha'],
                    'scope': 'accepted numerical current-element network; not mesh-qualified physical wire feed'})
    return network, {'source': str(source.relative_to(REPO)), 'source_bytes': source.stat().st_size,
                     'artifact': str(artifact.relative_to(REPO)), 'frequency_hz': frequency.tolist(),
                     'reextraction_max_error': float(np.max(abs(s-reextracted))), 'network_identity': identity}


def terminated_fixture(*, column=0, ideal=False):
    devices = [Device('VS1', ('s1', '0'), dc=0., ac=(float(column == 0), 0.)),
               Device('VS2', ('s2', '0'), dc=0., ac=(float(column == 1), 0.)),
               Device('RS1', ('s1', 'p1'), value=50.), Device('RS2', ('s2', 'p2'), value=50.)]
    if ideal:
        devices += [Device('RB', ('p1', 'p2'), value=70.), Device('RP1', ('p1', '0'), value=1000.),
                    Device('RP2', ('p2', '0'), value=700.), Device('CP1', ('p1', '0'), value=1e-12),
                    Device('CP2', ('p2', '0'), value=2e-12)]
    return Netlist('R2 matched source and load two-port AC', ('s1', 's2', 'p1', 'p2'), tuple(devices))


def ideal_network():
    f = np.array([1e9, 1.5e9, 2e9])
    y = np.array([[[1/70+1/1000+2j*np.pi*x*1e-12, -1/70],
                   [-1/70, 1/70+1/700+2j*np.pi*x*2e-12]] for x in f], dtype=np.complex128)
    return NetworkData(f, np.stack([scattering_from_y(a, [50., 50.]) for a in y]),
                       ('left', 'right'), np.array([50., 50.]), reference_plane=('pi left terminal', 'pi right terminal'),
                       provenance={'source_engine': 'analytic R/C pi', 'analysis_mode': 'linear AC +jwt',
                                   'network_identity': 'pi-R70-R1000-R700-C1p-C2p'})


class R2Suite:
    def __init__(self, raw, artifact_root):
        self.raw = Path(raw).resolve(); self.raw.mkdir(parents=True, exist_ok=False)
        self.network, self.source_receipt = load_harp_network(artifact_root)
        self.block = PassiveEMBlock(self.network, {'dipole_left': ('p1', '0'), 'dipole_right': ('p2', '0')},
                                    geometry_identity=self.source_receipt['network_identity'])
        self.runner = ExactACRunner(self.raw/'cosim-native')
        self.adapter = NgspiceAdapter(self.raw/'reference-native')
        self.measurements = {'harp_source': self.source_receipt}
        self.checks, self.runs = [], []
        self._harp = None

    def label(self, network=None):
        n = self.network if network is None else network
        return (f"source_engine={n.provenance['source_engine']}; analysis_mode=ngspice-47 exact sampled linear AC +jwt; "
                f"network_identity={n.provenance['network_identity']}; ")

    def measure(self, identity, threshold, operation, comparator='<='):
        try:
            value, detail, kwargs = operation()
            self.checks.append(check(identity, value, comparator, threshold, detail,
                                     raw=[str(self.raw.relative_to(REPO))], **kwargs))
        except Exception as exc:
            (self.raw/(identity+'.failure.txt')).write_text(traceback.format_exc(), encoding='utf-8')
            self.checks.append(check(identity, None, comparator, threshold,
                self.label()+f'Attempt failed: {type(exc).__name__}: {exc}', raw=[str(self.raw.relative_to(REPO))]))

    def solve(self, name, circuit, blocks, frequencies, **kwargs):
        result = self.runner.run(circuit, blocks, frequencies, **kwargs)
        self.runs.append({'name': name, 'state': result.state, 'runs': result.runs, 'diagnostics': result.diagnostics})
        if result.state != 'accepted':
            raise RuntimeError(f'{name}: {result.state}: {result.diagnostics}')
        np.savez(self.raw/(name+'.npz'), frequency_hz=result.frequency_hz,
                 **result.vectors, **{'op:'+k: v for k, v in result.bias_vectors.items()})
        return result

    def reference(self, name, circuit, analysis, **kwargs):
        path = self.raw/(name+'.cir'); path.write_text(serialize(circuit), encoding='ascii')
        result = self.adapter.run(CircuitRunSpec(analysis, path, **kwargs))
        self.runs.append({'name': name, 'state': result.state, 'provenance': result.provenance,
                          'diagnostics': result.diagnostics, 'raw_artifacts': result.raw_artifacts})
        if result.state != 'accepted':
            raise RuntimeError(f'{name}: {result.state}: {result.diagnostics}')
        return result

    def roundtrip(self):
        restored = read_network(write_network(self.raw/'harp.network.json', self.network))
        error = float(np.max(abs(restored.scattering-self.network.scattering)))
        metadata = all(getattr(restored, k) == getattr(self.network, k) for k in
                       ('ports', 'frequency_unit', 'wave_convention', 'reference_plane', 'provenance'))
        metadata &= np.array_equal(restored.reference_ohms, self.network.reference_ohms)
        metadata &= np.array_equal(restored.frequency_hz, self.network.frequency_hz)
        self.measurements['roundtrip'] = {'max_complex_s_error': error, 'metadata_equal': bool(metadata)}
        return error, self.label()+json.dumps(self.measurements['roundtrip']), {'extra_conditions': [('all metadata identical', metadata)]}

    def harp_results(self):
        if self._harp is None:
            self._harp = [self.solve(f'harp-column-{c}', terminated_fixture(column=c), [self.block], self.network.frequency_hz,
                                    required_outputs=('v(p1)', 'v(p2)')) for c in range(2)]
        return self._harp

    def permutation(self):
        n = self.network.permuted([1, 0])
        block = PassiveEMBlock(n, dict(self.block.port_to_nodes), geometry_identity=self.block.geometry_identity)
        errors = []
        for c, original in enumerate(self.harp_results()):
            permuted = self.solve(f'permuted-{c}', terminated_fixture(column=c), [block], n.frequency_hz)
            errors += [relative_error(permuted.vectors[k], original.vectors[k]) for k in ('v(p1)', 'v(p2)')]
        # The accepted symmetric dipoles cannot detect a swapped map; an asymmetric
        # unequal-reference pi fixture supplies that separate negative control.
        asym = ideal_network()
        asym = replace(asym, reference_ohms=np.array([37., 83.]),
                       scattering=np.stack([scattering_from_y(reference_y(asym, i), [37., 83.]) for i in range(3)]))
        good = PassiveEMBlock(asym, {'left': ('p1', '0'), 'right': ('p2', '0')}, geometry_identity='asymmetric-pi')
        bad = PassiveEMBlock(asym, {'left': ('p2', '0'), 'right': ('p1', '0')}, geometry_identity='asymmetric-pi')
        a = self.solve('asymmetric-map-good', terminated_fixture(), [good], asym.frequency_hz)
        b = self.solve('asymmetric-map-wrong', terminated_fixture(), [bad], asym.frequency_hz)
        mutation = relative_error(a.vectors['v(p1)'], b.vectors['v(p1)'])
        self.measurements['permutation'] = {'max_relative_error': max(errors), 'wrong_mapping_mutation_relative_error': mutation}
        return max(errors), self.label()+json.dumps(self.measurements['permutation']), {
            'extra_conditions': [('wrong-map asymmetric negative control detected', mutation > 1e-3)]}

    def rejections(self):
        reasons = []
        active = self.network.scattering.copy(); active[0] = np.eye(2)*(1+2e-9)
        nonreciprocal = np.array([[[.1, .2], [.1, .1]]], dtype=np.complex128)
        for s in (active, nonreciprocal):
            try:
                PassiveEMBlock(replace(self.network, scattering=s), dict(self.block.port_to_nodes),
                               geometry_identity='invalid-control')
            except ValueError as exc:
                reasons.append(str(exc))
        self.measurements['rejections'] = {'refusals': reasons, 'native_launches': 0}
        return len(reasons) == 2, self.label()+json.dumps(self.measurements['rejections']), {}

    @staticmethod
    def circuit_s(results):
        v = np.stack([np.stack([r.vectors['v(p1)'], r.vectors['v(p2)']], axis=-1) for r in results], axis=-1)
        source = np.eye(2)[None]
        current = (source-v)/50.
        a, b = (v+50*current)/(2*np.sqrt(50.)), (v-50*current)/(2*np.sqrt(50.))
        return np.linalg.solve(a.swapaxes(-1, -2), b.swapaxes(-1, -2)).swapaxes(-1, -2)

    def equivalence(self):
        n = ideal_network()
        block = PassiveEMBlock(n, {'left': ('p1', '0'), 'right': ('p2', '0')}, geometry_identity='analytic-pi')
        network = [self.solve(f'pi-network-{c}', terminated_fixture(column=c), [block], n.frequency_hz) for c in range(2)]
        elements = [self.solve(f'pi-elements-{c}', terminated_fixture(column=c, ideal=True), [], n.frequency_hz) for c in range(2)]
        sn, se = self.circuit_s(network), self.circuit_s(elements)
        error = float(np.max(abs(sn-se)))
        np.savez(self.raw/'pi-comparison.npz', frequency_hz=n.frequency_hz, network_s=sn, circuit_element_s=se, analytic_s=n.scattering)
        self.measurements['ideal'] = {'max_complex_s_error': error, 'vs_analytic': float(np.max(abs(sn-n.scattering))),
                                      'frequency_hz': n.frequency_hz.tolist()}
        return error, self.label(n)+json.dumps(self.measurements['ideal']), {}

    def harp_ac(self):
        results = self.harp_results(); actual = self.circuit_s(results)
        error = float(np.max(abs(actual-self.network.scattering)))
        transfer = results[0].vectors['v(p2)']
        expected = self.network.scattering[:, 1, 0]/2
        transfer_error = float(np.max(abs(transfer-expected)))
        np.savez(self.raw/'harp-comparison.npz', frequency_hz=self.network.frequency_hz,
                 circuit_s=actual, extracted_s=self.network.scattering, circuit_transfer=transfer, algebra_transfer=expected)
        self.measurements['harp_ac'] = {'max_complex_s_error': error, 'max_absolute_transfer_error': transfer_error,
                                      'max_relative_transfer_error': relative_error(transfer, expected),
                                      'sigma_max': float(np.linalg.svd(self.network.scattering, compute_uv=False).max()),
                                      'reciprocity_error': float(np.max(abs(self.network.scattering-self.network.scattering.swapaxes(-1, -2))))}
        return max(error, transfer_error), self.label()+json.dumps(self.measurements['harp_ac']), {}

    def amplifier_fixture(self, bias=.85):
        row = next(r for r in json.loads((REPO/'docs/harp/PDK_ADMISSION.json').read_text())['verified_devices'] if r['device'] == 'npn13G2')
        model = Path(row['model_root'])/'cornerHBT.lib'
        circuit = Netlist('R2 IHP verified-bias-only 1GHz small-signal plumbing',
            ('s', 'inp', 'b', 'c', 'bc', 'cc', 'p1', 'p2'), (
                Device('VS', ('s', '0'), dc=0., ac=(1., 0.)), Device('RS', ('s', 'inp'), value=50.),
                Device('CIN', ('inp', 'b'), value=1e-9), Device('COUT', ('c', 'p1'), value=1e-9),
                Device('VB', ('bc', '0'), dc=bias, ac=(0., 0.)), Device('VC', ('cc', '0'), dc=1.5, ac=(0., 0.)),
                Device('LB', ('bc', 'b'), value=1e-3), Device('LC', ('cc', 'c'), value=1e-3),
                Device('RL', ('p2', '0'), value=50.),
                Device('XQ', ('c', 'b', '0', '0'), model='npn13G2', parameters=(('Nx', 10.),))),
            libraries=((str(model), row['corner']),))
        return circuit, model, row

    def device_y(self, model, row, bias):
        f = self.network.frequency_hz
        columns, currents = [], []
        for column in range(2):
            circuit = Netlist('R2 independent ngspice clamped device Y, bias-only model', ('b', 'c'), (
                Device('VB', ('b', '0'), dc=bias, ac=(float(column == 0), 0.)),
                Device('VC', ('c', '0'), dc=1.5, ac=(float(column == 1), 0.)),
                Device('XQ', ('c', 'b', '0', '0'), model='npn13G2', parameters=(('Nx', 10.),))),
                libraries=((str(model), row['corner']),))
            result = self.reference(f'device-y-{bias}-{column}', circuit,
                ACAnalysis(float(f[0]), float(f[0]), 1, 'lin'), model_manifest=(model,),
                options={'reltol': 1e-8}, required_outputs=('i(vb)', 'i(vc)'))
            columns.append(-np.stack([result.vectors['i(vb)'], result.vectors['i(vc)']], axis=-1))
            op = self.reference(f'device-bias-{bias}-{column}', circuit, OPAnalysis(),
                                model_manifest=(model,), options={'reltol': 1e-8})
            currents.append(float(op.vectors['i(vc)'][0].real))
        return np.stack(columns, axis=-1), currents[0]

    def amplifier(self):
        circuit, model, row = self.amplifier_fixture()
        actual = self.solve('amplifier-harp', circuit, [self.block], self.network.frequency_hz,
                            model_manifest=(model,), options={'reltol': 1e-8},
                            required_outputs=('v(p2)', 'i(vc)', 'v(b)', 'v(c)'))
        device_y, bias_ref = self.device_y(model, row, .85)
        references = []
        for i, f in enumerate(self.network.frequency_hz):
            # Nodes b,c,p1,p2; eliminate the input series source R/C independently.
            w = 2*np.pi*f; matrix = np.zeros((4, 4), dtype=np.complex128)
            matrix[:2, :2] = device_y[i]
            source_y = 1/(50+1/(1j*w*1e-9))
            matrix[0, 0] += source_y+1/(1j*w*1e-3)
            matrix[1, 1] += 1/(1j*w*1e-3)
            output_y = 1j*w*1e-9
            matrix[1, 1] += output_y; matrix[2, 2] += output_y
            matrix[1, 2] -= output_y; matrix[2, 1] -= output_y
            matrix[2:, 2:] += reference_y(self.network, i)
            matrix[3, 3] += 1/50
            references.append(np.linalg.solve(matrix, [source_y, 0., 0., 0.]))
        references = np.asarray(references)
        gain = actual.vectors['v(p2)']; gain_ref = references[:, 3]
        bias = float(actual.bias_vectors['i(vc)'][0].real)
        gain_error = relative_error(gain, gain_ref); bias_error = abs(bias/bias_ref-1)
        changed, _, _ = self.amplifier_fixture(.83)
        second = self.solve('amplifier-bias-change', changed, [self.block], self.network.frequency_hz,
                            model_manifest=(model,), options={'reltol': 1e-8})
        np.savez(self.raw/'amplifier-comparison.npz', frequency_hz=self.network.frequency_hz,
                 gain=gain, independent_gain=gain_ref, device_y=device_y, nodal_reference=references,
                 bias_current_a=bias, independent_bias_current_a=bias_ref,
                 changed_bias_gain=second.vectors['v(p2)'], changed_bias_current_a=second.bias_vectors['i(vc)'])
        self.measurements['amplifier'] = {'device': 'IHP npn13G2', 'model_status': 'verified-bias-only',
            'frequency_hz': self.network.frequency_hz.tolist(), 'bias_vbe_v': .85, 'bias_vce_v': 1.5,
            'collector_supply_current_a': bias, 'independent_current_a': bias_ref,
            'bias_relative_error': bias_error, 'gain_relative_error': gain_error,
            'gain': [[float(x.real), float(x.imag)] for x in gain],
            'independent_gain': [[float(x.real), float(x.imag)] for x in gain_ref],
            'changed_vbe_v': .83, 'changed_collector_supply_current_a': float(second.bias_vectors['i(vc)'][0].real),
            'rf_qualification': False}
        return max(gain_error, bias_error), self.label()+json.dumps(self.measurements['amplifier']), {}

    def cache(self):
        # An exact-key response store: bias is absent, geometry is mandatory.
        store = EMBlockCache()
        store.put(self.block)
        same = PassiveEMBlock(self.network, dict(self.block.port_to_nodes), geometry_identity=self.block.geometry_identity)
        changed = PassiveEMBlock(self.network, dict(self.block.port_to_nodes), geometry_identity=self.block.geometry_identity+'/moved-edge')
        reused = store.get(same.identity) is self.block
        try:
            store.get(changed.identity)
        except KeyError:
            invalidated = True
        else:
            invalidated = False
        actual_bias_change = 'amplifier' in self.measurements and (
            self.measurements['amplifier']['collector_supply_current_a'] != self.measurements['amplifier']['changed_collector_supply_current_a'])
        self.measurements['cache'] = {'bias_only_reuses_same_em_object': reused,
            'changed_geometry_cache_miss': invalidated, 'actual_native_bias_change': actual_bias_change,
            'maxwell_reruns': 0, 'geometry_change_behavior': 'cache miss; new extraction required before circuit use'}
        return bool(reused and invalidated and actual_bias_change), self.label()+json.dumps(self.measurements['cache']), {}


def run(out):
    started = time.perf_counter()
    raw = REPO/'tmp/harp/handover/raw'/stamp()/'R2'
    required = json.loads((REPO/'docs/harp/contracts/GATE_REQUIREMENTS.json').read_text())['gates']['R2']['required_checks']
    try:
        suite = R2Suite(raw, REPO/'tmp/harp/handover/artifacts')
    except Exception as exc:
        raw.mkdir(parents=True, exist_ok=True)
        (raw/'source-admission.failure.txt').write_text(traceback.format_exc(), encoding='utf-8')
        specifications = [('<=', 1e-12), ('<=', 1e-12), ('bool', True), ('<=', .01),
                          ('<=', .01), ('<=', .01), ('bool', True)]
        reason = ('source_engine=harp_v1; analysis_mode=not_run; network_identity=unavailable; '
                  f'source admission failed: {type(exc).__name__}: {exc}')
        suite = SimpleNamespace(checks=[check(k, None, c, t, reason, raw=[str(raw.relative_to(REPO))])
            for k, (c, t) in zip(required, specifications)], measurements={'source_admission_failure': reason}, runs=[])
    else:
        suite.measure('r2.network_file_roundtrip', 1e-12, suite.roundtrip)
        suite.measure('r2.port_to_net_mapping_permutation_invariant', 1e-12, suite.permutation)
        suite.measure('r2.import_rejects_nonpassive', True, suite.rejections, 'bool')
        suite.measure('r2.ideal_vs_network_equivalence', .01, suite.equivalence)
        suite.measure('r2.harp_two_port_in_circuit_ac', .01, suite.harp_ac)
        suite.measure('r2.amplifier_with_em_passive', .01, suite.amplifier)
        suite.measure('r2.bias_change_reuses_em_geometry_change_invalidates', True, suite.cache, 'bool')
    if [c['id'] for c in suite.checks] != required:
        raise ValueError('R2 check roster changed')
    (raw/'measurements.json').write_text(json.dumps(suite.measurements, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    (raw/'runs.json').write_text(json.dumps(suite.runs, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    path = write('R2', suite.checks, out, started=started, env=environment(), repo=REPO)
    for c in suite.checks:
        print(f"{c['status']}: {c['id']} = {c['value']}", flush=True)
    print('artifact:', path, flush=True); print('raw:', raw, flush=True)
    return path, suite


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=Path('tmp/harp/handover/artifacts'))
    args = parser.parse_args()
    _, suite = run(args.out)
    return 0 if all(c['status'] == 'pass' for c in suite.checks) else 1


if __name__ == '__main__':
    raise SystemExit(main())
