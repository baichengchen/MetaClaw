"""R6 physical-fixture preparation and fail-closed evidence evaluation.

The default invocation freezes design entry and records missing dependencies;
it never launches a final R6 experiment. ``--cost-probe`` runs a small native
HARP CPU diagnostic separately. An optional ``--evidence`` JSON receipt must
bind retained TARGET_MANIFEST.json / PHYSICAL_LAYOUT.json files and retain the
numerical inputs below. Use target_manifest_path/layout_path with exact inline
snapshots, or target_manifest/layout as paths. Evidence evaluation never freezes
a new target. ``--formal`` alone permits the formal artifact destination after
all prerequisites and physical layout admission pass.
No cost-probe output is accepted as convergence or physical RFIC evidence.
"""
from __future__ import annotations

import argparse
from datetime import datetime
import json
from pathlib import Path
import re
import subprocess
import sys
import time
import traceback

import numpy as np

from metaclaw_solvers.circuit_engine.gate_artifacts import check, environment, stamp, write
from .analytic import kcl_scaled_residual, two_port_scattering
from .cosim import PassiveEMBlock
from .gates_r2 import relative_error
from .network import read_network
from .netlist import graph_identity, parse
from . import rfic_fixture_r6 as fixture

REPO = Path(__file__).resolve().parents[3]
CHECK_IDS = (
    'r6.target_frozen', 'r6.admitted_rf_device_model', 'r6.physical_layout_sealed',
    'r6.net_to_em_mapping', 'r6.passive_em_convergence', 'r6.independent_em_reference',
    'r6.circuit_only_baseline', 'r6.cosim_gain_match_stability', 'r6.field_validity',
    'r6.exports_and_crosslinks_complete')
SPECIFICATIONS = (('bool', True), ('bool', True), ('bool', True), ('<=', 1e-12),
                  ('<=', .01), ('<=', .02), ('<=', .01), ('<=', .01), ('<=', .01), ('bool', True))
UNITS = ('boolean', 'boolean', 'boolean', 'relative', 'dimensionless', 'dimensionless',
         'dimensionless', 'relative', 'relative', 'boolean')


class DependencyMissing(RuntimeError):
    """A named missing admission or unexecuted measurement, not a measured miss."""


def save(path, value):
    path = Path(path)
    path.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    return path


def requirements():
    record = json.loads((REPO/'docs/harp/contracts/GATE_REQUIREMENTS.json').read_text(encoding='utf-8'))
    r6 = record['gates']['R6']
    if tuple(r6['required_checks']) != CHECK_IDS or set(r6['thresholds']) != set(CHECK_IDS):
        raise ValueError('Coordinator R6 check roster changed; explicit implementation review required')
    return r6


def derived_status(raw):
    """Use the coordinator's existing derivation, including accepted reviews."""
    command = [sys.executable, str(REPO/'scripts/harp_handover_status.py')]
    result = subprocess.run(command, cwd=REPO, capture_output=True, text=True, timeout=60)
    (raw/'status.stderr.txt').write_text(result.stderr, encoding='utf-8')
    if result.returncode:
        raise DependencyMissing(f'COORDINATOR_STATUS_UNAVAILABLE: exit {result.returncode}')
    status = json.loads(result.stdout)
    save(raw/'derived-status.json', status)
    return status


def require_xcheck(status):
    row = status.get('gates', {}).get('G-XCHECK', {})
    if (row.get('status') != 'pass' or not row.get('checks') or
            any(c.get('status') != 'pass' for c in row['checks'].values()) or
            not row.get('reviews') or any(r.get('verdict') != 'accepted' for r in row['reviews'])):
        raise DependencyMissing('G-XCHECK_ACCEPTED_ARTIFACT_REQUIRED: '+str(row.get('status', 'absent')))
    return row


def require_r2(status):
    row = status.get('gates', {}).get('R2', {})
    if (row.get('status') != 'pass' or not row.get('checks') or
            any(c.get('status') != 'pass' for c in row['checks'].values()) or
            not row.get('reviews') or any(r.get('verdict') != 'accepted' for r in row['reviews'])):
        raise DependencyMissing('R2_PASS_REQUIRED: '+str(row.get('status', 'absent')))
    return row


def raw_file(path):
    path = (REPO/Path(path)).resolve()
    if not path.is_relative_to((REPO/'tmp/harp/handover/raw').resolve()) or not path.is_file():
        raise ValueError('R6 numerical evidence must be an existing file under tmp/harp/handover/raw')
    return path


def retained_fixture(raw, proposal):
    """Copy the retained bytes, compare snapshots exactly, never regenerate."""
    if proposal.get('schema') != 'metaclaw.r6-evidence/1':
        raise ValueError('Expected frozen evidence schema metaclaw.r6-evidence/1')
    snapshots, binding = {}, {'regenerated': False}
    for key, filename in (('target_manifest', 'TARGET_MANIFEST.json'), ('layout', 'PHYSICAL_LAYOUT.json')):
        snapshot = proposal.get(key)
        if snapshot is not None and not isinstance(snapshot, (dict, str)):
            raise ValueError(f'Invalid frozen {key} snapshot or path')
        source = proposal.get(key+'_path', snapshot if isinstance(snapshot, str) else None)
        if not isinstance(source, str) or not source:
            raise DependencyMissing(f'R6_RETAINED_FREEZE_REQUIRED: retained {filename} path missing')
        path = raw_file(source)
        if path.name != filename:
            raise ValueError(f'Expected retained frozen {filename}')
        content = path.read_bytes()
        value = json.loads(content.decode('utf-8'))
        if not isinstance(value, dict) or (isinstance(snapshot, dict) and snapshot != value):
            raise ValueError(f'Exact frozen {key} snapshot differs from retained file')
        if isinstance(snapshot, str) and raw_file(snapshot) != path:
            raise ValueError(f'Conflicting frozen {key} paths')
        snapshots[key] = value
        binding[key] = dict(path=str(path), bytes=len(content), snapshot=value)
        (raw/filename).write_bytes(content)
    if snapshots['layout'].get('target') != snapshots['target_manifest']:
        raise ValueError('Retained frozen layout target differs from target manifest')
    normalized = dict(proposal, **snapshots)
    return snapshots['target_manifest'], snapshots['layout'], normalized, binding


def boundary_mapping(layout):
    """Physical metadata only; the fixture's synthetic permutation is not used."""
    if not fixture.validate_layout(layout)['passed']:
        raise ValueError('Physical layout boundary subset invalid')
    ports = layout['ports']
    labels = [p['id'] for p in ports]
    pairs = [[p['positive_net'], p['negative_net']] for p in ports]
    if (not labels or len(set(labels)) != len(labels) or len({tuple(p) for p in pairs}) != len(pairs)
            or any(p == n for p, n in pairs)):
        raise ValueError('Physical boundary must map bijectively to distinct circuit node pairs')
    planes = [p for p in layout['target']['reference_planes'] if p['id'] in labels]
    if [p['id'] for p in planes] != labels or any(p['deembed_m'] != 0. for p in planes):
        raise ValueError('Complete ordered frozen EM reference planes required')
    if layout.get('fixture_id') == fixture.ONCHIP_FIXTURE_ID:
        physical_planes = [dict(id=p['id'], plane=f"{b['id']} physical aperture {p['sheet_bounds_um']} um",
                                deembed_m=0.) for b in layout['blocks'].values() for p in b['ports']]
        if planes != physical_planes:
            raise ValueError('Frozen EM reference planes differ from on-chip physical apertures')
        links = [dict(port=p['id'], block=p['block_id'], positive=p['conductor_positive'],
                      negative=p['conductor_negative']) for p in ports]
    else:
        if (labels != ['CU_IN', 'ANT_PORT'] or pairs != [['die_out', '0'], ['ant_port', '0']] or
                any(p['zref_ohm'] != 50. or p['conductor_positive'] != 'route.cu_signal' or
                    p['conductor_negative'] != 'route.cu_return' for p in ports)):
            raise ValueError('Exact frozen crossing nets, conductors, reference and Zref required')
        links = {r['id']: {p['name']: p['net_id'] for p in r['pins']} for r in layout['parts']}
    return dict(ports=labels, port_to_nodes=dict(zip(labels, pairs)),
                zref_ohm=[p['zref_ohm'] for p in ports], reference_planes=planes, pin_links=links)


def independent_metrics(left, right, exceptions):
    """Exceptions cover one (frequency, outgoing port, incoming port) sample.

    Each row states frequency_hz, out_port, in_port, magnitude=|S_reference|,
    and threshold. The near-zero threshold cannot exceed the ordinary absolute
    complex-S budget (0.02). No interpolation or whole-frequency masking.
    """
    full = compare_networks(left, right)
    if not isinstance(exceptions, list):
        raise ValueError('near-zero exceptions must be an explicit list')
    delta = abs(left.scattering-right.scattering)
    included = np.ones(delta.shape, dtype=bool)
    reported = []
    for row in exceptions:
        if not isinstance(row, dict):
            raise ValueError('near-zero exception must be a sample record')
        if any(type(row.get(k)) not in (int, float) or not np.isfinite(row[k])
               for k in ('frequency_hz', 'magnitude', 'threshold')):
            raise ValueError('near-zero frequency, magnitude and threshold must be finite real numbers')
        indices = np.flatnonzero(right.frequency_hz == row['frequency_hz'])
        if (len(indices) != 1 or row.get('out_port') not in right.ports or
                row.get('in_port') not in right.ports):
            raise ValueError('near-zero exception must name an exact locked frequency and port pair')
        index = (int(indices[0]), right.ports.index(row['out_port']), right.ports.index(row['in_port']))
        magnitude = float(abs(right.scattering[index]))
        if (not included[index] or not 0 < row['threshold'] <= SPECIFICATIONS[5][1] or
                not 0 <= row['magnitude'] <= row['threshold'] or magnitude > row['threshold'] or
                not np.isclose(row['magnitude'], magnitude, rtol=1e-12, atol=0.)):
            raise ValueError('near-zero exception is duplicated, outside the zero threshold, or misstates |S_reference|')
        included[index] = False
        reported.append(dict(row, magnitude=magnitude, harp_magnitude=float(abs(left.scattering[index])),
                             complex_s_delta=float(delta[index])))
    if not included.any():
        raise ValueError('near-zero exceptions cannot remove the entire comparison')
    return dict(max_complex_s_delta=float(delta[included].max()), full_max_complex_s_delta=full,
                near_zero_exceptions=reported, compared_samples=int(included.sum()),
                total_samples=int(delta.size))


def admitted_device(pdk, target):
    """Admit exact sampled RF scope, retaining design-entry sw_nqs separately.

    Only coordinator-applied ``rf_admissions`` records can admit a device.
    This returns eligibility, not proof that a later run used compatibility
    copies: ``native_receipts(..., rf_admission=record)`` binds that evidence.
    """
    requested = target['device']
    reasons = []
    records = pdk.get('rf_admissions', [])
    if not isinstance(records, list) or any(not isinstance(row, dict) for row in records):
        raise DependencyMissing('RF_DEVICE_ADMISSION_REQUIRED: RF_ADMISSION_RECORD_INVALID: rf_admissions must be a list of objects')
    for row in records:
        if row.get('device') != requested['model'] or row.get('rf_admitted') is not True:
            continue
        try:
            bias = target['bias']
            tests = {
                'FREQUENCY': bool(target['frequencies_hz']) and all(
                    type(f) in (int, float) and np.isfinite(f) and f in row['frequencies_hz']
                    for f in target['frequencies_hz']),
                'VBE': bias.get('vbe_v') in row['vbe_v'],
                'VCE': bias.get('vce_v') == row['vce_v'],
                'NX': bias.get('Nx') == requested.get('Nx') == row['nx'] and requested.get('Ny', 1) == 1,
                'TEMPERATURE': target['temperature_c'] == requested.get('temperature_c') == row['temperature_c'],
                'CORNER': target['corner'] == requested.get('corner') == row['corner'],
                'REFERENCE_NODES': bias.get('emitter_v') == bias.get('substrate_v') == 0. and
                    row['reference_nodes'] == {'emitter': 'ground', 'substrate': 'ground'},
                'BIAS_METADATA': all(bias.get(k) == v for k, v in requested['bias'].items()) and
                    set(bias) == {'vbe_v', 'vce_v', 'emitter_v', 'substrate_v', 'Nx', 'sw_nqs'},
                'IMPEDANCE': target['source_impedance_ohm'] == target['output_termination_ohm'] == row['source_impedance_ohm'],
                'ANALYSIS': target['harmonic_count'] == 0,
            }
            revision = requested.get('pdk_revision', '')
            binding = row['target_model_binding']
            tests['MODEL_SOURCE'] = (requested.get('pdk_id') == 'IHP-SG13G2' and
                isinstance(revision, str) and len(revision) >= 7 and row['pdk']['git_revision'].startswith(revision) and
                Path(requested['model_library']).resolve() == Path(binding['target_library']).resolve() and
                requested.get('model_library_bytes') == binding['target_library_bytes'] and
                binding.get('original_library_equal') is True and binding.get('original_card_equal') is True)
            compatibility = row['compatibility']
            tests['COMPATIBILITY'] = (row.get('amendment') == 'R6-A1' and
                compatibility.get('overrides_both_dialects') == {'xrbi': .9, 'xrci': .245, 'xrbp': .245} and
                type(compatibility.get('ngspice_sw_nqs')) is int and compatibility['ngspice_sw_nqs'] == 1 and
                compatibility.get('matched_td_s') == 2.8e-13 and compatibility.get('self_heating') is True and
                type(bias.get('sw_nqs')) is int and bias['sw_nqs'] == requested.get('sw_nqs') and bias['sw_nqs'] in (0, 1))
            tests['EVIDENCE'] = bool(row.get('evidence')) and all((REPO/p).exists() for p in row['evidence'])
        except (AttributeError, KeyError, TypeError, ValueError, OSError) as exc:
            reasons.append('RF_ADMISSION_RECORD_INVALID: '+str(exc))
            continue
        missed = ['RF_SCOPE_'+name for name, passed in tests.items() if not passed]
        if not missed:
            return row
        reasons.extend(missed)
    raise DependencyMissing('RF_DEVICE_ADMISSION_REQUIRED: '+('; '.join(dict.fromkeys(reasons)) or
                            'RF_ADMITTED_ENTRY_REQUIRED in rf_admissions'))


def compatibility_binding(admission, target):
    """Explicit operational override; never rewrite the frozen design target."""
    return dict(amendment=admission['amendment'], design_entry_sw_nqs=target['device']['sw_nqs'],
                **{k: admission['compatibility'][k] for k in ('overrides_both_dialects',
                    'ngspice_sw_nqs', 'matched_td_s', 'self_heating')})


def clamped_device_bias(topology, device):
    """Read the fixture's explicit DC voltage clamps through ideal chokes.

    Resistive/feedback bias networks need fresh admission and solved-OP binding;
    they cannot be inferred from this voltage-clamped admission.
    """
    edges = {}
    for part in topology.devices:
        if part.name[0].upper() not in ('V', 'L'):
            continue
        if part.pulse is not None:
            raise DependencyMissing('R6_RUN_BIAS_REQUIRED: time-varying bias is outside small-signal admission')
        voltage = 0. if part.name[0].upper() == 'L' else (part.dc if part.dc is not None else part.value or 0.)
        p, n = part.pins
        edges.setdefault(n, []).append((p, voltage))
        edges.setdefault(p, []).append((n, -voltage))
    values, pending = {'0': 0.}, ['0']
    while pending:
        node = pending.pop()
        for other, delta in edges.get(node, []):
            value = values[node]+delta
            if other not in values:
                values[other] = value
                pending.append(other)
            elif not np.isclose(values[other], value, rtol=0., atol=1e-12):
                raise DependencyMissing('R6_RUN_BIAS_REQUIRED: conflicting DC voltage clamps')
    if len(device.pins) != 4 or any(pin not in values for pin in device.pins):
        raise DependencyMissing('R6_RUN_BIAS_REQUIRED: actual device terminals must have explicit voltage-clamped bias')
    c, b, e, substrate = (values[pin] for pin in device.pins)
    return dict(vce_v=c-e, vbe_v=b-e, emitter_v=e, substrate_v=substrate)


def native_rf_analysis(deck, engine):
    """Read the actual OP/linear AC command; never interpolate admission scope."""
    prefix = '' if engine == 'ngspice-47' else r'\.'
    commands = re.findall(r'(?im)^'+prefix+r'(op|ac|tran|dc|noise|hb)\b([^\r\n]*)$', deck)
    if len(commands) != 1:
        raise DependencyMissing('R6_RUN_ANALYSIS_REQUIRED: exactly one OP or linear AC analysis')
    kind, arguments = commands[0]
    if kind.lower() == 'op' and not arguments.strip():
        return dict(kind='op')
    words = arguments.split()
    if kind.lower() != 'ac' or len(words) != 4 or words[0].lower() != 'lin':
        raise DependencyMissing('R6_RUN_ANALYSIS_REQUIRED: only OP and exact linear AC samples are admitted')
    try:
        count, start, stop = int(words[1]), float(words[2]), float(words[3])
        if not 1 <= count <= 10000 or not np.isfinite([start, stop]).all() or stop < start or start <= 0:
            raise ValueError('invalid AC grid')
    except ValueError as exc:
        raise DependencyMissing('R6_RUN_ANALYSIS_REQUIRED: invalid AC grid') from exc
    return dict(kind='ac', frequencies_hz=np.linspace(start, stop, count).tolist())


def finite_array(value, name, *, shape=None):
    a = np.asarray(value)
    if not a.size or not np.isfinite(a).all() or (shape is not None and a.shape != shape):
        raise ValueError(f'{name}: finite nonempty aligned array required')
    return a


def compare_networks(left, right):
    """No interpolation, implicit reordering, renormalization or deembedding."""
    for key in ('ports', 'reference_plane', 'wave_convention'):
        if getattr(left, key) != getattr(right, key):
            raise ValueError(f'network {key} mismatch')
    for key in ('frequency_hz', 'reference_ohms'):
        if not np.array_equal(getattr(left, key), getattr(right, key)):
            raise ValueError(f'network {key} mismatch')
    return float(np.max(abs(left.scattering-right.scattering)))


def convergence_metrics(networks, cells):
    if len(networks) < 3 or len(cells) != len(networks):
        raise ValueError('At least three complete cold mesh levels required')
    if any(type(n) is not int or n <= 0 for n in cells) or np.any(np.diff(cells) <= 0):
        raise ValueError('Strictly increasing positive mesh cell counts required')
    changes = [compare_networks(a, b) for a, b in zip(networks, networks[1:])]
    return {'finest_max_complex_s_change': changes[-1], 'all_changes': changes, 'cells': cells}


def baseline_metrics(arrays, nodes, branch_nodes, zref):
    """Reuse R1 KCL and full independent-column circuit S extraction."""
    currents = finite_array(arrays['dc_branch_current_a'], 'DC currents', shape=(len(branch_nodes),))
    voltages = finite_array(arrays['dc_node_voltage_v'], 'DC voltages', shape=(len(nodes),))
    kcl = kcl_scaled_residual(dict(zip(nodes, voltages)),
        [(p, n, i) for (p, n), i in zip(branch_nodes, currents)])
    sn = two_port_scattering(arrays['voltage_ngspice'], arrays['current_ngspice'], zref)
    sx = two_port_scattering(arrays['voltage_xyce'], arrays['current_xyce'], zref)
    if sn.shape != sx.shape:
        raise ValueError('Circuit engine frequency/port shape mismatch')
    return dict(dc_kcl_scaled_residual=kcl, max_complex_s_delta=float(np.max(abs(sn-sx))),
                bias_branch_current_a=currents.tolist())


def cosim_metrics(arrays, zref):
    actual = finite_array(arrays['gain'], 'gain')
    independent = finite_array(arrays['independent_gain'], 'independent gain', shape=actual.shape)
    sn = two_port_scattering(arrays['voltage_ngspice'], arrays['current_ngspice'], zref)
    sx = two_port_scattering(arrays['voltage_xyce'], arrays['current_xyce'], zref)
    if sn.ndim != 3 or sn.shape != sx.shape or actual.shape != (sn.shape[0],):
        raise ValueError('Complete frequency-aligned co-simulation arrays required')
    delta = np.linalg.det(sn)
    product = abs(sn[:, 0, 1]*sn[:, 1, 0])
    if np.any(product == 0):
        raise ValueError('Finite Rollet K requires nonzero forward/reverse transfer; supply a different admitted stability metric')
    k = (1-abs(sn[:, 0, 0])**2-abs(sn[:, 1, 1])**2+abs(delta)**2)/(2*product)
    return dict(gain_relative_error=relative_error(actual, independent),
                max_complex_s_delta=float(np.max(abs(sn-sx))),
                s11_ri=np.stack([sn[:, 0, 0].real, sn[:, 0, 0].imag], axis=-1).tolist(),
                s22_ri=np.stack([sn[:, 1, 1].real, sn[:, 1, 1].imag], axis=-1).tolist(),
                rollet_k=k.tolist(), delta_abs=abs(delta).tolist(),
                unconditionally_stable=((k > 1)&(abs(delta) < 1)).tolist())


def field_metrics(arrays):
    accepted = finite_array(arrays['accepted_w'], 'accepted power')
    if np.iscomplexobj(accepted):
        raise ValueError('Power must be real')
    accepted = accepted.astype(np.float64)
    if accepted.ndim != 1 or np.any(accepted <= 0):
        raise ValueError('Positive per-frequency accepted power required')
    values = {k: finite_array(arrays[k], k, shape=accepted.shape) for k in
              ('radiated_w', 'dissipated_w', 'gain', 'realized_gain', 's11')}
    if any(np.iscomplexobj(values[k]) for k in ('radiated_w', 'dissipated_w', 'gain', 'realized_gain')):
        raise ValueError('Powers and linear gains must be real')
    if any(np.any(values[k] < 0) for k in ('radiated_w', 'dissipated_w', 'gain', 'realized_gain')):
        raise ValueError('Nonnegative power and linear gain required')
    if np.any(abs(values['s11']) > 1):
        raise ValueError('Passive antenna reflection exceeds unity')
    balance = float(np.max(abs(accepted-values['radiated_w']-values['dissipated_w'])/accepted))
    expected = (1-abs(values['s11'])**2)*values['gain']
    error = float(np.max(abs(values['realized_gain']-expected)/np.maximum(abs(expected), 1e-30)))
    return dict(power_balance_relative_error=balance, realized_gain_relative_error=error,
                radiation_efficiency=(values['radiated_w']/accepted).tolist())


class R6Suite:
    def __init__(self, raw, target, layout, status, evidence=None):
        self.raw, self.target, self.layout = Path(raw), target, layout
        self.status, self.evidence = status, evidence
        self.checks, self.measurements = [], {}
        self.raw_paths = set()
        self.pdk = json.loads((REPO/'docs/harp/PDK_ADMISSION.json').read_text(encoding='utf-8'))

    def prerequisites(self):
        reasons = []
        for operation in (lambda: require_r2(self.status), lambda: require_xcheck(self.status),
                          self.device_admission):
            try:
                operation()
            except DependencyMissing as exc:
                reasons.append(str(exc))
        if reasons:
            raise DependencyMissing('; '.join(reasons))

    def device_admission(self):
        admission = admitted_device(self.pdk, self.target)
        binding = compatibility_binding(admission, self.target)
        self.measurements['rf_device_admission'] = dict(found=True, in_scope=True,
            device=admission['device'], frequencies_hz=self.target['frequencies_hz'],
            bias=self.target['bias'], corner=self.target['corner'], temperature_c=self.target['temperature_c'],
            compatibility_required=binding, run_compatibility_verified=False,
            scope=admission['admission_scope'], evidence=admission['evidence'])
        for evidence in admission['evidence']:
            path = (REPO/evidence).resolve()
            files = {p.resolve() for p in path.rglob('*') if p.is_file()} if path.is_dir() else {path}
            if not files or any(not p.is_file() for p in files):
                raise DependencyMissing('RF_ADMISSION_RAW_EVIDENCE_REQUIRED: '+str(path))
            self.raw_paths.update(files)
        return admission

    def physical(self):
        admission = self.target['physical_admission']
        if (admission['status'] != 'admitted' or self.layout.get('physical_layout_sealed') is not True or
                self.layout.get('omissions') or admission.get('reasons')):
            raise DependencyMissing('PHYSICAL_STACK_AND_TRANSITION_REQUIRED: '+str(admission))

    def receipt(self, section):
        self.prerequisites()
        self.physical()
        if self.evidence is None or section not in self.evidence:
            raise DependencyMissing(f'R6_{section.upper()}_RAW_EVIDENCE_REQUIRED; preparation/cost probe is not evidence')
        if (self.evidence.get('schema') != 'metaclaw.r6-evidence/1' or
                self.evidence.get('target_manifest') != self.target or self.evidence.get('layout') != self.layout):
            raise ValueError('Evidence must bind the exact frozen target and complete sealed layout snapshots')
        return self.evidence[section]

    def evidence_path(self, path):
        path = raw_file(path)
        self.raw_paths.add(path)
        return path

    def arrays(self, row):
        with np.load(self.evidence_path(row['arrays']), allow_pickle=False) as values:
            result = {k: finite_array(values[k], k).copy() for k in values.files}
        if not np.array_equal(result['frequency_hz'], self.target['frequencies_hz']):
            raise ValueError('Raw frequency grid differs from frozen band')
        for key, value in result.items():
            if key != 'frequency_hz' and not key.startswith('dc_') and value.shape[0] != len(result['frequency_hz']):
                raise ValueError(f'{key}: incomplete frozen frequency coverage')
        return result

    def reference_ohms(self, row):
        refs = row['reference_ohms']
        if refs != [self.target['source_impedance_ohm'], self.target['output_termination_ohm']]:
            raise ValueError('Circuit reference impedances differ from frozen target')
        return refs

    def passive_network(self, path, row):
        network = read_network(self.evidence_path(path))
        expected = boundary_mapping(self.layout)
        if (list(network.ports) != expected['ports'] or
                row['port_to_nodes'] != expected['port_to_nodes'] or
                network.reference_ohms.tolist() != expected['zref_ohm'] or
                network.reference_plane != tuple(p['plane'] for p in expected['reference_planes']) or
                not np.array_equal(network.frequency_hz, self.target['frequencies_hz']) or
                network.provenance.get('geometry_identity') != self.layout['id']):
            raise ValueError('Passive network geometry, boundary mapping, planes, Zref or locked grid mismatch')
        PassiveEMBlock(network, row['port_to_nodes'], geometry_identity=self.layout['id'])
        return network

    def native_receipts(self, row, engines, *, rf_admission=None):
        receipts = row.get('native_receipts', [])
        models = []
        for engine in engines:
            matches = [r for r in receipts if r.get('engine') == engine]
            if not matches or any(r.get('state') != 'accepted' for r in matches):
                raise DependencyMissing(f'ACCEPTED_{engine.upper()}_NATIVE_RECEIPTS_REQUIRED')
            analyses = []
            for receipt in matches:
                if receipt.get('temperature_c') != self.target['temperature_c'] or receipt.get('corner') != self.target['corner']:
                    raise ValueError('Native temperature/corner mismatch')
                for path in receipt.get('raw', []):
                    self.evidence_path(path)
                if not receipt.get('raw'):
                    raise ValueError('Native receipt must retain raw inputs and logs')
                if rf_admission is not None:
                    analyses.append(self.rf_native_receipt(receipt, rf_admission))
                models.append(receipt.get('model_files'))
            if rf_admission is not None and (not any(a['kind'] == 'op' for a in analyses) or
                    {f for a in analyses for f in a.get('frequencies_hz', [])} != set(self.target['frequencies_hz'])):
                raise DependencyMissing('R6_NATIVE_ANALYSIS_COVERAGE_REQUIRED: '+engine+' OP and every frozen AC frequency')
        if rf_admission is None and len(engines) > 1 and (not models[0] or any(m != models[0] for m in models)):
            raise ValueError('Both circuit engines must use the same model files (paths/sizes/revision), not dialect substitutions')

    def rf_native_receipt(self, receipt, admission):
        """R6-A1 requires retained adapter results, executed cards and SOA policy.

        Each circuit receipt supplies ``compatibility`` (the exact value from
        compatibility_binding), ``pdk_revision``, ``result`` (adapter result.json,
        also in raw), analysis (kind=op or kind=ac with frequencies_hz),
        operating_point (frozen bias with operational sw_nqs=1), and model_files.
        ngspice records soa_monitor=True; Xyce
        records allow_npn13g2_soa_warnings=True and soa_monitoring_lost=True.
        Flags must agree with the retained adapter provenance and actual deck.
        Copies must equal the reviewed admission copies, preserving all other
        parameters/ratings. These checks do not establish silicon accuracy.
        """
        engine = receipt['engine']
        binding = receipt.get('compatibility')
        if (binding != compatibility_binding(admission, self.target) or
                type(binding.get('ngspice_sw_nqs')) is not int or type(binding.get('design_entry_sw_nqs')) is not int or
                type(binding.get('self_heating')) is not bool or
                receipt.get('pdk_revision') != admission['pdk']['git_revision']):
            raise DependencyMissing('R6_COMPATIBILITY_BINDING_REQUIRED: explicit R6-A1 settings and source revision')
        flags = ('soa_monitor',) if engine == 'ngspice-47' else ('allow_npn13g2_soa_warnings', 'soa_monitoring_lost')
        if any(receipt.get(k) is not True for k in flags):
            raise DependencyMissing('R6_SOA_POLICY_REQUIRED: '+engine+' '+', '.join(flags))
        if not isinstance(receipt.get('result'), str) or receipt['result'] not in receipt['raw']:
            raise DependencyMissing('R6_ADAPTER_RESULT_REQUIRED: result.json must be retained in raw')
        result_path = self.evidence_path(receipt['result'])
        result = json.loads(result_path.read_text(encoding='utf-8'))
        provenance = result.get('provenance', {})
        dialect_is_ngspice = engine == 'ngspice-47'
        soa_recorded = (provenance.get('soa_monitor') is True if dialect_is_ngspice else
                        provenance.get('warning_policy') == 'npn13g2_soa_monitoring_loss' and
                        provenance.get('soa_monitoring_lost') is True and len(provenance.get('soa_warning_texts', [])) == 3)
        if (result_path.name != 'result.json' or result.get('state') != 'accepted' or not soa_recorded or
                provenance.get('exit_code') != 0 or provenance.get('corner') != self.target['corner'] or
                provenance.get('temperature_k') != self.target['temperature_c']+273.15 or
                provenance.get('model_files') != receipt.get('model_files')):
            raise DependencyMissing('R6_ADAPTER_PROVENANCE_MISMATCH: accepted run, models, temperature, corner and SOA flags required')
        dialect = 'ngspice' if dialect_is_ngspice else 'xyce'
        version = 'ngspice-47' if dialect == 'ngspice' else 'XyceNF Release 7.10.0'
        if version not in provenance.get('version_text', ''):
            raise DependencyMissing('R6_NATIVE_ENGINE_IDENTITY_REQUIRED: '+version)
        artifacts = result.get('raw_artifacts', {})
        paths = {k: self.evidence_path(artifacts[k]) for k in ('source.cir', 'circuit.cir', 'native.log')}
        models = receipt['model_files']
        references = []
        for evidence in admission['evidence']:
            if Path(evidence).name == 'runs.json':
                runs = json.loads((REPO/evidence).read_text(encoding='utf-8'))
                references = [r['provenance']['model_files'] for r in runs
                              if r.get('engine') == dialect and r.get('state') == 'accepted']
                break
        if not references or any(r != references[0] for r in references):
            raise DependencyMissing('R6_REVIEWED_COMPATIBILITY_COPIES_REQUIRED: consistent admitted native model files')
        expected = {Path(r['path']).name: r for r in references[0]}
        if len(models) != len(expected) or {Path(r['path']).name for r in models} != set(expected):
            raise DependencyMissing('R6_COMPATIBILITY_MODEL_FILES_REQUIRED: complete admitted dialect closure')
        for model in models:
            path = self.evidence_path(model['path'])
            reference = self.evidence_path(expected[path.name]['path'])
            if (path.stat().st_size != model.get('bytes') or reference.stat().st_size != expected[path.name]['bytes'] or
                    path.read_text(encoding='latin1') != reference.read_text(encoding='latin1')):
                raise DependencyMissing('R6_COMPATIBILITY_MODEL_MISMATCH: '+path.name)
        topology = parse(paths['source.cir'].read_text(encoding='ascii'))
        if topology.includes or topology.models or topology.subcircuits:
            raise DependencyMissing('R6_COMPATIBILITY_LIBRARY_REQUIRED: no undeclared model or wrapper replacements')
        devices = [d for d in topology.devices if d.model and d.model.casefold() == admission['device'].casefold()]
        if len(devices) != 1:
            raise DependencyMissing('R6_COMPATIBILITY_INSTANCE_REQUIRED: exactly one admitted device')
        parameters = {k.casefold(): v for k, v in devices[0].parameters}
        expected_parameters = dict(nx=admission['nx'])
        if dialect == 'ngspice':
            expected_parameters['sw_nqs'] = admission['compatibility']['ngspice_sw_nqs']
        if parameters != expected_parameters:
            raise DependencyMissing('R6_COMPATIBILITY_INSTANCE_REQUIRED: exact admitted Nx/sw_nqs; no other wrapper overrides')
        operational_bias = dict(self.target['bias'], sw_nqs=admission['compatibility']['ngspice_sw_nqs'])
        actual_bias = clamped_device_bias(topology, devices[0])
        if (receipt.get('operating_point') != operational_bias or any(
                not np.isclose(value, operational_bias[k], rtol=0., atol=1e-12) for k, value in actual_bias.items())):
            raise DependencyMissing('R6_RUN_BIAS_REQUIRED: actual voltage clamps must match the frozen operating point')
        library = next((self.evidence_path(m['path']) for m in models if Path(m['path']).name == 'cornerHBT.lib'), None)
        if (library is None or len(topology.libraries) != 1 or
                Path(topology.libraries[0][0]).resolve() != library or topology.libraries[0][1] != admission['corner']):
            raise DependencyMissing('R6_COMPATIBILITY_LIBRARY_REQUIRED: executed source must select admitted copy and corner')
        deck = paths['circuit.cir'].read_text(encoding='ascii')
        source_lines = paths['source.cir'].read_text(encoding='ascii').splitlines()[1:]
        if any(line and not line.startswith('*') and line.lower() != '.end' and line not in deck.splitlines()
               for line in source_lines):
            raise DependencyMissing('R6_EXECUTED_TOPOLOGY_MISMATCH: source declarations absent from executed deck')
        if dialect == 'ngspice' and (not re.search(r'(?im)^\.options\s+warn=1\s*$', deck) or
                re.search(r'has\s+exceeded', paths['native.log'].read_text(encoding='utf-8'), re.I)):
            raise DependencyMissing('R6_NGSPICE_SOA_MONITOR_REQUIRED: warn=1 and no native exceedance')
        if dialect == 'xyce':
            from .xyce import BAD_LOG, _npn13g2_soa_warnings
            logs = '\n'.join(self.evidence_path(artifacts[k]).read_text(encoding='utf-8')
                             for k in ('native.log', 'stdout.log', 'stderr.log') if k in artifacts)
            reviewed, warnings = _npn13g2_soa_warnings(logs)
            if (len(warnings) != 3 or warnings != provenance.get('soa_warning_texts') or
                    BAD_LOG.search(reviewed) or re.search(r'\bwarning\b', reviewed, re.I)):
                raise DependencyMissing('R6_XYCE_SOA_POLICY_REQUIRED: exactly the three retained ignored-rating warnings')
        analysis = native_rf_analysis(deck, engine)
        if (receipt.get('analysis') != analysis or any(f not in self.target['frequencies_hz']
                                                     for f in analysis.get('frequencies_hz', []))):
            raise DependencyMissing('R6_RUN_FREQUENCY_REQUIRED: actual analysis must use exact frozen samples')
        return analysis

    def target_frozen(self):
        target = self.target
        fields = ('device', 'bias', 'corner', 'temperature_c', 'frequencies_hz', 'source_impedance_ohm',
                  'output_termination_ohm', 'reference_planes', 'harmonic_count', 'stack', 'tolerances', 'created_at')
        if any(k not in target for k in fields):
            raise ValueError('Frozen target is incomplete')
        when = datetime.fromisoformat(target['created_at'])
        if when.utcoffset() is None or when > datetime.now().astimezone():
            raise ValueError('Freeze must use a real prior timestamp with explicit timezone')
        if target['harmonic_count'] != 0 or target['tolerances'] != requirements()['thresholds']:
            raise ValueError('Small-signal target/declared thresholds differ from frozen contract')
        finite_array(target['frequencies_hz'], 'frozen frequency grid')
        if np.any(np.diff(target['frequencies_hz']) <= 0):
            raise ValueError('Frozen grid must be strictly increasing')
        if (self.layout.get('target') != target or target['stack'] != target['technology']['stack'] or
                target['corner'] != target['device']['corner'] or
                target['temperature_c'] != target['device']['temperature_c'] or
                any(target['bias'].get(k) != v for k, v in target['device']['bias'].items())):
            raise ValueError('Frozen device, stack and layout snapshots must agree')
        return True, 'Target manifest frozen before measurement; physical admission is separately blocked where declared', {}

    def rf_device(self):
        self.device_admission()
        self.prerequisites()
        return True, 'RF admission found and in scope; explicit R6-A1 run compatibility and SOA evidence remain required', {}

    def layout_sealed(self):
        self.prerequisites()
        drc = fixture.validate_layout(self.layout)
        self.measurements['layout_drc'] = drc
        if not drc['passed']:
            return False, json.dumps(drc), {}
        self.physical()
        return drc['passed'], 'Declared-rule DRC only; unavailable foundry DRC/LVS must remain explicit', {}

    def mapping(self):
        row = self.receipt('passive')
        if not row.get('networks'):
            raise DependencyMissing('R6_PASSIVE_NATIVE_NETWORK_REQUIRED')
        path = row['networks'][-1]
        if not (REPO/Path(path)).is_file():
            raise DependencyMissing('R6_PASSIVE_NATIVE_NETWORK_REQUIRED: retained network file missing')
        self.native_receipts(row, ['harp_v1'])
        try:
            network = self.passive_network(path, row)
        except OSError as exc:
            raise DependencyMissing('R6_PASSIVE_NATIVE_NETWORK_REQUIRED: '+str(exc)) from exc
        if network.provenance.get('source_engine') != 'harp_v1':
            raise ValueError('Mapping requires the actual HARP passive native network')
        export = self.receipt('exports')
        mapping_path = export.get('port_mapping')
        if (not isinstance(mapping_path, str) or Path(mapping_path).name != 'PORT_MAPPING.json' or
                not (REPO/Path(mapping_path)).is_file()):
            raise DependencyMissing('PORT_MAPPING_EXPORT_REQUIRED: retained PORT_MAPPING.json missing')
        mapping = json.loads(self.evidence_path(mapping_path).read_text(encoding='utf-8'))
        expected = boundary_mapping(self.layout)
        if any(mapping.get(k) != v for k, v in expected.items()):
            raise ValueError('PORT_MAPPING.json crosslinks differ from frozen physical boundary')
        order = tuple(range(len(network.ports)-1, -1, -1))
        other = PassiveEMBlock(network.permuted(order), row['port_to_nodes'], geometry_identity=self.layout['id'])
        original = PassiveEMBlock(network, row['port_to_nodes'], geometry_identity=self.layout['id'])
        restore = [other.network.ports.index(p) for p in network.ports]
        errors, absolute = [], []
        for frequency in network.frequency_hz:
            y = original.admittance(frequency)
            restored = other.admittance(frequency)[np.ix_(restore, restore)]
            errors.append(relative_error(restored, y))
            absolute.append(float(np.max(abs(restored-y))))
        metrics = dict(network=path, port_mapping=mapping_path, ports=list(network.ports),
            frequencies_hz=network.frequency_hz.tolist(), permutation=list(order),
            max_relative_y_error=max(errors), max_y_error_siemens=max(absolute),
            scope='Actual supplied passive network, consistent port/node permutation restoration')
        self.measurements['mapping'] = metrics
        return metrics['max_relative_y_error'], 'Native-network relative Y permutation restoration: '+json.dumps(metrics), {}

    def passive(self):
        row = self.receipt('passive')
        self.native_receipts(row, ['harp_v1'])
        networks = [self.passive_network(p, row) for p in row['networks']]
        metrics = convergence_metrics(networks, row['cells'])
        self.measurements['passive'] = metrics
        if row.get('cold_solves') is not True or row.get('exterior_rule') != 'HARP-027':
            raise DependencyMissing('COLD_SOLVES_AND_HARP_027_EXTERIOR_ADMISSION_REQUIRED')
        for key in ('exterior_admission', 'full_fields', 'radiation'):
            self.evidence_path(row[key])
        return metrics['finest_max_complex_s_change'], json.dumps(metrics), {}

    def independent(self):
        row = self.receipt('independent')
        self.native_receipts(row, [row['engine']])
        if row['engine'] not in ('openEMS', 'HFSS', 'Palace'):
            raise ValueError('Independent EM engine required')
        left, right = (self.passive_network(row[k], row) for k in ('harp_network', 'reference_network'))
        metrics = independent_metrics(left, right, row.get('near_zero_exceptions', []))
        self.measurements['independent'] = metrics
        if not np.array_equal(left.frequency_hz, self.target['frequencies_hz']):
            raise ValueError('Independent comparison does not use frozen grid')
        return metrics['max_complex_s_delta'], json.dumps(metrics), {
            'extra_conditions': [('independent geometry and port audit', row.get('independent_geometry_port_audit') is True)]}

    def baseline(self):
        row = self.receipt('baseline')
        admission = self.device_admission()
        self.native_receipts(row, ['ngspice-47', 'Xyce'], rf_admission=admission)
        self.measurements['baseline_compatibility'] = dict(compatibility_binding(admission, self.target),
            ngspice_soa_monitor=True, xyce_soa_monitoring_lost=True, verified=True)
        metrics = baseline_metrics(self.arrays(row), row['nodes'], row['branch_nodes'], self.reference_ohms(row))
        self.measurements['baseline'] = metrics
        return metrics['max_complex_s_delta'], json.dumps(metrics), {
            'extra_conditions': [('DC scaled KCL <= 1e-8', metrics['dc_kcl_scaled_residual'] <= 1e-8)]}

    def cosim(self):
        row = self.receipt('cosim')
        self.native_receipts(row, ['ngspice-47', 'Xyce'], rf_admission=self.device_admission())
        self.passive_network(row['network'], row)
        metrics = cosim_metrics(self.arrays(row), self.reference_ohms(row))
        self.measurements['cosim'] = metrics
        return metrics['gain_relative_error'], json.dumps(metrics), {
            'extra_conditions': [('two-engine complex S <= .01', metrics['max_complex_s_delta'] <= .01)]}

    def fields(self):
        row = self.receipt('fields')
        self.native_receipts(row, ['harp_v1'])
        if row.get('operating_point') != self.target['bias']:
            raise ValueError('Fields must be driven at the frozen amplifier operating point')
        metrics = field_metrics(self.arrays(row))
        self.measurements['fields'] = metrics
        return metrics['power_balance_relative_error'], json.dumps(metrics), {
            'extra_conditions': [('realized gain relation <= 1%', metrics['realized_gain_relative_error'] <= .01)]}

    def exports(self):
        row = self.receipt('exports')
        for key in ('geometry', 'netlist', 'sparameters', 'port_mapping', 'raw_evidence', 'ui_data'):
            self.evidence_path(row[key])
        geometry = json.loads(self.evidence_path(row['geometry']).read_text(encoding='utf-8'))
        mapping = json.loads(self.evidence_path(row['port_mapping']).read_text(encoding='utf-8'))
        netlist = parse(self.evidence_path(row['netlist']).read_text(encoding='ascii'))
        if (geometry != self.layout or any(mapping.get(k) != v for k, v in boundary_mapping(self.layout).items()) or
                graph_identity(netlist) != graph_identity(fixture.derive_circuit(self.layout))):
            raise ValueError('Geometry/netlist/port export crosslinks differ from frozen layout')
        self.passive_network(row['sparameters'], row)
        ui = json.loads(self.evidence_path(row['ui_data']).read_text(encoding='utf-8'))
        return bool(ui.get('primary_view') == 'physical_layout' and ui.get('secondary_view') == 'schematic' and
                    ui.get('net_port_crosslinks') == mapping['pin_links'] and row.get('fabrication_grade') is False), (
                    'All exports retained with physical-primary UI data; no fabrication/tapeout claim'), {}

    def execute(self):
        operations = (self.target_frozen, self.rf_device, self.layout_sealed, self.mapping, self.passive,
                      self.independent, self.baseline, self.cosim, self.fields, self.exports)
        for identity, (comparator, threshold), units, operation in zip(CHECK_IDS, SPECIFICATIONS, UNITS, operations):
            self.raw_paths = {self.raw/name for name in ('TARGET_MANIFEST.json', 'PHYSICAL_LAYOUT.json')
                              if (self.raw/name).is_file()}
            failure = None
            try:
                value, detail, kwargs = operation()
            except DependencyMissing as exc:
                detail = ('RF admission found and in scope; upstream prerequisites unavailable' if
                    identity == 'r6.admitted_rf_device_model' and self.measurements.get('rf_device_admission', {}).get('in_scope')
                    else 'Required R6 measurement/admission unavailable')
                value, kwargs = None, {'blocked': str(exc)}
            except Exception as exc:
                failure = self.raw/(identity+'.failure.txt')
                failure.write_text(traceback.format_exc(), encoding='utf-8')
                value, detail, kwargs = None, f'{type(exc).__name__}: {exc}', {}
            receipt_path = self.raw/(identity+'.json')
            paths = [receipt_path, *sorted(self.raw_paths)] + ([failure] if failure else [])
            paths = [p.relative_to(REPO).as_posix() if p.is_relative_to(REPO) else str(p) for p in paths]
            record = check(identity, value, comparator, threshold, detail, raw=paths, units=units, **kwargs)
            save(receipt_path, dict(check=record, measurements=self.measurements))
            self.checks.append(record)
        return self.checks


def project_cost(layout, rows, duration_s, *, planning_horizon_s=200e-12):
    """Explicit throughput extrapolation, not a convergence/runtime guarantee."""
    finest = rows[-1]
    # Historical Python receipts retain their own allocation category.
    memory_key = 'direct_dynamic_reserved_bytes' if 'direct_dynamic_reserved_bytes' in finest else 'numpy_unique_bytes'
    projected_key = 'estimated_rust_direct_dynamic_reserved_bytes' if memory_key == 'direct_dynamic_reserved_bytes' else 'estimated_numpy_bytes'
    projections = []
    for level in (0, 1, 2):
        case = fixture.passive_case(layout, level=level, duration_s=duration_s)
        cells = int(np.prod([len(case['scene']['mesh']['axes_m'][a])-1 for a in 'xyz']))
        steps = case['resource']['required_time_steps_per_forward']
        planning_steps = int(np.ceil(planning_horizon_s/case['resource']['dt_seconds']))
        seconds_per_update = finest['solve_seconds']/(finest['cells']*finest['time_steps'])
        projections.append(dict(level=level, cells=cells, steps=steps,
            measured=level in [r['level'] for r in rows],
            estimated_solve_seconds=seconds_per_update*cells*steps,
            planning_horizon_steps=planning_steps,
            estimated_planning_horizon_solve_seconds=seconds_per_update*cells*planning_steps))
        projections[-1][projected_key] = int(finest[memory_key]*cells/finest['cells'])
    columns = len(layout['ports'])
    return dict(scope='COST_PROBE_ONLY_NOT_R6_EVIDENCE', device='cpu', gpu_allocated_bytes=0,
        levels=rows, three_level_projection=projections,
        projected_one_excitation_ladder_seconds=sum(r['estimated_solve_seconds'] for r in projections),
        planning_assumptions=dict(physical_horizon_s=planning_horizon_s, independent_excitation_columns=columns,
            horizon_status='budget assumption only; sufficient decay is not established'),
        projected_planning_ladder_seconds=columns*sum(r['estimated_planning_horizon_solve_seconds'] for r in projections),
        projection_limits='Same authored geometry and FP64 native CPU; excludes compilation, settling, '
            'frequency-specific loss, fields/radiation, exterior and skin-depth refinement. '
            'Actual full R6 cost remains unqualified. Missing physical transitions are not replaced.')


def cost_probe(layout, raw, *, levels=(0, 1), duration_s=1e-12):
    """Bounded CPU native cost probe, never an R6 acceptance measurement.

    Finite-conductivity volume cells deliberately do not resolve the skin depth.
    The ladder projection scales measured cell-updates and storage, without
    claiming continuum convergence or predicting extra decay/CPML refinements.
    """
    from . import r6_cost
    started = time.perf_counter()
    worker = r6_cost.build_worker(REPO)
    build_seconds = time.perf_counter()-started
    rows = []
    for level in levels:
        case = fixture.passive_case(layout, level=level, duration_s=duration_s)
        directory = raw/f'cost-level-{level}'
        directory.mkdir()
        save(directory/'case.json', case)
        rows.append(r6_cost.run_level(worker, directory, case))
        save(raw/'cost-probe.json', dict(scope='COST_PROBE_ONLY', levels=rows))
    result = project_cost(layout, rows, duration_s)
    result.update(worker_build_seconds=build_seconds, wall_seconds=time.perf_counter()-started)
    save(raw/'cost-probe.json', result)
    return result


def run(out, *, evidence=None, formal=False, probe=False, duration_s=1e-12):
    started = time.perf_counter()
    requirements()
    if formal and evidence is None:
        raise DependencyMissing('FORMAL_R6_EVIDENCE_REQUIRED: --formal requires retained native evidence')
    if formal and probe:
        raise ValueError('A cost probe cannot be combined with formal R6 evidence evaluation')
    raw = Path(out).resolve()/stamp()
    if not raw.is_relative_to((REPO/'tmp/harp/handover/raw/r6-prep').resolve()):
        raise ValueError('Preparation artifacts must stay under tmp/harp/handover/raw/r6-prep')
    raw.mkdir(parents=True, exist_ok=False)
    sources = [Path(__file__), Path(fixture.__file__),
        REPO/'docs/harp/contracts/GATE_REQUIREMENTS.json', REPO/'docs/harp/PDK_ADMISSION.json',
        REPO/fixture.STACK, REPO/fixture.RULES, REPO/fixture.COPPER]
    if probe:
        sources.extend((Path(__file__).with_name('r6_cost.py'), Path(__file__).with_name('r6_native.py'),
                        REPO/'rust/metaclaw-harp/examples/r6_cost_probe.rs'))
    input_receipts = [dict(path=p.relative_to(REPO).as_posix(), bytes=p.stat().st_size) for p in sources]
    proposal = None if evidence is None else json.loads(Path(evidence).read_text(encoding='utf-8'))
    if evidence is not None and not isinstance(proposal, dict):
        raise ValueError('R6 frozen evidence must be a JSON object')
    binding = None
    if evidence is None:
        exported = fixture.export_fixture(raw)
        target = json.loads((raw/'TARGET_MANIFEST.json').read_text(encoding='utf-8'))
        layout = json.loads((raw/'PHYSICAL_LAYOUT.json').read_text(encoding='utf-8'))
    else:
        target, layout, proposal, binding = retained_fixture(raw, proposal)
        exported = dict(scope='Retained frozen files copied exactly; fixture was not regenerated',
                        paths={name: str(raw/name) for name in ('TARGET_MANIFEST.json', 'PHYSICAL_LAYOUT.json')})
        sources = [Path(evidence).resolve(), *(Path(binding[k]['path']) for k in ('target_manifest', 'layout'))]
        input_receipts.extend(dict(path=str(p), bytes=p.stat().st_size) for p in sources)
    try:
        status = derived_status(raw)
    except Exception as exc:
        status = {'gates': {}, 'status_error': str(exc)}
        (raw/'status.failure.txt').write_text(traceback.format_exc(), encoding='utf-8')
    suite = R6Suite(raw, target, layout, status, proposal)
    suite.measurements['fixture_exports'] = exported
    if binding is not None:
        suite.measurements['frozen_evidence_binding'] = binding
    suite.execute()
    if probe:
        try:
            suite.measurements['cost_probe'] = cost_probe(layout, raw, duration_s=duration_s)
        except Exception as exc:
            suite.measurements['cost_probe'] = {'state': 'failed', 'reason': str(exc)}
            (raw/'cost-probe.failure.txt').write_text(traceback.format_exc(), encoding='utf-8')
    reasons = [c['detail'] for c in suite.checks if c['status'] == 'blocked']
    save(raw/'measurements.json', suite.measurements)
    if formal:
        suite.prerequisites()
        suite.physical()
        suite.target_frozen()
        if suite.layout_sealed()[0] is not True:
            raise DependencyMissing('FORMAL_R6_SEALED_LAYOUT_REQUIRED: declared-rule DRC failed')
    artifact_root = REPO/'tmp/harp/handover/artifacts' if formal else raw
    path = write('R6', suite.checks, artifact_root, started=started, env=environment(), repo=REPO,
                 blocked_reason='; '.join(reasons) if reasons else None)
    artifact_record = json.loads(path.read_text(encoding='utf-8'))
    save(raw/'INPUTS.json', dict(git_revision=artifact_record['git_sha'], git_dirty=artifact_record['git_dirty'],
                                files=input_receipts, source_state='shared mutable checkout; path/size receipts only'))
    for row in suite.checks:
        print(f"{row['status']}: {row['id']} = {row['value']}", flush=True)
    print('formal artifact:' if formal else 'preparation artifact:', path, flush=True)
    return path, suite


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, default=REPO/'tmp/harp/handover/raw/r6-prep')
    parser.add_argument('--evidence', type=Path)
    parser.add_argument('--formal', action='store_true',
                        help='write under artifacts/R6 only with evidence and all prerequisites admitted')
    parser.add_argument('--cost-probe', action='store_true')
    parser.add_argument('--probe-duration-ps', type=float, default=1.)
    args = parser.parse_args()
    if not np.isfinite(args.probe_duration_ps) or not 0 < args.probe_duration_ps <= 20:
        parser.error('cost horizon must be finite in (0, 20] ps')
    _, suite = run(args.out, evidence=args.evidence, formal=args.formal,
                   probe=args.cost_probe, duration_s=args.probe_duration_ps*1e-12)
    return 0 if all(c['status'] == 'pass' for c in suite.checks) else 1


if __name__ == '__main__':
    raise SystemExit(main())
