"""AG7 runner regressions; all numerical fixtures here are synthetic controls."""
from copy import deepcopy
import json
from pathlib import Path
import tempfile

import numpy as np
import pytest

from metaclaw_solvers.circuit_engine import gates_r6 as gates
from metaclaw_solvers.circuit_engine import rfic_fixture_r6 as fixture
from metaclaw_solvers.circuit_engine.network import NetworkData, write_network


@pytest.fixture
def tmp_path():
    root = gates.REPO/'tmp/harp/handover/raw/r6-prep'
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='l34b-test-', dir=root) as directory:
        yield Path(directory)


def accepted_status():
    return {'gates': {gate: {'status': 'pass', 'checks': {'control': {'status': 'pass'}},
                            'reviews': [{'verdict': 'accepted'}]}
                      for gate in ('R2', 'G-XCHECK')}}


def suite(tmp_path, status=None):
    layout = fixture.generate_layout()
    return gates.R6Suite(tmp_path, layout['target'], layout, status or accepted_status())


@pytest.mark.parametrize('mutation', ['absent', 'blocked', 'failed_check', 'unreviewed', 'rejected'])
def test_r2_is_a_reviewed_prerequisite(tmp_path, monkeypatch, mutation):
    subject = suite(tmp_path)
    monkeypatch.setattr(subject, 'device_admission', lambda: None)
    subject.prerequisites()
    row = subject.status['gates']['R2']
    if mutation == 'absent':
        subject.status['gates'].pop('R2')
    elif mutation == 'blocked':
        row['status'] = 'blocked'
    elif mutation == 'failed_check':
        row['checks']['control']['status'] = 'fail'
    elif mutation == 'unreviewed':
        row['reviews'] = []
    else:
        row['reviews'][0]['verdict'] = 'rejected'
    with pytest.raises(gates.DependencyMissing, match='R2_PASS_REQUIRED'):
        subject.prerequisites()


@pytest.mark.parametrize('operation', ['rf_device', 'layout_sealed', 'mapping', 'passive',
    'independent', 'baseline', 'cosim', 'fields', 'exports'])
def test_every_physical_check_requires_prerequisites(tmp_path, monkeypatch, operation):
    subject = suite(tmp_path)
    monkeypatch.setattr(subject, 'physical', lambda: None)
    monkeypatch.setattr(subject, 'device_admission', lambda: None)
    def missing():
        raise gates.DependencyMissing('R2_PASS_REQUIRED: control')
    monkeypatch.setattr(subject, 'prerequisites', missing)
    with pytest.raises(gates.DependencyMissing, match='R2_PASS_REQUIRED'):
        getattr(subject, operation)()


def retained_evidence(tmp_path, *, paths_only=False):
    retained = tmp_path/'retained'
    retained.mkdir()
    layout = fixture.generate_layout()
    proposal = {'schema': 'metaclaw.r6-evidence/1', 'target_manifest': layout['target'],
                'layout': layout, 'baseline': {}}
    for key, filename in [('target_manifest', 'TARGET_MANIFEST.json'), ('layout', 'PHYSICAL_LAYOUT.json')]:
        path = gates.save(retained/filename, proposal[key])
        proposal[key+'_path'] = str(path)
        if paths_only:
            proposal[key] = str(path)
    path = gates.save(tmp_path/'evidence.json', proposal)
    return path, proposal, layout


def fake_writer(monkeypatch, written, gate_status=None):
    def write(gate, checks, out_root, **kwargs):
        written.append(Path(out_root))
        return gates.save(written_raw[0]/'test-artifact.json',
                          {'git_sha': 'synthetic-test-revision', 'git_dirty': True, 'checks': checks})
    written_raw = []
    def status(raw):
        written_raw[:] = [raw]
        return accepted_status() if gate_status is None else gate_status
    monkeypatch.setattr(gates, 'write', write)
    monkeypatch.setattr(gates, 'derived_status', status)


@pytest.mark.parametrize('paths_only', [False, True])
def test_evidence_reuses_retained_freeze_without_regeneration(tmp_path, monkeypatch, paths_only):
    evidence, proposal, layout = retained_evidence(tmp_path, paths_only=paths_only)
    original = {key: Path(proposal[key+'_path']).read_bytes() for key in ('target_manifest', 'layout')}
    def forbidden(*args, **kwargs):
        pytest.fail('evidence path must never regenerate the frozen fixture')
    monkeypatch.setattr(fixture, 'export_fixture', forbidden)
    written = []
    fake_writer(monkeypatch, written)
    path, subject = gates.run(tmp_path/'runs', evidence=evidence)
    assert subject.target == layout['target'] and subject.layout == layout
    assert subject.checks[0]['status'] == 'pass'
    binding = subject.measurements['frozen_evidence_binding']
    assert binding['regenerated'] is False
    for key, filename in [('target_manifest', 'TARGET_MANIFEST.json'), ('layout', 'PHYSICAL_LAYOUT.json')]:
        assert Path(binding[key]['path']) == Path(proposal[key+'_path'])
        assert binding[key]['bytes'] == len(original[key])
        assert (subject.raw/filename).read_bytes() == original[key]
        assert Path(proposal[key+'_path']).read_bytes() == original[key]
    assert written == [subject.raw]
    assert path.is_file()


@pytest.mark.parametrize('mutation', ['target_snapshot', 'layout_snapshot', 'layout_target', 'missing_path',
                                     'invalid_snapshot', 'conflicting_path'])
def test_evidence_rejects_changed_or_unretained_freeze(tmp_path, monkeypatch, mutation):
    evidence, proposal, layout = retained_evidence(tmp_path)
    if mutation == 'target_snapshot':
        proposal['target_manifest']['created_at'] = '2000-01-01T00:00:00.000+00:00'
    elif mutation == 'layout_snapshot':
        proposal['layout']['parts'][0]['center_um'][0] += 1
    elif mutation == 'layout_target':
        layout['target']['bias']['vbe_v'] += .01
        gates.save(proposal['layout_path'], layout)
        proposal['layout'] = layout
    elif mutation == 'missing_path':
        proposal.pop('target_manifest_path')
    elif mutation == 'invalid_snapshot':
        proposal['target_manifest'] = 42
    else:
        second = tmp_path/'second'
        second.mkdir()
        proposal['target_manifest'] = str(gates.save(second/'TARGET_MANIFEST.json', layout['target']))
    gates.save(evidence, proposal)
    written = []
    fake_writer(monkeypatch, written)
    with pytest.raises((ValueError, gates.DependencyMissing), match='frozen|retained|snapshot'):
        gates.run(tmp_path/'runs', evidence=evidence)
    assert not written


@pytest.mark.parametrize('value', [None, [], 'not an evidence object'])
def test_supplied_nonobject_evidence_never_regenerates_fixture(tmp_path, monkeypatch, value):
    path = gates.save(tmp_path/'invalid-evidence.json', value)
    def forbidden(*args, **kwargs):
        pytest.fail('supplied invalid evidence must never regenerate a fixture')
    monkeypatch.setattr(fixture, 'export_fixture', forbidden)
    with pytest.raises(ValueError, match='JSON object'):
        gates.run(tmp_path/'runs', evidence=path)


def passive_control(subject, tmp_path, *, delta=0.):
    mapping = fixture.port_mapping(subject.layout)
    s = np.asarray([[[.12+.03j, .21-.07j], [.21-.07j, -.08+.01j]]]*3, dtype=np.complex128)
    s[:, 0, 0] += delta
    network = NetworkData(np.asarray(subject.target['frequencies_hz']), s, tuple(mapping['ports']),
        np.asarray(mapping['zref_ohm']), reference_plane=tuple(p['plane'] for p in mapping['reference_planes']),
        provenance={'source_engine': 'harp_v1', 'geometry_identity': subject.layout['id'],
                    'scope': 'synthetic unit control only'})
    path = write_network(tmp_path/'network.json', network)
    mapped = gates.save(tmp_path/'PORT_MAPPING.json', mapping)
    receipt = {'state': 'accepted', 'engine': 'harp_v1', 'raw': [str(path)],
               'temperature_c': subject.target['temperature_c'], 'corner': subject.target['corner']}
    passive = {'networks': [str(path)], 'port_to_nodes': mapping['port_to_nodes'],
               'native_receipts': [receipt]}
    exports = {'port_mapping': str(mapped)}
    subject.receipt = lambda section: {'passive': passive, 'exports': exports}[section]
    return network, mapping, passive, exports


def test_mapping_measures_supplied_network_and_requires_written_export(tmp_path, monkeypatch):
    subject = suite(tmp_path)
    network, mapping, passive, exports = passive_control(subject, tmp_path, delta=.04j)
    mapping['permutation_max_error'] = 999.
    gates.save(exports['port_mapping'], mapping)
    monkeypatch.setattr(subject, 'physical', lambda: None)
    monkeypatch.setattr(subject, 'prerequisites', lambda: None)
    def forbidden(*args):
        pytest.fail('synthetic fixture permutation is not an R6 measurement')
    monkeypatch.setattr(fixture, 'port_mapping', forbidden)
    value, detail, _ = subject.mapping()
    assert value <= 1e-12
    measured = subject.measurements['mapping']
    assert measured['network'] == passive['networks'][-1]
    assert measured['frequencies_hz'] == network.frequency_hz.tolist()
    assert measured['port_mapping'] == exports['port_mapping']
    assert 'relative' in detail
    Path(exports['port_mapping']).unlink()
    with pytest.raises(gates.DependencyMissing, match='PORT_MAPPING_EXPORT_REQUIRED'):
        subject.mapping()


def test_mapping_without_native_network_is_blocked(tmp_path, monkeypatch):
    subject = suite(tmp_path)
    monkeypatch.setattr(subject, 'prerequisites', lambda: None)
    monkeypatch.setattr(subject, 'physical', lambda: None)
    subject.evidence = {'schema': 'metaclaw.r6-evidence/1', 'target_manifest': subject.target,
                        'layout': subject.layout}
    with pytest.raises(gates.DependencyMissing, match='RAW_EVIDENCE_REQUIRED'):
        subject.mapping()


def test_missing_native_network_file_is_blocked(tmp_path, monkeypatch):
    subject = suite(tmp_path)
    _, _, passive, _ = passive_control(subject, tmp_path)
    Path(passive['networks'][0]).unlink()
    monkeypatch.setattr(subject, 'physical', lambda: None)
    monkeypatch.setattr(subject, 'prerequisites', lambda: None)
    with pytest.raises(gates.DependencyMissing, match='R6_PASSIVE_NATIVE_NETWORK_REQUIRED'):
        subject.mapping()


@pytest.mark.parametrize('mutation', ['nets', 'zref', 'conductors', 'planes'])
def test_runner_preserves_frozen_legacy_boundary_invariants(tmp_path, mutation):
    subject = suite(tmp_path)
    if mutation == 'nets':
        ports = subject.layout['ports']
        ports[0]['positive_net'], ports[1]['positive_net'] = ports[1]['positive_net'], ports[0]['positive_net']
    elif mutation == 'zref':
        subject.layout['ports'][0]['zref_ohm'] = 75.
    elif mutation == 'conductors':
        subject.layout['ports'][0]['conductor_negative'] = 'route.cu_signal'
    else:
        subject.target['reference_planes'][-1]['deembed_m'] = 1e-6
    with pytest.raises(ValueError):
        gates.boundary_mapping(subject.layout)


def test_runner_rejects_onchip_plane_text_that_differs_from_aperture(tmp_path):
    layout = fixture.generate_onchip_layout()
    assert gates.boundary_mapping(layout)['ports']
    layout['target']['reference_planes'][0]['plane'] = 'different physical aperture'
    with pytest.raises(ValueError, match='physical apertures'):
        gates.boundary_mapping(layout)


@pytest.mark.parametrize('mutation', ['foreign_source', 'no_native_receipt', 'wrong_map', 'missing_network'])
def test_mapping_refuses_unbound_network_or_export(tmp_path, monkeypatch, mutation):
    subject = suite(tmp_path)
    network, mapping, passive, exports = passive_control(subject, tmp_path)
    monkeypatch.setattr(subject, 'physical', lambda: None)
    monkeypatch.setattr(subject, 'prerequisites', lambda: None)
    if mutation == 'foreign_source':
        data = json.loads(Path(passive['networks'][0]).read_text())
        data['provenance']['source_engine'] = 'synthetic-other'
        gates.save(passive['networks'][0], data)
    elif mutation == 'no_native_receipt':
        passive['native_receipts'] = []
    elif mutation == 'wrong_map':
        mapping['port_to_nodes'][mapping['ports'][0]][0] = 'different_net'
        gates.save(exports['port_mapping'], mapping)
    else:
        passive['networks'] = []
    with pytest.raises((gates.DependencyMissing, ValueError)):
        subject.mapping()


def test_formal_requires_evidence_before_writing(tmp_path):
    with pytest.raises(gates.DependencyMissing, match='FORMAL_R6_EVIDENCE_REQUIRED'):
        gates.run(tmp_path/'runs', formal=True)
    assert not (tmp_path/'runs').exists()


@pytest.mark.parametrize('missing', [('R2',), ('G-XCHECK',), ('rf_device',),
                                    ('R2', 'G-XCHECK', 'rf_device')])
def test_formal_blocked_prerequisites_never_reach_writer(tmp_path, monkeypatch, missing):
    evidence, _, _ = retained_evidence(tmp_path)
    written = []
    status = accepted_status()
    for gate in missing:
        status['gates'].pop(gate, None)
    if 'rf_device' in missing:
        admitted = gates.admitted_device
        monkeypatch.setattr(gates, 'admitted_device',
                            lambda pdk, target: admitted({'rf_admissions': []}, target))
    fake_writer(monkeypatch, written, status)
    with pytest.raises(gates.DependencyMissing) as exc:
        gates.run(tmp_path/'runs', evidence=evidence, formal=True)
    names = {'R2': 'R2_PASS_REQUIRED', 'G-XCHECK': 'G-XCHECK_ACCEPTED_ARTIFACT_REQUIRED',
             'rf_device': 'RF_DEVICE_ADMISSION_REQUIRED'}
    assert {reason.strip().partition(':')[0] for reason in str(exc.value).split(';')} == {
        names[gate] for gate in missing}
    assert not written


def test_formal_physical_blockers_never_reach_writer(tmp_path, monkeypatch):
    from ast import literal_eval
    evidence, _, layout = retained_evidence(tmp_path)
    written = []
    fake_writer(monkeypatch, written)
    with pytest.raises(gates.DependencyMissing, match='PHYSICAL_STACK_AND_TRANSITION_REQUIRED') as exc:
        gates.run(tmp_path/'runs', evidence=evidence, formal=True)
    observed = literal_eval(str(exc.value).partition(': ')[2])
    assert observed['status'] == 'blocked'
    assert set(observed['reasons']) == set(layout['target']['physical_admission']['reasons'])
    assert not written


def test_formal_destination_is_fixed_and_cli_exposes_mode(tmp_path, monkeypatch):
    evidence, _, _ = retained_evidence(tmp_path)
    written = []
    fake_writer(monkeypatch, written)
    monkeypatch.setattr(gates.R6Suite, 'prerequisites', lambda self: None)
    monkeypatch.setattr(gates.R6Suite, 'physical', lambda self: None)
    monkeypatch.setattr(gates.R6Suite, 'layout_sealed', lambda self: (True, 'synthetic control', {}))
    gates.run(tmp_path/'runs', evidence=evidence, formal=True)
    assert written == [gates.REPO/'tmp/harp/handover/artifacts']
    observed = {}
    def run(out, **kwargs):
        observed.update(kwargs)
        return None, type('Result', (), {'checks': [{'status': 'pass'}]})()
    monkeypatch.setattr(gates, 'run', run)
    monkeypatch.setattr(gates.sys, 'argv', ['gates_r6', '--formal', '--evidence', str(evidence)])
    assert gates.main() == 0
    assert observed['formal'] is True


def test_formal_rejects_cost_probe(tmp_path):
    evidence, _, _ = retained_evidence(tmp_path)
    with pytest.raises(ValueError, match='cost probe'):
        gates.run(tmp_path/'runs', evidence=evidence, formal=True, probe=True)


def near_zero_networks(subject, tmp_path):
    network, _, _, _ = passive_control(subject, tmp_path)
    reference = network.scattering.copy()
    reference[0, 0, 0] = .001j
    actual = reference.copy()
    actual[0, 0, 0] += .04
    def make(s):
        return NetworkData(network.frequency_hz, s, network.ports, network.reference_ohms,
            reference_plane=network.reference_plane, provenance=network.provenance)
    left, right = make(actual), make(reference)
    row = {'engine': 'HFSS', 'harp_network': 'harp', 'reference_network': 'reference',
           'independent_geometry_port_audit': True,
           'near_zero_exceptions': [{'frequency_hz': float(network.frequency_hz[0]),
               'out_port': network.ports[0], 'in_port': network.ports[0],
               'magnitude': .001, 'threshold': .002}]}
    subject.receipt = lambda section: row
    subject.native_receipts = lambda *args: None
    subject.passive_network = lambda path, row: {'harp': left, 'reference': right}[path]
    return left, right, row, make


def test_near_zero_exception_is_reported_and_scoped_to_exact_sample(tmp_path):
    subject = suite(tmp_path)
    left, right, row, make = near_zero_networks(subject, tmp_path)
    value, detail, _ = subject.independent()
    assert value == 0.
    metrics = json.loads(detail)
    assert metrics['full_max_complex_s_delta'] == pytest.approx(.04)
    assert metrics['near_zero_exceptions'][0]['frequency_hz'] == left.frequency_hz[0]
    assert metrics['near_zero_exceptions'][0]['magnitude'] == .001
    assert metrics['near_zero_exceptions'][0]['threshold'] == .002
    # Another port at the listed frequency is still compared.
    changed = left.scattering.copy(); changed[0, 1, 1] += .03
    subject.passive_network = lambda path, row: make(changed) if path == 'harp' else right
    assert subject.independent()[0] == pytest.approx(.03)
    # The same port pair at an unlisted frequency is still compared.
    changed = left.scattering.copy(); changed[1, 0, 0] += .035
    subject.passive_network = lambda path, row: make(changed) if path == 'harp' else right
    assert subject.independent()[0] == pytest.approx(.035)
    row['near_zero_exceptions'] = []
    assert subject.independent()[0] == pytest.approx(.04)


@pytest.mark.parametrize('mutation', ['off_grid', 'wrong_magnitude', 'not_near_zero',
    'large_threshold', 'negative_threshold', 'nan', 'bool', 'wrong_port', 'missing_port', 'duplicate'])
def test_invalid_near_zero_exceptions_fail_closed(tmp_path, mutation):
    subject = suite(tmp_path)
    _, _, row, _ = near_zero_networks(subject, tmp_path)
    item = row['near_zero_exceptions'][0]
    if mutation == 'off_grid': item['frequency_hz'] += 1.
    elif mutation == 'wrong_magnitude': item['magnitude'] = 0.
    elif mutation == 'not_near_zero': item['threshold'] = .0005
    elif mutation == 'large_threshold': item['threshold'] = 1.
    elif mutation == 'negative_threshold': item['threshold'] = -.002
    elif mutation == 'nan': item['threshold'] = float('nan')
    elif mutation == 'bool': item['magnitude'] = True
    elif mutation == 'wrong_port': item['out_port'] = 'unknown'
    elif mutation == 'missing_port': item.pop('in_port')
    else: row['near_zero_exceptions'].append(deepcopy(item))
    with pytest.raises(ValueError, match='near.zero'):
        subject.independent()


def test_each_check_retains_a_specific_raw_receipt_and_boolean_units(tmp_path):
    subject = suite(tmp_path, {'gates': {}})
    subject.execute()
    for row in subject.checks:
        assert row['raw']
        paths = [gates.REPO/Path(p) for p in row['raw']]
        assert all(p.is_file() for p in paths)
        receipt = next(p for p in paths if p.name == row['id']+'.json')
        assert json.loads(receipt.read_text())['check']['status'] == row['status']
        if row['comparator'] == 'bool':
            assert row['units'] == 'boolean'
