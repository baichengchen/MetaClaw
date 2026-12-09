"""Retained native history with explicit semantic-corruption regressions."""
from hashlib import sha256
from pathlib import Path
import json
import zipfile

import pytest
from simulation.adapters.hfss_construction.saved_port_contact import verify_wave_port_edge_centers

FIXTURE = Path(__file__).parent / 'fixtures/saved-port-contact-v1.zip'


def data():
    assert sha256(FIXTURE.read_bytes()).hexdigest() == '3a244d2e464f2f582c8aebf8fe2e6de16bd51f8bc51763688c181316576b8f5b'
    with zipfile.ZipFile(FIXTURE) as archive:
        provenance = json.loads(archive.read('provenance.json'))
        members = {name: archive.read(name) for name in provenance['members']}
        assert all(sha256(raw).hexdigest() == provenance['members'][name] for name, raw in members.items())
    return members['model.aedt'], json.loads(members['source.json']), json.loads(members['job.json'])['reopened']['designs'][0]


def verify(payload, source, fresh, port='P1', digest=None):
    return verify_wave_port_edge_centers(payload, expected_sha256=digest or sha256(payload).hexdigest(),
        design_name='Model', simir=source, excitation_id=port, fresh_design=fresh)


@pytest.mark.parametrize('port', ['P1', 'P2'])
def test_retained_wave_line_contacts_signal_box_and_reference_through_sheet_edge(port):
    result = verify(*data(), port=port)
    assert result['geometric_contacts_verified'] and result['line_order_preserved']
    assert [row['contact_role'] for row in result['checks']] == ['signal', 'reference']
    assert [row['edge_owner_role'] for row in result['checks']] == ['signal', 'sheet']
    assert not result['electrical_mode_verified'] and not result['training_admitted'] and not result['native_calls']


@pytest.mark.parametrize('old,new', [
    (b"PositionType='EdgeCenter'", b"PositionType='OnEdge'"),
    (b'ParentObjectID=64', b'ParentObjectID=999999'),
    (b"XSize='50mm'", b"XSize='51mm'"),
    (b'EdgeMidPoint(0, 0, 0.2)', b'EdgeMidPoint(0, 0, 0.21)'),
    (b"Name='microstrip'", b"Name='unrelated'"),
    (b'UseIntLine=true', b'UseIntLine=false'),
])
def test_changed_geometry_or_endpoint_semantics_fail_even_with_new_file_hash(old, new):
    payload, source, fresh = data()
    assert old in payload
    with pytest.raises((ValueError, KeyError)):
        verify(payload.replace(old, new), source, fresh)


@pytest.mark.parametrize('change', ['shorted_roles', 'floating_line', 'wrong_material', 'rotated', 'fresh_bounds', 'hash'])
def test_unbound_or_physically_different_source_contacts_remain_held(change):
    payload, source, fresh = data()
    wave = source['excitations'][0]['waveform']
    if change == 'shorted_roles': wave['signal_node'] = wave['reference_node']
    if change == 'floating_line': wave['integration_line']['start'] = [0, 0, .1]
    if change == 'wrong_material': fresh['objects']['microstrip']['material'] = 'vacuum'
    if change == 'rotated': source['frames'][0]['transform']['rotation']['value'] = [0, 45, 0]
    if change == 'fresh_bounds': fresh['objects']['microstrip']['bounds'][2] = '.19'
    with pytest.raises(ValueError):
        verify(payload, source, fresh, digest='0' * 64 if change == 'hash' else None)
