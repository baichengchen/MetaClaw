"""Native retained plane-wave replay plus source/persistence corruption checks."""
from hashlib import sha256
from pathlib import Path
import json
import zipfile

import pytest
from simulation.adapters.hfss_construction.saved_plane_wave import verify_saved_plane_wave

FIXTURE = Path(__file__).parent / 'fixtures/saved-plane-wave-v1.zip'
CASES = ['18951d6012a1', '54ff2a07257d']


def data(case=CASES[1]):
    assert sha256(FIXTURE.read_bytes()).hexdigest() == '2be46b589ddd6ddd132945fbe5baf1e65c6de25d9770b1762ceba2a650bb2141'
    with zipfile.ZipFile(FIXTURE) as archive:
        provenance = json.loads(archive.read('provenance.json'))
        members = {name: archive.read(name) for name in provenance['members']}
        assert all(sha256(payload).hexdigest() == provenance['members'][name] for name, payload in members.items())
    source = json.loads(members[case + '/source.json'])
    job = json.loads(members[case + '/job.json'])
    return members[case + '/model.aedt'], source, job['reopened']['designs'][0]


def verify(payload, source, fresh, checksum=None):
    return verify_saved_plane_wave(payload, expected_sha256=checksum or sha256(payload).hexdigest(),
        design_name='Model', simir=source, fresh_design=fresh)


@pytest.mark.parametrize('case', CASES)
def test_actual_saved_wave_vector_origin_source_entry_and_fresh_roster(case):
    payload, source, fresh = data(case)
    result = verify(payload, source, fresh)
    assert result['saved_assignment_verified'] and result['fresh_roster_verified'] and result['native_unit_source_verified']
    assert result['native_source_entry']['Magnitude'] == '1' and result['native_source_entry']['Phase'] == '0deg'
    expected = [0, 0, -1] if case == CASES[0] else [0, 0, 1]
    assert list(map(float, result['propagation_vector_decimal'])) == expected
    assert list(map(float, result['origin_model_decimal'])) == source['excitations'][0]['waveform'].get('origin', [0, 0, 0])
    assert result['native_field_type'] == 'ScatteredFields'
    assert not result['fresh_vector_property_readback_claimed'] and not result['frequency_setup_verified']
    assert not result['native_calls'] and not result['training_admitted']


@pytest.mark.parametrize('old,new', [
    (b"EoY='1'", b"EoY='2'"), (b"kZ='1'", b"kZ='-1'"),
    (b"OriginZ='0mm'", b"OriginZ='1mm'"),
    (b'IsCartesian=true', b'IsCartesian=false'), (b'IsEvanescent=false', b'IsEvanescent=true'),
    (b'IsEllipticallyPolarized=false', b'IsEllipticallyPolarized=true'),
    (b"Magnitude='1'", b"Magnitude='2'"),
    (b", Magnitude='1', Phase='0deg')", b", Magnitude='1', Phase='90deg')"),
    (b'UseSpecifiedIncidentPower=false', b'UseSpecifiedIncidentPower=true'),
    (b'SourceEntry(ID=1', b'SourceEntry(ID=999'),
])
def test_changed_native_semantics_fail_even_with_fresh_hash(old, new):
    payload, source, fresh = data(); assert payload.count(old) == 1
    with pytest.raises(ValueError):
        verify(payload.replace(old, new), source, fresh)


@pytest.mark.parametrize('kind', ['nonunit', 'longitudinal', 'origin', 'unknown_control', 'phase', 'phase_boolean',
                                 'frame_rotation', 'frame_translation', 'fresh_roster', 'hash'])
def test_incompatible_source_or_fresh_readback_fails(kind):
    payload, source, fresh = data(); excitation = source['excitations'][0]; checksum = None
    if kind == 'nonunit': excitation['waveform']['propagation_vector'] = [0, 0, 2]
    elif kind == 'longitudinal': excitation['polarization'] = 'linear_z'
    elif kind == 'origin': excitation['waveform']['origin'] = [0, 0, 3]
    elif kind == 'unknown_control': excitation['waveform']['magnitude'] = 2
    elif kind == 'phase': excitation['phase']['value'] = 90
    elif kind == 'phase_boolean': excitation['phase']['value'] = False
    elif kind == 'frame_rotation': source['frames'][0]['transform']['rotation']['value'] = [0, 90, 0]
    elif kind == 'frame_translation': source['frames'][0]['transform']['translation'] = [0, 0, 3]
    elif kind == 'fresh_roster': fresh['excitations'] = ['another_wave', 'Plane Incident Wave']
    elif kind == 'hash': checksum = '0' * 64
    with pytest.raises(ValueError): verify(payload, source, fresh, checksum)


@pytest.mark.parametrize('spelling', ['1V_per_meter', '1.0 V/m', '1e0V_per_meter', '1.0000000000000000'])
def test_equivalent_explicit_electric_field_units_preserve_native_spelling(spelling):
    payload, source, fresh = data()
    assert payload.count(b"Magnitude='1'") == 1
    result = verify(payload.replace(b"Magnitude='1'", ("Magnitude='"+spelling+"'").encode()), source, fresh)
    assert result['native_unit_source_verified']
    assert result['native_source_entry']['Magnitude'] == spelling


@pytest.mark.parametrize('spelling', ['1.001V_per_meter', '0V/m', '2V/m', '1W', '1A/m', 'nanV/m', 'sqrt(1)'])
def test_changed_or_wrong_dimension_incident_amplitude_rejected(spelling):
    payload, source, fresh = data()
    with pytest.raises(ValueError):
        verify(payload.replace(b"Magnitude='1'", ("Magnitude='"+spelling+"'").encode()), source, fresh)
