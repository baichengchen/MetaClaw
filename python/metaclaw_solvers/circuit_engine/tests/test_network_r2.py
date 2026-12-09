"""Network-file convention, axis and corruption controls; no native jobs."""
from dataclasses import replace
from decimal import localcontext
import json

import numpy as np
import pytest

from metaclaw_solvers.circuit_engine.network import NetworkData, read_network, write_network


def fixture():
    s = np.array([[[.17+.03j, .12-.04j], [.13-.02j, -.22+.07j]],
                  [[.18-.06j, .11-.08j], [.15-.03j, -.19+.09j]]], dtype=np.complex128)
    return NetworkData(np.array([1e9, 3e9]), s, ('feed-left', 'feed-right'),
        np.array([37., 83.]), reference_plane=('gap-left', 'gap-right'),
        provenance={'source_engine': 'analytic-test', 'analysis_mode': 'complex-ac',
                    'identity': {'geometry': 'two-distinct-ports', 'source_paths': ['fixture']}})


@pytest.mark.parametrize('unit', ['Hz', 'kHz', 'MHz', 'GHz'])
def test_network_roundtrip_exact_s_and_metadata(tmp_path, unit):
    source = replace(fixture(), frequency_unit=unit)
    path = write_network(tmp_path/'passive.network.json', source)
    restored = read_network(path)
    assert np.array_equal(restored.scattering, source.scattering)
    assert np.array_equal(restored.frequency_hz, source.frequency_hz)
    assert np.array_equal(restored.reference_ohms, source.reference_ohms)
    assert restored.ports == source.ports
    assert restored.reference_plane == source.reference_plane
    assert restored.frequency_unit == unit
    assert restored.wave_convention == source.wave_convention
    assert restored.provenance == source.provenance
    row = json.loads(path.read_text())
    assert isinstance(row['frequency'][0], str)
    assert float(row['frequency'][0]) == 1e9/({'Hz': 1., 'kHz': 1e3, 'MHz': 1e6, 'GHz': 1e9}[unit])


@pytest.mark.parametrize('unit', ['Hz', 'kHz', 'MHz', 'GHz'])
def test_off_integer_frequency_grid_roundtrip_is_exact(tmp_path, unit):
    frequency = np.nextafter(np.array([1e9, 3e9]), np.inf)
    source = replace(fixture(), frequency_hz=frequency, frequency_unit=unit)
    # A low caller precision must not round either conversion.
    with localcontext() as context:
        context.prec = 2
        restored = read_network(write_network(tmp_path/'off-grid.json', source))
    assert np.array_equal(restored.frequency_hz, source.frequency_hz)
    assert np.array_equal(restored.scattering, source.scattering)


def test_permutation_reorders_every_port_axis_and_metadata():
    source = fixture()
    permuted = source.permuted((1, 0))
    np.testing.assert_array_equal(permuted.scattering[:, 0, 1], source.scattering[:, 1, 0])
    np.testing.assert_array_equal(permuted.reference_ohms, [83., 37.])
    assert permuted.ports == ('feed-right', 'feed-left')
    assert permuted.reference_plane == ('gap-right', 'gap-left')
    np.testing.assert_array_equal(permuted.permuted(source.ports).scattering, source.scattering)
    # Unequal off-diagonal entries prove a one-axis-only mutation is observable.
    assert not np.array_equal(source.scattering, source.scattering[:, (1, 0), :])


@pytest.mark.parametrize('order', [(0, 0), (0,), (False, True), (0., 1.), ('feed-left', 'unknown')])
def test_bad_permutations_reject(order):
    with pytest.raises(ValueError, match='permutation'):
        fixture().permuted(order)


@pytest.mark.parametrize('mutation', [
    {'frequency_hz': [3e9, 1e9]}, {'frequency_hz': [1e9, 1e9]}, {'frequency_hz': [0., 1e9]},
    {'frequency_hz': [1e9+1j, 3e9]}, {'frequency_unit': 'furlong'},
    {'ports': ('same', 'same')}, {'ports': 'ab'}, {'reference_plane': ()},
    {'reference_ohms': [0., 50.]}, {'reference_ohms': [50.+1j, 50.]},
    {'reference_ohms': [50.]}, {'scattering': np.zeros((2, 2))},
    {'scattering': np.full((2, 2, 2), np.nan)}, {'wave_convention': 'pseudo-wave:-jwt'},
    {'provenance': {}}, {'provenance': {'nonfinite': np.inf}},
])
def test_invalid_network_contract_rejects(mutation):
    with pytest.raises(ValueError):
        replace(fixture(), **mutation)


@pytest.mark.parametrize('field,value', [
    ('schema', 'future/99'), ('parameter_type', 'Y'), ('frequency_unit', 'seconds'),
    ('wave_convention', 'power-rms:-jwt'), ('scattering_imag', [[[0.]]]),
    ('reference_ohms', [50., -50.]), ('ports', ['same', 'same']),
    ('frequency', [1., 3.]), ('frequency', ['nan', '3']),
    ('frequency', ['not-a-number', '3'])])
def test_file_corruption_rejects(tmp_path, field, value):
    path = write_network(tmp_path/'network.json', fixture())
    row = json.loads(path.read_text())
    row[field] = value
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError):
        read_network(path)


def test_missing_unknown_duplicate_nonfinite_file_fields_reject(tmp_path):
    path = write_network(tmp_path/'network.json', fixture())
    original = path.read_text()
    row = json.loads(original)
    del row['reference_plane']
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match='fields'):
        read_network(path)
    row = json.loads(original)
    row['unexpected'] = True
    path.write_text(json.dumps(row))
    with pytest.raises(ValueError, match='fields'):
        read_network(path)
    path.write_text(original.replace('"parameter_type": "S",', '"parameter_type": "S", "parameter_type": "Y",'))
    with pytest.raises(ValueError, match='duplicate'):
        read_network(path)
    path.write_text(original.replace('37.0', 'NaN'))
    with pytest.raises(ValueError, match='nonfinite'):
        read_network(path)


def test_inputs_and_provenance_are_copied_and_frozen():
    source = fixture()
    external = np.array(source.scattering)
    provenance = {'nested': {'source': ['original']}}
    frozen = replace(source, scattering=external, provenance=provenance)
    external[:] = 0.
    provenance['nested']['source'][0] = 'mutated'
    np.testing.assert_array_equal(frozen.scattering, source.scattering)
    assert frozen.provenance['nested']['source'] == ('original',)
    with pytest.raises(ValueError):
        frozen.scattering[0, 0, 0] = 0.
    with pytest.raises(TypeError):
        frozen.provenance['nested']['source'] = 'mutated'
