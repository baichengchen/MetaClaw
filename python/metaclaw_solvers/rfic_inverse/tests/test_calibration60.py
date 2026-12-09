import numpy as np
import pytest

from metaclaw_solvers.rfic_inverse.calibration60 import (
    comparison_metrics, exact_frequency_indices, open_short_deembed,
    read_mdm, s_parameters, select_bias, s_to_y, y_to_s,
    differential_device_basis, terminate_bulk_for_screen,
)


def test_nonreciprocal_matrix_roundtrip_and_column_roster():
    y = np.array([[[.01+.002j, -.001j], [.3-.01j, .002+.003j]]])
    s = y_to_s(y, reference_ohm=50)
    assert np.allclose(s_to_y(s, reference_ohm=50), y, rtol=1e-13, atol=1e-15)
    db = dict(columns={f'{p}:S_deemb({i+1},{j+1})': getattr(s[:, i, j], part)
                       for i in range(2) for j in range(2)
                       for p, part in [('R', 'real'), ('I', 'imag')]})
    assert np.array_equal(s_parameters(db), s)


def test_known_shunt_then_series_dummy_recovers_device():
    y = np.array([[[.02+.001j, -.004j], [.2-.003j, .01+.004j]]])
    yo = np.array([[[.001j, -.0001j], [-.0001j, .002j]]])
    zseries = np.array([[[2+.4j, .1j], [.1j, 3+.2j]]])
    raw = yo + np.linalg.inv(np.linalg.inv(y) + zseries)
    short = yo + np.linalg.inv(zseries)
    convert = lambda v: y_to_s(v, reference_ohm=50)
    got = open_short_deembed(convert(raw), convert(yo), convert(short), reference_ohm=50)
    assert np.allclose(got, convert(y), atol=1e-13, rtol=1e-13)


@pytest.mark.parametrize('reference', [0, -1, float('nan'), True])
def test_reference_must_be_explicit_positive_real(reference):
    with pytest.raises(ValueError):
        y_to_s(np.eye(2), reference_ohm=reference)


def test_no_frequency_interpolation_or_duplicates():
    assert list(exact_frequency_indices([1e8, 2e8, 3e8], [1e8, 3e8])) == [0, 2]
    for native, measured in [([1e8, 3e8], [2e8]), ([1e8, 1e8], [1e8]), ([1e8], [0])]:
        with pytest.raises(ValueError):
            exact_frequency_indices(native, measured)


def test_metrics_preserve_all_entries_and_do_not_assign_pass():
    measured = np.ones((3, 2, 2), dtype=complex)
    predicted = measured.copy()
    predicted[1, 0, 1] += .125j
    metrics = comparison_metrics(predicted, measured)
    assert metrics['max_abs_complex_S'] == .125
    assert metrics['max_abs_complex_by_entry'][0][1] == .125
    assert metrics['scientific_accuracy_pass'] is None
    assert metrics['max_abs_S21_gain_error_dB'] == 0


def _mdm():
    return '''BEGIN_HEADER
 freq F LIST 1 2 100000000 200000000
 TEMP "27"
END_HEADER
BEGIN_DB
 ICCAP_VAR vc 1.2
 ICCAP_VAR vb .85
 ICCAP_VAR ve 0
 ICCAP_VAR vs 0
 #freq ic ib
 100000000 .003 .00001
 200000000 .003 .00001
END_DB
'''


def test_mdm_exact_bias_and_frequency_read(tmp_path):
    p = tmp_path / 'measured.mdm'
    p.write_text(_mdm())
    data = read_mdm(p)
    assert data['metadata']['TEMP'] == '27'
    assert select_bias(data, vc=1.2, vb=.85)['columns']['ic'][0] == .003
    with pytest.raises(ValueError, match='Exactly one'):
        select_bias(data, vc=1.2, vb=.86)


@pytest.mark.parametrize('mutation', [
    lambda x: x.replace('END_DB', ''),
    lambda x: x.replace('200000000 .003', '250000000 .003'),
    lambda x: x.replace('200000000 .003 .00001', ''),
    lambda x: x.replace('.003 .00001', 'nan .00001'),
    lambda x: x.replace('#freq ic ib', '#freq ic ic'),
])
def test_mdm_rejects_incomplete_or_corrupt_measurements(tmp_path, mutation):
    p = tmp_path / 'bad.mdm'
    p.write_text(mutation(_mdm()))
    with pytest.raises(ValueError):
        read_mdm(p)


def _floating_y():
    # Independent physical branch stamp, deliberately nonzero shared return.
    y = np.zeros((1, 4, 4), complex)
    for a, b, g in [(0, 1, .01), (0, 2, .02), (1, 2, .04), (0, 3, .03j), (2, 3, .01+.01j)]:
        y[0, a, a] += g; y[0, b, b] += g
        y[0, a, b] -= g; y[0, b, a] -= g
    return y


def test_differential_basis_conserves_full_terminal_currents_and_common_voltage():
    y = _floating_y()
    v = np.array([1+.2j, .5-.1j, -.3+.2j, .1-.2j])
    actual = y[0] @ v
    retained = [0, 1, 3]
    reduced = differential_device_basis(y)[0] @ (v[retained] - v[2])
    assert np.allclose(reduced, actual[retained], atol=1e-17)
    assert abs(actual[2] + reduced.sum()) < 1e-17


@pytest.mark.parametrize('axis', [0, 1])
def test_basis_rejects_nonconserving_or_nongauge_network(axis):
    y = _floating_y()
    if axis == 0: y[0, 0, 0] += .1; y[0, 0, 1] -= .1
    else: y[0, 0, 0] += .1; y[0, 1, 0] -= .1
    with pytest.raises(ValueError): differential_device_basis(y)


def test_bulk_termination_matches_full_node_solution_and_does_not_ground_bn():
    y = _floating_y(); load = np.array([.007+.005j]); vbc = np.array([.8-.1j, .2+.4j])
    vb, vc = vbc
    vbn = -(y[0, 3, 0]*vc + y[0, 3, 1]*vb)/(y[0, 3, 3] + load[0])
    actual = y[0] @ np.array([vc,vb,0,vbn])
    reduced = terminate_bulk_for_screen(y, load)[0] @ vbc
    assert np.allclose(reduced,actual[[1,0]],atol=1e-17)
    assert not np.allclose(terminate_bulk_for_screen(y, load), y[:, [1,0]][:,:,[1,0]])
