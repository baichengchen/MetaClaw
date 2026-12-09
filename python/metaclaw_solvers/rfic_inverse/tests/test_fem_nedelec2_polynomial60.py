"""Independent bounded controls; no native solver or fitted thresholds."""
from decimal import Decimal, localcontext
from itertools import permutations
import math
import numpy as np
import pytest
from metaclaw_solvers.rfic_inverse import fem_nedelec2_60 as element
from metaclaw_solvers.rfic_inverse import fem_nedelec2_fields60 as old
from metaclaw_solvers.rfic_inverse import fem_nedelec2_polynomial60 as poly
from metaclaw_solvers.rfic_inverse.fem_nedelec2_fixture60 import positive_volume_rule

BUDGET = 2**30


def local(order=(0, 1, 2, 3)):
    x = np.array([[.1, -.2, .3], [1.4, -.1, .2], [.3, 1.2, .5], [-.1, .1, 1.7]]) * 1e-6
    return element.local_matrices(x[list(order)], frequency_hz=60e9,
        epsilon_F_m=8.8541878188e-12, mu_H_m=1.25663706127e-6, conductivity_S_m=5.8e7)


def error(a, b):
    return float(np.linalg.norm(a-b) / max(np.linalg.norm(b), 1e-300))


@pytest.mark.parametrize('order', list(permutations(range(4))))
def test_all24_orientations_original64point_field_and_energy(order):
    item = local(order)
    rng = np.random.default_rng(17)
    high = (rng.normal(size=(1, 32, 3)) + 1j*rng.normal(size=(1, 32, 3))).astype(complex)
    low = (rng.normal(size=high.shape) + 1j*rng.normal(size=high.shape)) * 2**-53
    points, weights = positive_volume_rule()
    record = poly.build([item], high, low, memory_budget_bytes=BUDGET)
    actual = poly.evaluate(record, points, memory_budget_bytes=BUDGET)
    prior = old.observe_local_pair(item, high[0], low[0], points, memory_budget_bytes=BUDGET)
    integral = poly.squared_integrals(record, np.array([abs(item['det_J'])]), memory_budget_bytes=BUDGET)
    for name, prior_name in [('E', 'E_V_m'), ('H_auxiliary', 'H_auxiliary_A_m'), ('H_integer_curl', 'H_integer_curl_A_m')]:
        assert error(actual[name][0], prior[prior_name]) < 1e-10
        independent = item['volume_m3'] * np.einsum('q,qcs->s', weights, abs(prior[prior_name])**2)
        assert error(integral[name][0], independent) < 1e-10
    assert record['actual_auxiliary_preserved'] and not record['physical_qualification']


def test_complete17columns_coherent_complex_and_per_cell_points():
    items = [local(), local((1, 0, 2, 3))]
    rng = np.random.default_rng(42)
    h = (rng.normal(size=(2, 32, 17)) + 1j*rng.normal(size=(2, 32, 17))).astype(complex)
    l = h * 2**-54
    h[:, :, 16] = (h[:, :, 0]+1j*h[:, :, 15])/2
    l[:, :, 16] = (l[:, :, 0]+1j*l[:, :, 15])/2
    record = poly.build(items, h, l, memory_budget_bytes=BUDGET)
    points = np.array([[[.1, .2, .3], [.2, .1, .1]], [[.2, .3, .1], [0., 0., 0.]]])
    result = poly.evaluate(record, points, memory_budget_bytes=BUDGET)
    for index, item in enumerate(items):
        original = old.observe_local_pair(item, h[index], l[index], points[index], memory_budget_bytes=BUDGET)
        for a, b in [('E', 'E_V_m'), ('H_auxiliary', 'H_auxiliary_A_m'), ('H_integer_curl', 'H_integer_curl_A_m')]:
            assert result[a].shape == (2, 2, 3, 17)
            assert error(result[a][index], original[b]) < 1e-10
            assert error(result[a][index, ..., 16], (result[a][index, ..., 0]+1j*result[a][index, ..., 15])/2) < 1e-10


def test_large_quadratic_gradient_keeps_low_curl_and_actual_auxiliary_separate():
    item = local((3, 0, 1, 2))
    h = np.zeros((1, 32, 1), complex); l = h.copy()
    gradient = np.asarray(element.reference_element().gradient_P2_moments, dtype=float)[:, 4]
    h[0, :20, 0] = 6 * gradient * 2**50
    l[0, 0, 0] = .125+.25j
    record = poly.build([item], h, l, memory_budget_bytes=BUDGET)
    ch = record['H_integer_curl_high'][0, ..., 0]
    cl = record['H_integer_curl_low'][0, ..., 0]
    expected = np.empty((4, 3), complex)
    d = np.asarray(item['integer_curl'])
    scales = np.asarray(element.reference_element().curl_row_scales)
    matrix = 1j/(2*math.pi*item['frequency_hz']*item['mu_H_m'])*item['J']/item['det_J']
    with localcontext() as ctx:
        ctx.prec = 100
        curls = []
        for row in d:
            parts = []
            for part in ('real', 'imag'):
                parts.append(sum(Decimal(int(a))*(Decimal(float(getattr(h[0, j, 0], part)))+
                    Decimal(float(getattr(l[0, j, 0], part)))) for j, a in enumerate(row)))
            curls.append(parts)
        for v in range(4):
            for a in range(3):
                re = Decimal(0); im = Decimal(0)
                for b in range(3):
                    coefficient = matrix[a, b] / scales[3*v+b]
                    rr, ii = curls[3*v+b]
                    re += Decimal(float(coefficient.real))*rr - Decimal(float(coefficient.imag))*ii
                    im += Decimal(float(coefficient.real))*ii + Decimal(float(coefficient.imag))*rr
                expected[v, a] = complex(float(re), float(im))
    assert error(ch+cl, expected) < 5e-14
    assert np.linalg.norm(expected) > 0
    assert np.count_nonzero(record['H_auxiliary_high']) == 0
    assert np.count_nonzero(record['H_auxiliary_low']) == 0
    collapsed = poly.build([item], h+l, np.zeros_like(l), memory_budget_bytes=BUDGET)
    assert error(collapsed['H_integer_curl_high'][0, ..., 0]+collapsed['H_integer_curl_low'][0, ..., 0], expected) > .01


def test_exact_complex_quadratic_monomial_integrals_independent_factorials():
    item = local(); z = np.zeros((1, 32, 1), complex)
    record = poly.build([item], z, z, memory_budget_bytes=BUDGET)
    record['E_high'][0, 4, 0, 0] = 2+3j  # x²
    record['E_low'][0, 4, 0, 0] = 2**-50*(1-2j)
    record['H_auxiliary_high'][0, :, 1, 0] = 1+2j  # constant affine field
    record['H_integer_curl_high'][0, 1, 2, 0] = 3-4j  # lambda1=x
    det = np.array([2.])
    values = poly.squared_integrals(record, det, memory_budget_bytes=BUDGET)
    c = (2+3j)+2**-50*(1-2j)
    assert values['E'][0, 0] == pytest.approx(2*abs(c)**2*math.factorial(4)/math.factorial(7), rel=1e-14)
    assert values['H_auxiliary'][0, 0] == pytest.approx(2*5/6, rel=1e-14)
    assert values['H_integer_curl'][0, 0] == pytest.approx(2*25*math.factorial(2)/math.factorial(5), rel=1e-14)


def test_local_coefficient_mutation_rejected():
    item = local(); item['mass'] = item['mass'].copy(); item['mass'][0, 0] *= 2
    z = np.zeros((1, 32, 1), complex)
    with pytest.raises(ValueError, match='binding changed'):
        poly.build([item], z, z, memory_budget_bytes=BUDGET)


def test_backend_must_be_explicit_compiled_instance():
    item = local(); z = np.zeros((1, 32, 1), complex)
    with pytest.raises(ValueError, match='Explicit compiled'):
        poly.build([item], z, z, memory_budget_bytes=BUDGET, paired_backend=lambda: None)
    record = poly.build([item], z, z, memory_budget_bytes=BUDGET)
    with pytest.raises(ValueError, match='Explicit compiled'):
        poly.squared_integrals(record, np.array([abs(item['det_J'])]),
                               memory_budget_bytes=BUDGET, paired_backend='auto')


def test_budget_rejects_before_state_scan(monkeypatch):
    item = local(); z = np.zeros((1, 32, 17), complex)
    def no_scan(*a, **k):
        raise AssertionError('scan before admission')
    monkeypatch.setattr(np, 'isfinite', no_scan)
    with pytest.raises(MemoryError):
        poly.build([item], z, z, memory_budget_bytes=64)


@pytest.mark.parametrize('change', ['basis', 'missing_low', 'real', 'nonfinite', 'bad_points', 'negative_determinant'])
def test_public_reconstruction_rejects_bad_contract(change):
    item = local(); z = np.zeros((1, 32, 1), complex)
    record = poly.build([item], z, z, memory_budget_bytes=BUDGET)
    points = np.array([[.1, .1, .1]])
    if change == 'basis': record['monomials'] = tuple(reversed(element.MONOMIALS))
    if change == 'missing_low': del record['E_low']
    if change == 'real': record['E_high'] = record['E_high'].real
    if change == 'nonfinite': record['E_high'][0, 0, 0, 0] = np.inf
    if change == 'bad_points': points[0, 0] = 2
    with pytest.raises(ValueError):
        if change == 'negative_determinant':
            poly.squared_integrals(record, np.array([-1.]), memory_budget_bytes=BUDGET)
        else:
            poly.evaluate(record, points, memory_budget_bytes=BUDGET)
