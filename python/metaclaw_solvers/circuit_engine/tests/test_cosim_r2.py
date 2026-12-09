from dataclasses import replace
import numpy as np
import pytest

from metaclaw_solvers.circuit_engine.cosim import (
    PassiveEMBlock, ExactACRunner, EMBlockCache, scattering_to_admittance,
)
from metaclaw_solvers.circuit_engine.contracts import NGSPICE
from metaclaw_solvers.circuit_engine.netlist import Device, Netlist
from metaclaw_solvers.circuit_engine.network import NetworkData


def network(y=None):
    y = np.array([[.025+.012j, -.008-.004j], [-.008-.004j, .018-.006j]]) if y is None else np.asarray(y)
    z = np.array([37., 83.]); d = np.sqrt(z)
    normalized = d[:, None]*y*d[None, :]
    eye = np.eye(2)
    s = np.linalg.solve((eye+normalized).T, (eye-normalized).T).T
    return NetworkData(np.array([1e9]), s[None], ('input', 'output'), z,
        reference_plane=('fixture input', 'fixture output'),
        provenance={'source_engine': 'analytic', 'geometry': {'type': 'two-port'}})


def block(n=None, **kwargs):
    return PassiveEMBlock(network() if n is None else n,
        {'input': ('in', '0'), 'output': ('out', '0')}, 'test-geometry-v1', **kwargs)


def host(dc=0.):
    return Netlist('Exact AC controlled stamp test', ('src', 'in', 'out'), (
        Device('VS', ('src', '0'), dc=dc, ac=(1., 0.)),
        Device('RS', ('src', 'in'), value=50.), Device('RL', ('out', '0'), value=70.)))


def test_admittance_unequal_reference_and_convention_negative():
    expected = np.array([[.025+.012j, -.008-.004j], [-.008-.004j, .018-.006j]])
    actual = scattering_to_admittance(network().scattering[0], network().reference_ohms)
    np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=1e-16)
    assert np.max(abs(actual-scattering_to_admittance(network().scattering[0], [50., 50.]))) > .001
    with pytest.raises(ValueError, match='ill conditioned'):
        scattering_to_admittance(-np.eye(2), [50., 50.])
    with pytest.raises(ValueError, match='Real positive'):
        scattering_to_admittance(network().scattering[0], [37.+1j, 83.])


@pytest.mark.parametrize('z', [50., 1e200, 1e-200, np.finfo(np.float64).max,
                             np.finfo(np.float64).tiny])
def test_admittance_extreme_finite_reference_and_stamp(z):
    n = NetworkData([1e9], [[[0.]]], ('p',), [z], reference_plane=('plane',),
                    provenance={'source_engine': 'analytic'})
    b = PassiveEMBlock(n, {'p': ('in', '0')}, 'matched-one-port')
    actual = b.admittance(1e9)
    assert np.isfinite(actual).all()
    np.testing.assert_allclose(actual, [[1/z]], rtol=1e-15, atol=0.)
    cards = b.stamp(1e9)
    assert len(cards) == 1 and cards[0].startswith('Gem0_0_0 in 0 in 0 ')
    np.testing.assert_allclose(float(cards[0].split()[-1]), 1/z, rtol=1e-15, atol=0.)


def test_admittance_extreme_unequal_references_scale_both_axes():
    coupling = .1
    s = np.array([[0., coupling], [coupling, 0.]])
    diagonal = (1+coupling**2)/(1-coupling**2)
    off_diagonal = -2*coupling/(1-coupling**2)
    expected = np.array([[diagonal*1e-200, off_diagonal],
                         [off_diagonal, diagonal*1e200]])
    actual = scattering_to_admittance(s, [1e200, 1e-200])
    np.testing.assert_allclose(actual, expected, rtol=1e-15, atol=0.)
    np.testing.assert_allclose(scattering_to_admittance(s, [1e-200, 1e200]),
                               expected[::-1, ::-1], rtol=1e-15, atol=0.)


def test_nonfinite_transformed_admittance_refused_at_admission():
    z = 1e-320
    with pytest.raises(ValueError, match='[Ff]inite.*admittance'):
        scattering_to_admittance([[0.]], [z])
    n = NetworkData([1e9], [[[0.]]], ('p',), [z], reference_plane=('plane',),
                    provenance={'source_engine': 'analytic'})
    with pytest.raises(ValueError, match='[Ff]inite.*admittance'):
        PassiveEMBlock(n, {'p': ('in', '0')}, 'unrepresentable-one-port')


def test_import_rejects_active_nonreciprocal_and_bad_map():
    n = network()
    with pytest.raises(ValueError, match='Nonpassive'):
        block(replace(n, scattering=np.array([[[1.000001, 0.], [0., .5]]])))
    with pytest.raises(ValueError, match='reciprocal'):
        block(replace(n, scattering=np.array([[[.1, .2], [.1, .1]]])))
    with pytest.raises(ValueError, match='exact named'):
        PassiveEMBlock(n, {'input': ('in', '0')}, 'geometry')
    with pytest.raises(ValueError, match='distinct safe'):
        PassiveEMBlock(n, {'input': ('in', '0'), 'output': ('out', 'OUT')}, 'geometry')


def test_sample_domain_identity_and_geometry_invalidation():
    b = block()
    for f in (1., 0.9e9, 1e9+1., 2e9):
        with pytest.raises(ValueError, match='exactly match'):
            b.admittance(f)
    assert b.identity == block().identity
    assert b.identity != replace(b, geometry_identity='changed physical geometry').identity
    assert b.identity != replace(b, network=replace(b.network, reference_plane=('moved', 'fixture output'))).identity
    assert b.identity != replace(b, network=network(np.array([[.03+.012j, -.008-.004j], [-.008-.004j, .018-.006j]]))).identity
    with pytest.raises(TypeError):
        b.port_to_nodes['input'] = ('out', '0')
    cache = EMBlockCache()
    key = cache.put(b)
    assert cache.get(key) is b
    for changed in (replace(b, geometry_identity='physical-change'),
                    replace(b, network=replace(b.network, reference_plane=('changed plane', 'fixture output'))),
                    replace(b, port_to_nodes={'input': ('out', '0'), 'output': ('in', '0')}),
                    replace(b, reciprocal=False)):
        with pytest.raises(KeyError):
            cache.get(changed.identity)


@pytest.mark.skipif(not NGSPICE.is_file(), reason='admitted local ngspice unavailable')
def test_native_quadrature_stamps_independent_algebra_and_permutation(tmp_path):
    b = block()
    runner = ExactACRunner(tmp_path)
    result = runner.run(host(), b, [1e9], required_outputs=('frequency', 'v(in)', 'v(out)'))
    assert result.state == 'accepted', result.diagnostics
    expected = np.linalg.solve(b.admittance(1e9)+np.diag([1/50., 1/70.]), [1/50., 0.])
    actual = np.array([result.vectors['v(in)'][0], result.vectors['v(out)'][0]])
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-14)
    permuted = replace(b, network=b.network.permuted((1, 0)))
    reordered = runner.run(host(), permuted, [1e9])
    assert reordered.state == 'accepted', reordered.diagnostics
    assert abs(reordered.vectors['v(out)'][0]/actual[1]-1) <= 1e-12
    mutated = replace(b, network=replace(b.network, scattering=b.network.scattering.conj()))
    wrong = runner.run(host(), mutated, [1e9])
    assert wrong.state == 'accepted', wrong.diagnostics
    assert abs(wrong.vectors['v(out)'][0]-actual[1]) > .01


@pytest.mark.skipif(not NGSPICE.is_file(), reason='admitted local ngspice unavailable')
def test_native_dc_domain_and_partial_output_refusal(tmp_path):
    runner = ExactACRunner(tmp_path)
    bias = runner.run(host(dc=1.), block(), [1e9])
    assert bias.state == 'failed' and not bias.vectors and not bias.bias_vectors
    assert 'DC isolation failed' in bias.diagnostics['message']
    missing = runner.run(host(), block(), [1e9], required_outputs=('v(absent)',))
    assert missing.state == 'failed' and not missing.vectors and not missing.bias_vectors
    out_of_band = runner.run(host(), block(), [2e9])
    assert out_of_band.state == 'failed' and not out_of_band.runs
    baseline = runner.run(host(dc=1.), [], [1e9], required_outputs=('v(in)',))
    assert baseline.state == 'accepted', baseline.diagnostics
    assert baseline.bias_vectors['v(in)'][0] == 1.


def test_reserved_namespace_and_unmapped_node_refused_before_launch(tmp_path):
    runner = ExactACRunner(tmp_path)
    b = replace(block(), port_to_nodes={'input': ('absent', '0'), 'output': ('out', '0')})
    r = runner.run(host(), b, [1e9])
    assert r.state == 'failed' and not r.runs
    bad = replace(host(), nodes=host().nodes+('em0_a0',))
    r = runner.run(bad, block(), [1e9])
    assert r.state == 'failed' and not r.runs
