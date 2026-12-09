"""The independent solver adapter must preserve the distributed source and fail closed."""
import numpy as np
import pytest

from metaclaw_solvers.flexible_antenna.wire import WireNumericalError, build_wire_mesh
from metaclaw_solvers.flexible_antenna.wire_reference import nec_input, parse_nec_output


def test_nec_deck_preserves_each_chord_and_all_finite_source_support():
    mesh = build_wire_mesh(40.)
    deck = nec_input(mesh, [[0., .005, 0.], [.01, .006, .002]])
    wires = [line for line in deck.splitlines() if line.startswith('GW ')]
    sources = [line for line in deck.splitlines() if line.startswith('EX ')]
    assert len(wires) == 116
    assert len(sources) == 4
    assert np.isclose(sum(float(line.split()[5]) for line in sources), 1.)
    assert [int(line.split()[2]) for line in sources] == [57, 58, 59, 60]
    assert 'FR 0 1 0 0 2400 0' in deck
    assert deck.count('\nNE ') == deck.count('\nNH ') == 2


def test_nec_port_is_work_weighted_all_sources_not_one_source_impedance():
    mesh = build_wire_mesh(0.)
    text = '\n'.join(['ANTENNA INPUT PARAMETERS', 'header',
                      *[f'{i} {i} .25 0 .02 0 12.5 0 .08 0 .0025' for i in (57, 58, 59, 60)],
                      '', 'NEAR ELECTRIC FIELDS', 'header', '0 .005 0 2 0 0 0 0 0', '',
                      'NEAR MAGNETIC FIELDS', 'header', '0 .005 0 0 0 0 0 1 90', ''])
    result = parse_nec_output(text, mesh, 1)
    assert result['impedance_ohm'] == 50
    assert result['s11'] == 0
    np.testing.assert_allclose(result['e_v_per_m'], [[20, 0, 0]])
    np.testing.assert_allclose(result['h_a_per_m'], [[0, 0, 10j]], atol=1e-12)
    with pytest.raises(WireNumericalError, match='all active source'):
        parse_nec_output(text.replace('60 60 .25', '61 61 .25'), mesh, 1)
    with pytest.raises(WireNumericalError, match='coverage'):
        parse_nec_output(text, mesh, 2)


def test_missing_native_solution_is_not_an_independent_reference():
    with pytest.raises(WireNumericalError, match='no solved source'):
        parse_nec_output('NEC ERROR: invalid geometry', build_wire_mesh(0.), 1)
