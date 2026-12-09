from copy import deepcopy
import pytest

from metaclaw_solvers.rfic_inverse.partition import native_spec, validate_object_coverage, COMPACT_PORT_NODES
from metaclaw_solvers.rfic_amplifier.native_boundary import (
    compile_candidate_dc_deck, characterize_candidate_compact, _candidate_lines,
)


def branches():
    pairs = [('RF_IN', 'CQ_MINUS'), ('CQ_PLUS', 'MATCH_BIAS'), ('C13_MINUS', 'MATCH_BIAS'),
             ('R1_MINUS', 'MATCH_BIAS'), ('C13_PLUS', 'B'), ('R1_PLUS', 'B'),
             ('COLLECTOR_EXT', 'C'), ('E', 'RET'), ('TAP', 'RET'), ('RET', '0'),
             ('CQ_TIE', 'RET'), ('C13_TIE', 'RET')]
    return [dict(id='R'+str(i), kind='R', p=p, n=n, value=.1, object_ids=['shape'+str(i)],
                 method='uniform_prism_sigma_length_area') for i, (p, n) in enumerate(pairs)]


def test_every_spatial_contact_is_independent_until_physical_routes_connect_it():
    spec = native_spec(branches())
    assert len(COMPACT_PORT_NODES) == 16
    assert 'CQ_TIE' in spec['compact_port_nodes']
    deck = compile_candidate_dc_deck(spec)
    assert 'XCQ1 CQ_PLUS CQ_MINUS CQ_TIE cap_rfcmim' in deck
    assert 'XC13 C13_PLUS C13_MINUS C13_TIE cap_rfcmim' in deck
    assert 'XR1 R1_PLUS R1_MINUS BN rhigh' in deck
    assert 'XSUB_TAP TAP BN ptap1' in deck
    assert 'XQ C B E BN npn13G2 Nx=10' in deck
    assert 'pre_osdi models/r3_cmc.osdi' in deck
    assert 'R_R9 RET 0 ' in deck
    assert 'VE E 0' not in deck and 'VS BN 0' not in deck


def test_missing_shared_return_or_signal_path_fails_before_native_launch():
    with pytest.raises(ValueError, match='Missing required'):
        native_spec(branches()[:-3])
    short = branches()+[dict(id='Rshort', kind='R', p='B', n='C', value=1,
        object_ids=['bad'], method='uniform_prism_sigma_length_area')]
    with pytest.raises(ValueError, match='shorts'):
        native_spec(short)


def test_dc_requires_geometry_method_and_closed_identifiers():
    b = branches()
    b[0]['method'] = 'real_part_of_50GHz_Z'
    with pytest.raises(ValueError, match='geometric'):
        native_spec(b)
    b = branches()
    b[0]['id'] = 'R1\n.control'
    with pytest.raises(ValueError, match='identifier'):
        native_spec(b)


def test_old_dc_cannot_be_reused_for_changed_geometry(tmp_path):
    first = native_spec(branches())
    second = deepcopy(first)
    second['dc_branches'][0]['value'] = .2
    dc = {'partition_revision': first['partition_revision'], 'native_spec': first, 'violations': []}
    with pytest.raises(ValueError, match='Compatible'):
        characterize_candidate_compact(second, dc, [50e9], tmp_path, ledger=None)


def test_clamped_compact_ac_excludes_external_fixture_and_supply_loops():
    spec = native_spec(branches())
    compact = '\n'.join(_candidate_lines(spec, include_fixtures=False))
    dc = compile_candidate_dc_deck(spec)
    # A bias-tee inductor in the clamped block would short two ideal DC clamps,
    # then be stamped twice when the external network is composed.
    for part in spec['fixtures']:
        assert part['id'] not in compact
        assert sum(line.startswith(part['id']+' ') for line in dc.splitlines()) == 1
    assert '_SOURCE ' not in compact
    for instance in ('XQ ', 'XCQ1 ', 'XC13 ', 'XR1 ', 'XSUB_TAP '):
        assert sum(line.startswith(instance) for line in compact.splitlines()) == 1
    assert 'BN' in compact


def test_required_feature_coverage_is_exact_not_area_fraction():
    assert validate_object_coverage(['metal', 'via'], [dict(outcome='em', reason='Actual finite conductor', object_ids=['metal', 'via'])])
    with pytest.raises(ValueError, match='no numerical'):
        validate_object_coverage(['metal', 'via'], [dict(outcome='em', reason='Actual finite conductor', object_ids=['metal'])])
    with pytest.raises(ValueError, match='Duplicate'):
        validate_object_coverage(['metal'], [dict(outcome='em', reason='Actual finite conductor', object_ids=['metal', 'metal'])])
