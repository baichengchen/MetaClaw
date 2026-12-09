"""Source-only controls; mocked dispatch is never native evidence."""
from copy import deepcopy
from types import SimpleNamespace

import pytest

from metaclaw_solvers.rfic_inverse import routing_checks60 as checks
from metaclaw_solvers.rfic_inverse import routing60
from metaclaw_solvers.rfic_inverse.design60 import compile_local_access_candidate60


@pytest.fixture(scope='module')
def parent():
    return compile_local_access_candidate60(routing60.PARAMETERS,
                                            candidate_id=routing60.PARENT_ID)


@pytest.fixture(scope='module')
def protocol():
    return routing60.frozen_protocol(created_at='2026-09-29T10:03:52.904+00:00')


@pytest.fixture(scope='module')
def scene(parent, protocol):
    return routing60._compile(parent, protocol, 'routing_check_control',
                              deepcopy(routing60._RULES))


@pytest.fixture(autouse=True)
def pinned_rules(monkeypatch):
    monkeypatch.setattr(routing60, '_rules', lambda _: deepcopy(routing60._RULES))


def test_new_family_intent_preserves_all_six_native_devices(scene, parent, protocol):
    text = checks.connectivity_intent(scene, parent, protocol)
    expected = checks.family60.connectivity_intent(parent)
    assert text.splitlines()[1:] == expected.splitlines()[1:]
    assert len([line for line in text.splitlines() if line.startswith(('Q1 ', 'CC', 'RR', 'RT'))]) == 6
    assert 'connectivity-only, never simulate' in text


def test_changed_topology_rejected_before_any_dispatch(scene, parent, protocol, tmp_path, monkeypatch):
    changed = deepcopy(scene)
    changed['partition']['devices'][0]['parameters']['Nx'] = 9
    monkeypatch.setattr(checks, 'run', lambda *a, **kw: pytest.fail('Unadmitted native dispatch'))
    with pytest.raises(ValueError):
        checks.execute_routing_checks(changed, parent, protocol, tmp_path / 'unissued',
            ledger=None, pdk_root='', executable='', timeout_seconds=300)
    assert not (tmp_path / 'unissued').exists()


@pytest.mark.parametrize('timeout,remaining', [(True, 600), (301, 1000), (300, 599)])
def test_both_checks_reserved_before_output(scene, parent, protocol, tmp_path, timeout, remaining):
    ledger = SimpleNamespace(allocation={'per_job_seconds': 300},
                             snapshot=lambda: {'remaining_seconds': remaining})
    with pytest.raises(ValueError, match='reserved'):
        checks.execute_routing_checks(scene, parent, protocol, tmp_path / 'unissued',
            ledger=ledger, pdk_root='', executable='', timeout_seconds=timeout)
    assert not (tmp_path / 'unissued').exists()


def test_changed_schematic_refused_before_generic_receipt_import(scene, parent, protocol, tmp_path, monkeypatch):
    (tmp_path / 'intended-lvs.cir').write_text('Fitted or replaced connectivity intent')
    monkeypatch.setattr(checks.physical_checks60, 'load_physical_checks',
                        lambda *a: pytest.fail('Foreign intent admitted'))
    with pytest.raises(ValueError, match='independently constructed'):
        checks.load_routing_checks(scene, parent, protocol, tmp_path)


def test_exact_intent_still_requires_complete_strict_native_evidence(scene, parent, protocol, tmp_path):
    (tmp_path / 'intended-lvs.cir').write_text(checks.connectivity_intent(scene, parent, protocol))
    with pytest.raises(ValueError, match='missing'):
        checks.load_routing_checks(scene, parent, protocol, tmp_path)
