"""Versioned planar contracts, inert recorded grammar and stub native APIs."""
import copy
import hashlib
from types import SimpleNamespace

import pytest

from simulation.adapters.hfss_construction import data_protocol as data
from simulation.adapters.hfss_construction import planar_native, planar_protocol as protocol
from simulation.adapters.hfss_construction import planar_port_repair, saved_planar
from simulation.test_hfss_construction_planar_native import plan, Editor
from simulation.test_hfss_construction_planar_port_repair import fixture as repair_fixture
from simulation.test_hfss_construction_saved_planar import case


def test_current_plan_readback_repair_roundtrip_and_exact_binding():
    source_plan = plan()
    before = copy.deepcopy(source_plan)
    observed = planar_native.verify_native_sheet(Editor(source_plan), source_plan, name='sheet')
    assert observed['schema'] == protocol.READBACK_SCHEMA
    assert observed['encoding'] == data.ENCODING
    assert observed['plan_sha256'] == protocol.digest(source_plan)
    assert data.loads(data.dumps(observed)) == observed
    assert source_plan == before
    source, plans = repair_fixture()
    derived, repair = planar_port_repair.propose(source, plans)
    assert repair['schema'] == 'metaclaw.planar-gap-port-repair/2'
    assert repair['encoding'] == repair['source_binding_encoding'] == data.ENCODING
    assert repair['source_sha256'] == protocol.digest(source)
    assert repair['derived_sha256'] == protocol.digest(derived)
    assert data.loads(data.dumps(repair)) == repair


def test_original_plan_refused_before_any_native_mutation():
    value = plan()
    value['schema'] = protocol.ORIGINAL_PLAN_SCHEMA
    value.pop('encoding')
    # The missing modeler proves rejection takes place before any native lookup.
    with pytest.raises(ValueError, match='Current planar'):
        planar_native.create_sheet(SimpleNamespace(), value, name='sheet')


def test_explicit_original_saved_inspector_preserves_identity_and_rejects_mix(case):
    raw, source_plan, observed = copy.deepcopy(case)
    source_plan['schema'] = protocol.ORIGINAL_PLAN_SCHEMA
    source_plan.pop('encoding')
    observed['schema'] = protocol.ORIGINAL_READBACK_SCHEMA
    observed.pop('encoding')
    observed['plan_sha256'] = protocol.original_digest(source_plan)
    before = copy.deepcopy((raw, source_plan, observed))
    bindings = dict(expected_sha256=hashlib.sha256(raw).hexdigest(), design_name='Model',
                    assignment='sheet', plan=source_plan, fresh_readback=observed)
    result = saved_planar.inspect_original_line_sheet(raw, **bindings)
    assert result['saved_line_history_verified']
    assert result['source_binding_encoding'] == protocol.ORIGINAL_ENCODING
    assert result['original_evidence_only'] and not result['current_authorization_granted']
    assert not result['native_calls']
    assert (raw, source_plan, observed) == before
    with pytest.raises(ValueError, match='Current planar'):
        saved_planar.verify_saved_line_sheet(raw, **bindings)
    observed['encoding'] = data.ENCODING
    with pytest.raises(ValueError, match='Explicit original'):
        saved_planar.inspect_original_line_sheet(raw, **bindings)
