"""Material protocol fixtures; all native interfaces are inert test doubles."""
from copy import deepcopy
import pytest
from metaclaw_core import yaml_io
from simulation.adapters.hfss_construction import material_protocol as protocol, materials
from simulation.adapters.hfss_construction.material_assignment import (
    try_assign_literal, verify_reopened_assignments, inspect_original_receipt,
)
from test_hfss_construction_material_assignment import App, contracts


def test_current_material_plan_and_registry_preserve_physical_values():
    values=contracts();source={'materials':[values['source_material']], 'nodes':[]}
    before=deepcopy(source)
    plan=materials.plan_materials(source)
    assert plan['schema']==protocol.PLAN_SCHEMA and plan['encoding']==protocol.ENCODING
    assert plan['definitions']==source['materials'] and source==before
    assert yaml_io.loads(yaml_io.dumps(plan))==plan
    app=App();legacy_registry=values['registry_entry'];legacy_registry.pop('encoding')
    with pytest.raises(ValueError,match='complete source definition'):
        try_assign_literal(app,'solid',**values)
    assert app.oeditor.calls==[]


def test_original_assignment_is_read_only_and_cannot_enter_current_native_verification():
    app=App();receipt=try_assign_literal(app,'solid',**contracts())
    original=deepcopy(receipt);original['schema']=protocol.ORIGINAL_ASSIGNMENT_SCHEMA;original.pop('encoding')
    original['native_definition_sha256']=protocol.original_fingerprint(original['native_definition_raw'])
    before=deepcopy(original)
    result=inspect_original_receipt(original)
    assert result['status']=='read_only_original_inspection' and not result['current_assignment_authorized']
    assert result['native_calls_performed'] is False and original==before
    assert result['original_receipt_sha256']==protocol.original_fingerprint(original)
    with pytest.raises(ValueError,match='Malformed'):
        verify_reopened_assignments(None,[original])
    with pytest.raises(ValueError,match='Malformed'):
        inspect_original_receipt(receipt)
    assert len(app.oeditor.calls)==1


def test_native_argument_sequence_projection_is_explicit_without_raw_mutation():
    raw=['NAME:material',('NAME:PhysicsTypes','set:=',['Electromagnetic'])]
    before=deepcopy(raw)
    projected=['NAME:material',['NAME:PhysicsTypes','set:=',['Electromagnetic']]]
    assert protocol.fingerprint(raw)==protocol.fingerprint(projected)
    assert raw==before and isinstance(raw[1],tuple)
    assert protocol.fingerprint({'value':3})!=protocol.fingerprint({'value':3.0})
