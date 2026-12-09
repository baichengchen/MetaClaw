"""Synthetic record-format checks only; no native solver or measurement."""
import copy

import pytest

from canonical_jcs import sha256_jcs
from metaclaw_core import yaml_io
from test_solver_reconciliation import _case, synthetic_rcs_calibration_record
from validation import solver_reconciliation as current
from validation.solver_reconciliation_legacy import inspect_original_reconciliation


def test_current_records_reject_original_or_unknown_bindings_and_preserve_original_file(tmp_path):
    registry = current.load_solver_validity_registry()
    original = tmp_path/'store.json'
    original.write_text('original evidence remains unchanged\n',encoding='utf-8')
    result = current.write_calibration_store(original,[synthetic_rcs_calibration_record()])
    assert result['artifact']['path'].endswith('store.yaml')
    assert original.read_text() == 'original evidence remains unchanged\n'
    assert current.verify_calibration_store(yaml_io.read_yaml(tmp_path/'store.yaml'))['success']
    with pytest.raises(FileExistsError):
        current.write_calibration_store(original,[synthetic_rcs_calibration_record()])
    for record in [dict(synthetic_rcs_calibration_record(), binding_encoding='unknown'),
                   dict(synthetic_rcs_calibration_record(), schema='metaclaw.solver-calibration-record/1.0')]:
        with pytest.raises(ValueError): current.make_calibration_store([record])
    registry['schema']='metaclaw.solver-validity-domain-registry/1.0'
    assert 'registry_schema_invalid' in current.validate_solver_validity_registry(registry)
    path=tmp_path/'invalid.yaml';path.write_text('schema: broken\nschema: duplicate\n')
    with pytest.raises(ValueError): current.load_solver_validity_registry(path)


def test_original_inspection_is_read_only_and_does_not_claim_numerical_replay(tmp_path):
    case,_ = _case('l4-reconcile-01')
    original=copy.deepcopy(current.reconcile_solver_outputs(case['request'],current.load_solver_validity_registry(),case['calibration_store']))
    def original_form(value):
        if isinstance(value,dict):
            value.pop('binding_encoding',None)
            if isinstance(value.get('schema'),str): value['schema']=value['schema'].replace('/2.0','/1.0')
            for member in value.values(): original_form(member)
        elif isinstance(value,list):
            for member in value: original_form(member)
    original_form(original)
    store=original['calibration_store'];registry=original['registry'];prediction=original['prediction']
    store['records_sha256']=sha256_jcs(store['records'])[1]
    original['source_sha256']=sha256_jcs(original['request'])[1]
    prediction['registry_sha256']=sha256_jcs(registry)[1]
    prediction['calibration_store_sha256']=sha256_jcs(store)[1]
    prediction['source_sha256']=sha256_jcs({'case':original['request']['case'],'registry':registry,'calibration_store':store})[1]
    path=tmp_path/'original.yaml';yaml_io.write_yaml(path,original)
    before=path.read_bytes();inspected=inspect_original_reconciliation(path)
    assert inspected['source_bindings_valid'] is True
    assert inspected['current_admission_allowed'] is False
    assert inspected['numerical_replay_performed'] is False
    assert inspected['original_terminal']==original['terminal']
    assert path.read_bytes()==before
    assert current.verify_solver_reconciliation(original)['success'] is False
    original['request']['observations'][0]['value']=900
    yaml_io.write_yaml(path,original,overwrite=True)
    assert inspect_original_reconciliation(path)['source_bindings_valid'] is False
