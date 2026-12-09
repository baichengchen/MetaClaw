"""Current Floquet diagnostic protocol and original read-only verification."""
import copy
import hashlib
import json

import pytest

from simulation.adapters.hfss_construction import floquet_observer as observer
from simulation.adapters.hfss_construction import floquet_batch as batch
from simulation.test_hfss_construction_floquet_observer import observe, project_plan, project_source
from simulation.test_hfss_construction_floquet_batch import fixture


def test_current_and_original_plan_and_report_are_distinct():
    source = project_source(); plan = project_plan(source)
    assert plan['source_binding_encoding'] == observer.data_protocol.ENCODING
    assert plan['source_simir_sha256'] == observer.data_protocol.canonical_sha256(source)
    assert observer.data_protocol.loads(observer.data_protocol.dumps(plan)) == plan
    captured, _ = observe(True)
    assert captured['schema'] == observer.SCHEMA and captured['encoding'] == observer.data_protocol.ENCODING
    assert observer.data_protocol.loads(observer.data_protocol.dumps(captured)) == captured
    old_plan = copy.deepcopy(plan); old_plan.pop('encoding'); old_plan.pop('source_binding_encoding')
    old_plan['schema'] = 'metaclaw.floquet-project-observation-plan/1'
    old_plan['source_simir_sha256'] = hashlib.sha256(json.dumps(source,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
    before = copy.deepcopy(old_plan)
    assert observer.inspect_original_plan(source, old_plan)['source_binding_verified']
    assert old_plan == before
    with pytest.raises(ValueError, match='plan or caller'):
        observer.observe_project(None, source, old_plan, assert_ownership=lambda:True, retain_port=lambda value:{})
    captured['schema'] = 'metaclaw.floquet-raw-property-observation/1';captured.pop('encoding')
    checked = observer.inspect_original_port(captured)
    assert checked['original_evidence_only'] and not checked['current_authorization_granted']
    with pytest.raises(ValueError, match='Unknown'):
        observer.evaluate_port(captured)
    captured['encoding'] = observer.data_protocol.ENCODING
    with pytest.raises(ValueError, match='Explicit original'):
        observer.inspect_original_port(captured)


def test_batch_rejects_original_descriptor_before_owned_project_use(tmp_path):
    config, descriptor = fixture(tmp_path)
    descriptor['schema'] = 'metaclaw.floquet-observation-batch/1';descriptor.pop('encoding')
    config['paths']['floquet-observation.yaml'].write_text(batch.data_protocol.dumps(descriptor),encoding='utf-8')
    with pytest.raises(ValueError, match='Exact read-only Floquet purpose'):
        batch.validate_batch(config)
