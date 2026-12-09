import json
from pathlib import Path
from copy import deepcopy
import pytest
from metaclaw_solvers.rfic_array.whitebox_forensics import crosswalk
from metaclaw_core import yaml_io
ROOT=Path(__file__).resolve().parents[4]

def test_exact_real_revision8_baseline_keeps_144_without_inventing_fixes():
    source=ROOT/'research/artifacts/rfic-whitebox-v2-20261002/baseline/open-net-baseline.json'
    if not source.exists():pytest.skip('Actual retained baseline absent')
    report=json.loads(source.read_text())
    assert report['original_count']==report['unresolved_count']==144 and report['fixed_count']==0
    assert report['source_revision_id']=='rev_0007' and report['bound_project_revision_id']=='rev_0008'
    assert len({r['component_id'] for r in report['findings']})==16
    assert all(len(r['extracted_partitions'])>1 and not r['fixed'] for r in report['findings'])
    assert sum(g['count'] for g in report['root_cause_groups'])==144
    assert next(g['count'] for g in report['root_cause_groups'] if g['cause'].startswith('GATE_'))==32


def test_wrong_binding_is_rejected_before_diagnosis():
    with pytest.raises(ValueError,match='artifact bound'):
        crosswalk({'artifact_id':'unrelated'},{'process_geometry_binding':{'artifact_id':'actual'}},source_report='actual')
