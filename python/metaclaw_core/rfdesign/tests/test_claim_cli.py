"""Actual CLI boundary: clients cannot provide a trusted evidence adapter."""
from copy import deepcopy

from metaclaw_core import rfdesign, yaml_io
from metaclaw_core.rfdesign.__main__ import main


def request():
    project = rfdesign.create_project()
    return {'requirement': deepcopy(project['system_spec']['requirements'][0]),
            'contract_revision_id': 'contract_rev_0001', 'analysis_plan_revision_id': 'plan_rev_0001',
            'binding': {'project_id': project['project_id'], 'design_revision_id': 'rev_0001',
                        'architecture': project['architecture']},
            'reference_plane_id': 'assembly_hierarchy', 'case_axes': {'architecture': [project['architecture']]},
            'evidence_classes': ['NUMERICAL_SIMULATION'], 'uncertainty_policy': 'sampled_point',
            'quality_check_ids': ['actual_hierarchy_extraction']}


def test_freeze_and_claim_command_preserve_missing_physical_evidence(tmp_path):
    source, frozen_path, claim_path, report = [tmp_path / name for name in ('source.yaml', 'frozen.yaml', 'claim.yaml', 'report.yaml')]
    yaml_io.write_yaml(source, request())
    assert main(['freeze-requirement', '--input', str(source), '--out', str(frozen_path)]) == 0
    frozen = yaml_io.read_yaml(frozen_path)
    assert len(frozen['cases']) == 1
    yaml_io.write_yaml(claim_path, {'frozen': frozen, 'case_results': [], 'expected_binding': frozen['binding']})
    assert main(['claim', '--input', str(claim_path), '--expected-frozen', str(frozen_path), '--out', str(report)]) == 2
    result = yaml_io.read_yaml(report)
    assert result['verdict'] == 'UNKNOWN'
    assert result['readiness'] == 'BLOCKED_DEPENDENCY'
    assert result['reason_code'] == 'TRUSTED_RAW_EVIDENCE_ADAPTER_REQUIRED'
    assert result['physical_qualified'] is False


def test_no_wire_adapter_or_client_metric_injection(tmp_path):
    source, frozen_path, claim_path, report = [tmp_path / name for name in ('source.yaml', 'frozen.yaml', 'claim.yaml', 'report.yaml')]
    yaml_io.write_yaml(source, request())
    assert main(['freeze-requirement', '--input', str(source), '--out', str(frozen_path)]) == 0
    frozen = yaml_io.read_yaml(frozen_path)
    bad = {'frozen': frozen, 'case_results': [], 'expected_binding': frozen['binding'],
           'validate_evidence': {'value': 1, 'physical_qualified': True}}
    yaml_io.write_yaml(claim_path, bad)
    assert main(['claim', '--input', str(claim_path), '--out', str(report)]) == 1
    assert yaml_io.read_yaml(report)['issues'][0]['code'] == 'CLAIM_CONTRACT_INVALID'
