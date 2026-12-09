"""Read-only original reconciliation identity inspection, never current policy.

No original writer or solver/replay entrypoint is retained here. The reported
terminal is original evidence, not a fresh numerical or scientific verdict.
"""
from typing import Any, Mapping

from canonical_jcs import sha256_jcs
from metaclaw_core import yaml_io


def inspect_original_reconciliation(path) -> dict[str, Any]:
    report = yaml_io.read_yaml(path)
    if not isinstance(report, dict) or report.get('schema') != 'metaclaw.cross-solver-reconciliation/1.0':
        raise ValueError('Expected explicit original reconciliation report/1.0')
    errors = []
    required = ('request', 'registry', 'calibration_store', 'prediction')
    if any(not isinstance(report.get(key), Mapping) for key in required):
        errors.append('original_report_fields_invalid')
    else:
        request, registry, store, prediction = (report[key] for key in required)
        if registry.get('schema') != 'metaclaw.solver-validity-domain-registry/1.0':
            errors.append('original_registry_schema_invalid')
        if store.get('schema') != 'metaclaw.solver-calibration-store/1.0':
            errors.append('original_store_schema_invalid')
        if prediction.get('schema') != 'metaclaw.cross-solver-agreement-prediction/1.0':
            errors.append('original_prediction_schema_invalid')
        checks = [
            (report.get('source_sha256'), request, 'original_request_binding_invalid'),
            (store.get('records_sha256'), store.get('records'), 'original_records_binding_invalid'),
            (prediction.get('registry_sha256'), registry, 'original_registry_binding_invalid'),
            (prediction.get('calibration_store_sha256'), store, 'original_store_binding_invalid'),
            (prediction.get('source_sha256'), {'case': request.get('case'), 'registry': registry, 'calibration_store': store}, 'original_prediction_binding_invalid'),
        ]
        for supplied, payload, error in checks:
            try:
                if supplied != sha256_jcs(payload)[1]: errors.append(error)
            except (TypeError, ValueError):
                errors.append(error)
    return {
        'schema': 'metaclaw.original-reconciliation-inspection/2.0',
        'read_only_original': True, 'source_bindings_valid': not errors,
        'errors': errors, 'original_terminal': report.get('terminal'),
        'numerical_replay_performed': False, 'current_admission_allowed': False,
        'scientific_solution_certified': False,
    }
