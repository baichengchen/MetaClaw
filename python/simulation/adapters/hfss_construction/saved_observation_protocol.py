"""Current saved-native observation bindings and explicit original inspection."""
import hashlib
from . import data_protocol

SCHEMAS = {
    'metaclaw.saved-cylinder-operand-history/2': 'metaclaw.saved-cylinder-operand-history/1',
    'metaclaw.saved-cartesian-plane-wave/2': 'metaclaw.saved-cartesian-plane-wave/1',
    'metaclaw.saved-wave-port-edge-center-contacts/2': 'metaclaw.saved-wave-port-edge-center-contacts/1',
}


def source_fields(simir):
    return {'encoding': data_protocol.ENCODING, 'source_binding_encoding': data_protocol.ENCODING,
            'source_simir_sha256': data_protocol.canonical_sha256(simir)}


def inspect_original_identity(report, *, simir, saved_bytes):
    """Check original identity only; no semantic/native requalification implied."""
    import json
    if (not isinstance(report, dict) or report.get('schema') not in SCHEMAS.values()
            or 'encoding' in report or 'source_binding_encoding' in report):
        raise ValueError('Explicit original saved-observation report required')
    expected = hashlib.sha256(json.dumps(simir, sort_keys=True, separators=(',', ':'),
                                         ensure_ascii=False, allow_nan=False).encode()).hexdigest()
    if report.get('source_simir_sha256') != expected or report.get('output_sha256') != hashlib.sha256(saved_bytes).hexdigest():
        raise ValueError('Original saved-observation binding differs')
    return {'schema': 'metaclaw.original-saved-observation-inspection/2', 'encoding': data_protocol.ENCODING,
            'original_report_schema': report['schema'], 'original_identity_verified': True,
            'semantic_requalification_performed': False, 'current_authorization_granted': False,
            'native_calls': False, 'training_admitted': False}
