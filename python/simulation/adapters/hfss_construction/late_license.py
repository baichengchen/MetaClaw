"""Inert contract for fresh license approval after a worker's bulk preflight.

The root controller owns checkout, the private process Job and the admission
locks. This helper neither checks out a license nor starts a native process.
Process identity assertions and durable single-use launch claims are mandatory
caller callbacks. Integration into the frozen Floquet worker remains separate.
"""
from datetime import datetime, timezone
import math
import re
import time

from .dataset_export import validate_license
from . import data_protocol

PROTOCOL = 'metaclaw.hfss-late-license-admission/2'
PURPOSE = 'retained-floquet-observation'
READY_SCHEMA = 'metaclaw.hfss-preflight-ready/2'
APPROVAL_SCHEMA = 'metaclaw.hfss-post-preflight-approval/2'
READY_KEYS = {'schema', 'encoding', 'protocol', 'purpose', 'run_id', 'manifest_sha256',
              'runner_sha256', 'nonce', 'worker', 'controller',
              'bulk_preflight_verified', 'native_launched'}
APPROVAL_KEYS = {'schema', 'encoding', 'protocol', 'request_sha256', 'license_sha256',
                 'nonce', 'controller', 'worker', 'native_launched'}


def digest(document):
    """Current named YAML identity; callers also retain exact receipt bytes."""
    return data_protocol.canonical_sha256(document)


def _hash(value):
    if not isinstance(value, str) or re.fullmatch(r'[0-9a-f]{64}', value) is None:
        raise ValueError('Exact lowercase SHA-256 or request nonce required')
    return value


def _identity(value):
    if not isinstance(value, dict) or set(value) != {'pid', 'creation_time', 'executable'}:
        raise ValueError('Exact process identity required')
    created = value['creation_time']
    if (type(value['pid']) is not int or value['pid'] <= 0 or
        type(created) not in (int, float) or not math.isfinite(created) or created <= 0 or
        not isinstance(value['executable'], str) or not value['executable'].strip()):
        raise ValueError('Invalid process identity')
    return dict(value)


def _assert(callback, identity):
    # A no-op/None callback is not evidence that the exact owned process lives.
    if not callable(callback) or callback(dict(identity)) is not True:
        raise RuntimeError('Exact owned process assertion did not succeed')


def make_ready(*, run_id, manifest_sha256, runner_sha256, nonce, worker,
               controller, assert_worker, bulk_preflight_verified):
    """Describe one fully verified worker waiting for its root's fresh gate.

    The caller must bind the worker's ancestry/private Job, executable, process
    creation time and preflight receipts; a worker's self-report is insufficient.
    """
    if not isinstance(run_id, str) or re.fullmatch(r'[A-Za-z0-9_-]+', run_id) is None:
        raise ValueError('Safe explicit run ID required')
    if bulk_preflight_verified is not True:
        raise ValueError('Bulk preflight must finish before requesting checkout')
    worker, controller = _identity(worker), _identity(controller)
    if worker['pid'] == controller['pid']:
        raise ValueError('Root controller and worker must be distinct processes')
    _assert(assert_worker, worker)
    return {'schema': READY_SCHEMA, 'encoding':data_protocol.ENCODING, 'protocol': PROTOCOL, 'purpose': PURPOSE,
            'run_id': run_id, 'manifest_sha256': _hash(manifest_sha256),
            'runner_sha256': _hash(runner_sha256), 'nonce': _hash(nonce),
            'worker': worker, 'controller': controller,
            'bulk_preflight_verified': True, 'native_launched': False}


def validate_ready(ready, *, expected, assert_worker):
    """Root authenticates ready bytes against its independently retained request."""
    if not isinstance(ready, dict) or set(ready) != READY_KEYS:
        raise ValueError('Exact preflight-ready receipt required')
    if ready['native_launched'] is not False:
        raise ValueError('Ready worker must not have launched native code')
    if not isinstance(expected, dict) or ready != expected:
        raise ValueError('Ready receipt differs from the root launch binding')
    actual = make_ready(run_id=ready['run_id'], manifest_sha256=ready['manifest_sha256'],
        runner_sha256=ready['runner_sha256'], nonce=ready['nonce'], worker=ready['worker'],
        controller=ready['controller'], assert_worker=assert_worker,
        bulk_preflight_verified=ready['bulk_preflight_verified'])
    if actual != ready:
        raise ValueError('Ready purpose, protocol or native state differs')
    return actual


def _license(ready, report, now):
    validate_license(report, run_id=ready['run_id'], manifest_sha256=ready['manifest_sha256'],
                     runner_sha256=ready['runner_sha256'], now=now)


def make_approval(ready, report, *, expected, assert_worker, assert_controller, now=None):
    """Bind the fresh positive checkout to one authenticated ready request."""
    ready = validate_ready(ready, expected=expected, assert_worker=assert_worker)
    _assert(assert_controller, ready['controller'])
    _license(ready, report, now)
    return {'schema': APPROVAL_SCHEMA, 'encoding':data_protocol.ENCODING, 'protocol': PROTOCOL,
            'request_sha256': digest(ready), 'license_sha256': digest(report),
            'nonce': ready['nonce'], 'controller': dict(ready['controller']),
            'worker': dict(ready['worker']), 'native_launched': False}


def accept_approval(ready, approval, report, *, assert_worker, assert_controller, now=None):
    """Worker repeats fresh-gate and live-owner checks immediately before launch."""
    if not isinstance(approval, dict) or set(approval) != APPROVAL_KEYS:
        raise ValueError('Exact post-preflight license approval required')
    if approval['native_launched'] is not False:
        raise ValueError('Approval must precede native launch')
    _identity(approval['worker']); _identity(approval['controller'])
    expected = make_approval(ready, report, expected=ready, assert_worker=assert_worker,
                             assert_controller=assert_controller, now=now)
    if approval != expected:
        raise ValueError('Approval request, license, nonce or process identity differs')
    return {'schema':'metaclaw.hfss-late-license-acceptance/2','encoding':data_protocol.ENCODING,'protocol': PROTOCOL, 'request_sha256': digest(ready),
            'approval_sha256': digest(approval), 'license_sha256': digest(report),
            'worker': dict(ready['worker']), 'controller': dict(ready['controller']),
            'fresh_gate_accepted': True, 'native_launched': False,
            'training_admitted': False}


def wait_for_approval(ready, *, read_response, assert_worker, assert_controller,
                      claim_launch, stopped, timeout=120, monotonic=time.monotonic,
                      sleep=time.sleep, utcnow=None):
    """Bounded wait after preflight; never retries invalid approval or checkout.

    ``read_response`` returns None or (approval, gate). ``claim_launch`` must
    durably retain a create-only claim and return True exactly once. Actual
    native launch and another immediate freshness check remain caller-owned.
    """
    if (type(timeout) not in (int, float) or not math.isfinite(timeout) or not 0 < timeout <= 120 or
        not all(callable(fn) for fn in (read_response, claim_launch, stopped, monotonic, sleep))):
        raise ValueError('Bounded wait and explicit durable callbacks required')
    if (not isinstance(ready,dict) or ready.get('schema') != READY_SCHEMA
            or ready.get('encoding') != data_protocol.ENCODING or ready.get('protocol') != PROTOCOL):
        raise ValueError('Current ready protocol required before waiting')
    utcnow = utcnow or (lambda: datetime.now(timezone.utc))
    deadline = monotonic() + timeout
    while True:
        if stopped():
            raise RuntimeError('Post-preflight admission cancelled before native launch')
        _assert(assert_worker, ready['worker'])
        _assert(assert_controller, ready['controller'])
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise TimeoutError('Fresh post-preflight license approval did not arrive')
        response = read_response()
        if monotonic() >= deadline:
            raise TimeoutError('Approval read exceeded the bounded admission window')
        if response is not None:
            if not isinstance(response, tuple) or len(response) != 2:
                raise ValueError('Malformed post-preflight approval response')
            result = accept_approval(ready, *response, assert_worker=assert_worker,
                                     assert_controller=assert_controller, now=utcnow())
            if stopped():
                raise RuntimeError('Post-preflight admission cancelled before launch claim')
            if claim_launch(result) is not True:
                raise RuntimeError('Durable single-use launch claim did not succeed')
            if monotonic() >= deadline:
                raise TimeoutError('Launch claim exceeded the bounded admission window')
            if stopped():
                raise RuntimeError('Post-preflight admission cancelled after launch claim')
            # Storage can be slow; an otherwise valid claim must not let a
            # checkout that expired while persisting evidence reach native code.
            accept_approval(ready, *response, assert_worker=assert_worker,
                            assert_controller=assert_controller, now=utcnow())
            return result
        sleep(min(0.25, remaining))


def inspect_original_exchange(ready, approval, report):
    """Verify original record links only; do not check out, wait, claim or launch."""
    import hashlib
    import json
    def original_digest(value):
        return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                         ensure_ascii=False, allow_nan=False).encode('utf-8')).hexdigest()
    if (not isinstance(ready,dict) or set(ready) != READY_KEYS-{'encoding'}
            or not isinstance(approval,dict) or set(approval) != APPROVAL_KEYS-{'encoding'}
            or not isinstance(report,dict) or 'encoding' in report
            or ready.get('schema') != 'metaclaw.hfss-preflight-ready/1'
            or approval.get('schema') != 'metaclaw.hfss-post-preflight-approval/1'
            or ready.get('protocol') != 'metaclaw.hfss-late-license-admission/1'
            or approval.get('protocol') != ready['protocol'] or ready.get('purpose') != PURPOSE
            or ready.get('bulk_preflight_verified') is not True
            or ready.get('native_launched') is not False or approval.get('native_launched') is not False):
        raise ValueError('Explicit original late-license exchange required')
    _identity(ready['worker']);_identity(ready['controller'])
    if (approval['worker'] != ready['worker'] or approval['controller'] != ready['controller']
            or approval['nonce'] != ready['nonce'] or approval['request_sha256'] != original_digest(ready)
            or approval['license_sha256'] != original_digest(report)):
        raise ValueError('Original late-license exchange binding differs')
    return {'schema':'metaclaw.original-late-license-inspection/2','encoding':data_protocol.ENCODING,
            'original_bindings_verified':True,'current_authorization_granted':False,
            'live_ownership_checked':False,'current_license_checked':False,'native_launched':False}
