"""Read-only admission of controller-recorded fixture authority.

Preparation cannot approve itself. The existing campaign journal must already
contain a single explicit approval event bound to the complete frozen plans.
This is a trusted local controller boundary, not authentication against a user
who can rewrite the database. No function here creates or renews an allocation.
"""
from copy import deepcopy
from metaclaw_core.rfdesign.records import same

SCHEMA = 'metahz.rfic-static-extraction-approval/1'
PENDING_SCHEMA = 'metahz.rfic-static-extraction-proposal/1'
FAMILY = 'static_device_extraction'
MAX_SECONDS = 120
MAX_MEMORY = 2 * 1024**3


def _attempt_ids(plans):
    if not isinstance(plans,list) or not 1<=len(plans)<=2:
        raise ValueError('One or two frozen fixture attempts required')
    identities=[]
    for plan in plans:
        request=plan.get('request') if isinstance(plan,dict) else None
        context=request.get('context') if isinstance(request,dict) else None
        if not isinstance(context,dict) or context.get('mode')!='process_fixture':
            raise ValueError('Fixture approval cannot include channel extraction or malformed plans')
        identity=request.get('attempt_id')
        if not isinstance(identity,str) or not 1<=len(identity)<=120 or identity in identities:
            raise ValueError('Invalid or duplicate fixture attempt identity')
        identities.append(identity)
    return identities


def pending_manifest(plans):
    _attempt_ids(plans)
    return {'schema':PENDING_SCHEMA,'status':'PENDING_USER_APPROVAL',
        'dispatch_enabled':False,'approval_evidence':None,'family':FAMILY,
        'scope':'frozen_native_fixtures_only','concurrency':1,
        'max_attempts':len(plans),'seconds_per_attempt':MAX_SECONDS,
        'memory_bytes_per_attempt':MAX_MEMORY,'approved_attempts':0,
        'postprocessing':'native database access belongs inside each bounded attempt',
        'plans':deepcopy(plans)}


def validate_authority(ledger,authorization,plan):
    """Deny absent/pending/revised/unbound approval before reservation or launch."""
    if (not isinstance(authorization,dict) or set(authorization)!=
            {'ledger_root','family','timeout_seconds','memory_bytes','authority_ref'}):
        raise ValueError('Closed explicit extraction authorization required')
    from . import engineering_campaign
    if engineering_campaign.is_engineering_authority(ledger, authorization['authority_ref']):
        # The persisted campaign successor, when present, supersedes historical
        # time/count caps through the existing production admission path. Never
        # apply this exemption based on a prepared plan or a caller's null time.
        # Unrelated legacy two-fixture approvals below retain their exact limits.
        return engineering_campaign.validate_extraction(ledger, authorization, plan)
    _attempt_ids([plan])
    try:
        # One SQLite read snapshot prevents mixed current/event revisions.
        approval,events,_=ledger.store._snapshot(authorization['authority_ref'])
    except (KeyError,ValueError) as exc:
        raise ValueError('Applicable recorded extraction approval absent') from exc
    if (not isinstance(approval,dict) or approval.get('schema')!=SCHEMA or approval.get('status')!='APPROVED'
            or approval.get('id')!=authorization['authority_ref']
            or type(approval.get('revision')) is not int or approval['revision']!=1 or len(events)!=1
            or type(events[0].get('revision')) is not int or events[0]['revision']!=1
            or events[0].get('at')!=approval.get('updated_at')
            or events[0]['operation']!='user_approved_static_extraction'
            or not same(events[0]['state'],approval)):
        raise ValueError('Native extraction requires an unrevised explicit approval event')
    evidence=approval.get('approval_evidence')
    if (not isinstance(evidence,dict) or evidence.get('actor')!='user'
            or not isinstance(evidence.get('event_ref'),str) or not evidence['event_ref'].strip()):
        raise ValueError('Actual user approval evidence required')
    allocation=ledger.allocation
    ledger.validate_allocation(allocation)
    if (approval.get('campaign_id')!=allocation['campaign_id']
            or approval.get('family')!=FAMILY or authorization['family']!=FAMILY
            or approval.get('scope')!='frozen_native_fixtures_only'
            or type(approval.get('concurrency')) is not int or approval['concurrency']!=1):
        raise ValueError('Approval campaign, fixture scope or concurrency differs')
    plans=approval.get('plans')
    _attempt_ids(plans)
    if sum(same(plan,p) for p in plans)!=1:
        raise ValueError('Attempt not present in exact approved frozen plans')
    if (type(approval.get('max_attempts')) is not int or approval['max_attempts']!=len(plans)
            or allocation['families'].get(FAMILY)!=len(plans)):
        raise ValueError('Allocation attempt ceiling differs from approved subset')
    seconds=approval.get('seconds_per_attempt');memory=approval.get('memory_bytes_per_attempt')
    if (type(seconds) is not int or not 0<seconds<=MAX_SECONDS
            or type(memory) is not int or not 0<memory<=MAX_MEMORY
            or type(authorization['timeout_seconds']) is not int
            or not 0<authorization['timeout_seconds']<=seconds
            or type(authorization['memory_bytes']) is not int
            or not 0<authorization['memory_bytes']<=memory
            or authorization['timeout_seconds']>allocation['per_job_seconds']
            or authorization['memory_bytes']>allocation['ram_bytes']
            or allocation['per_job_seconds']>seconds
            or allocation['total_seconds']>seconds*len(plans)
            or allocation['ram_bytes']>memory):
        raise ValueError('Separate attempt time/memory ceilings exceeded; time cannot be pooled')
    return {'approval_id':approval['id'],'approval_revision':1,
            'attempt_id':plan['request']['attempt_id'],'physical_qualified':False}
