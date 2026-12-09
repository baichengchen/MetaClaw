"""Retain geometric finding populations without inventing extracted causes."""
from copy import deepcopy
from urllib.parse import quote

SCHEMA = 'metahz.rfic-extraction-finding-crosswalk/1'


def from_routing_audit(audit, *, source_ref):
    """Expand exact master findings into their recorded placed-instance scope.

    Net opens and missing access records are different populations. Their sum
    does not establish a unique physical defect count. This performs no
    extraction, geometry repair, or body-region inference.
    """
    if audit.get('schema') != 'metahz.rfic-process-routing-audit/1':
        raise ValueError('Retained canonical routing audit required')
    if not isinstance(source_ref, str) or not source_ref:
        raise ValueError('Retained source evidence locator required')
    binding = {key: audit[key] for key in ('artifact_id','design_id','design_revision_id','architecture','stack_id')}
    if any(not isinstance(v,str) or not v for v in binding.values()):
        raise ValueError('Exact source binding required')
    instances = audit['instances']; masters = audit['masters']
    if not isinstance(instances,list) or not instances or len(instances)>32:
        raise ValueError('Bounded actual instance inventory required')
    if len({i['component_id'] for i in instances}) != len(instances):
        raise ValueError('Duplicate placed component identity')
    findings=[]; populations={'open_logical_nets':[], 'unresolved_device_accesses':[]}
    for instance in instances:
        cid=instance['component_id']; mid=instance['master_id']; source=instance['source_component_id']
        report=masters[mid]['report']
        if report['component_id'] != source or any(report[k]!=binding[k] for k in ('design_id','design_revision_id','architecture')):
            raise ValueError('Master report source binding differs from placed instance')
        if instance.get('rotation_deg') != 0 or instance.get('scale') != 1:
            raise ValueError('Only retained unscaled translated audit semantics are supported')
        def mapped(identity):
            if not isinstance(identity,str) or not identity.startswith(source+'.'):
                raise ValueError('Finding terminal identity is outside its source instance')
            return cid+identity[len(source):]
        def add(population,local_identity,terminals,detail,locator,observed=None):
            if not isinstance(terminals,list) or not terminals or len(set(terminals))!=len(terminals):
                raise ValueError('Finding requires distinct original terminal identities')
            identity='routing:'+quote(binding['artifact_id'],safe='')+':'+quote(cid,safe='')+':'+population+':'+quote(local_identity,safe='')
            findings.append({'id':identity,'population':population,'component_id':cid,
                'source_checker':report.get('checker_revision','historical_checker_revision_not_recorded'),
                'intended_terminal_ids':[mapped(t) for t in terminals],
                'source_terminal_ids':deepcopy(terminals),'detail':detail,
                'observed_geometry':deepcopy(observed), 'instance_transform':deepcopy(instance),
                'source_ref':source_ref, 'source_locator':locator,
                'status':'unresolved','cause':'NOT_ESTABLISHED','physical_qualified':False})
            populations[population].append(identity)
        for index,net in enumerate(report['nets']):
            if net['status']=='open':
                add('open_logical_nets',net['net'],net['terminal_ids'],net['net'],
                    f'/masters/{mid}/report/nets/{index}',
                    {'conductive_group_ids':deepcopy(net['conductive_group_ids']),
                     'coordinate_frame':masters[mid]['coordinate_frame']})
        for index,blocker in enumerate(report['blockers']):
            if blocker['code']=='DEVICE_TERMINAL_GEOMETRY_MISSING':
                add('unresolved_device_accesses','|'.join(blocker['object_ids']),blocker['object_ids'],blocker['detail'],
                    f'/masters/{mid}/report/blockers/{index}',
                    {'body_region':None,'contact_path':None,'reason':'No recognized body region/contact was emitted by this geometric checker'})
    if len({f['id'] for f in findings})!=len(findings):
        raise ValueError('Duplicate retained finding identity')
    counts={key:len(value) for key,value in populations.items()}
    summary=audit['summary']
    if (counts['open_logical_nets']!=summary['open_net_count'] or
            counts['unresolved_device_accesses']!=summary['missing_device_terminal_count']):
        raise ValueError('Recovered findings disagree with retained population counts')
    return {'schema':SCHEMA,'source_binding':binding,'source_ref':source_ref,
        'scope':{'component_ids':sorted(i['component_id'] for i in instances),
                 'semantics':'BEOL geometric net screen and unresolved model-terminal access; not device-aware extraction'},
        'findings':findings,'populations':populations,'counts':counts,
        'unique_physical_defect_count':None,
        'current_extraction':{'status':'NOT_EXECUTED','result_ref':None},
        'relations':[], 'causes':[], 'physical_qualified':False}


def candidate_overlaps(baseline):
    """Report within-baseline terminal overlaps, never confirmed same causes."""
    if baseline.get('schema')!=SCHEMA:
        raise ValueError('Canonical finding baseline required')
    findings=baseline['findings']; result=[]
    for index,left in enumerate(findings):
        for right in findings[index+1:]:
            if left['population']==right['population']:
                continue
            shared=sorted(set(left['intended_terminal_ids'])&set(right['intended_terminal_ids']))
            if shared:
                result.append({'from':left['id'],'to':right['id'],'relation':'possible_terminal_overlap',
                    'shared_terminal_ids':shared,'common_cause_established':False,
                    'requires':'Actual recognized device/region/contact and controlled causal evidence'})
    return result
