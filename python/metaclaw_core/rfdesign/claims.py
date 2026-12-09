"""Frozen sampled-case numerical claims. This module never authenticates a model.

Only a trusted server adapter may load raw artifacts and derive case metrics.
Caller records name artifacts, never supply values or admission booleans. The
server must retain the original frozen record outside the result request.
"""
from copy import deepcopy
from decimal import Decimal
from fractions import Fraction
from itertools import product
import math

from . import budget, units
from .records import closed, identifier, same

SCHEMA = 'metahz.rfdesign-frozen-requirement/v1'
POLICY = 'metahz.rfdesign-claim-policy/v1'
CLASSES = ('NUMERICAL_SIMULATION', 'MEASUREMENT', 'FORMAL_PROOF', 'SYNTHETIC')
UNCERTAINTIES = ('sampled_point', 'empirical_interval', 'certified_enclosure')
STATES = ('READY', 'BLOCKED_DEPENDENCY', 'STALE', 'INVALID_INPUT',
          'NUMERICAL_FAILURE', 'NOT_RUN', 'CANCELLED', 'BUDGET_EXHAUSTED')


def _strings(values, name, *, nonempty=False):
    if (not isinstance(values, list) or len(values)>16384 or (nonempty and not values)
            or any(not isinstance(v,str) or not v or len(v)>512 for v in values)
            or len(set(values))!=len(values)):
        raise ValueError(name+' must be a bounded unique string list')
    return values


def freeze_requirement(requirement, *, contract_revision_id, analysis_plan_revision_id,
                       binding, reference_plane_id, case_axes, evidence_classes,
                       uncertainty_policy, quality_check_ids, prerequisite_ids=None):
    """Capture the required domain before outputs exist; no authority is inferred."""
    budget.validate_requirement(requirement)
    identifier(contract_revision_id,'contract_revision_id')
    identifier(analysis_plan_revision_id,'analysis_plan_revision_id')
    identifier(reference_plane_id,'reference_plane_id')
    if not isinstance(binding,dict) or not binding:raise ValueError('Explicit source binding required')
    same(binding,binding)  # rejects nonfinite or nonportable source identity
    _strings(evidence_classes,'evidence_classes',nonempty=True)
    if any(e not in CLASSES for e in evidence_classes):raise ValueError('Unknown evidence class')
    if uncertainty_policy not in UNCERTAINTIES:raise ValueError('Unknown uncertainty policy')
    _strings(quality_check_ids,'quality_check_ids',nonempty=True)
    prerequisite_ids=[] if prerequisite_ids is None else prerequisite_ids
    _strings(prerequisite_ids,'prerequisite_ids')
    if not isinstance(case_axes,dict) or not case_axes or len(case_axes)>12:
        raise ValueError('Explicit bounded required case axes needed')
    for name,values in case_axes.items():
        identifier(name,'case_axes')
        if (not isinstance(values,list) or not values or len(values)>16384
                or any(type(v) not in (str,int) or isinstance(v,str) and (not v or len(v)>256) for v in values)
                or len({(type(v),v) for v in values})!=len(values)):
            raise ValueError('Case coordinates must be exact unique strings or integers')
    if math.prod(map(len,case_axes.values()))>16384:raise ValueError('Required case budget exceeded')
    scope=requirement['scope']
    mappings={'beam_request_ids':'beam_request_id','corner_ids':'corner_id','component_ids':'component_id'}
    for field,axis in mappings.items():
        if scope.get(field) and not same(scope[field],case_axes.get(axis)):
            raise ValueError('Required scope differs from case axis '+axis)
    if scope.get('conditions'):raise ValueError('Conditions need an explicit admitted case adapter')
    frequencies=scope.get('frequencies_hz')
    if frequencies or scope.get('frequency_band_hz'):
        actual=case_axes.get('frequency_hz',[])
        try:decimal_frequencies=[Decimal(str(v)) for v in actual]
        except Exception as exc:raise ValueError('Invalid exact frequency coordinate') from exc
        if (not actual or any(not f.is_finite() or f<=0 for f in decimal_frequencies)
                or len(set(decimal_frequencies))!=len(decimal_frequencies)):
            raise ValueError('Unique positive frequency cases required')
        if frequencies and set(decimal_frequencies)!={Decimal(str(v)) for v in frequencies}:
            raise ValueError('Frequency case coverage differs from requirement')
        band=scope.get('frequency_band_hz')
        if band and any(not Decimal(str(band[0]))<=f<=Decimal(str(band[1])) for f in decimal_frequencies):
            raise ValueError('Frequency cases exceed requirement band')
    namespace=':'.join(f'{len(v)}:{v}' for v in
                       (requirement['id'],contract_revision_id,analysis_plan_revision_id))
    # Axis insertion order is part of the retained full frozen identity.
    cases=[{'case_id':f'{namespace}:case_{i:05d}','coordinates':dict(zip(case_axes,coords))}
           for i,coords in enumerate(product(*case_axes.values()))]
    return deepcopy({'schema':SCHEMA,'policy_version':POLICY,'requirement':requirement,
        'contract_revision_id':contract_revision_id,'analysis_plan_revision_id':analysis_plan_revision_id,
        'binding':binding,'reference_plane_id':reference_plane_id,'case_axes':case_axes,'cases':cases,
        'evidence_classes':evidence_classes,'uncertainty_policy':uncertainty_policy,
        'quality_check_ids':quality_check_ids,'prerequisite_ids':prerequisite_ids})


def validate_frozen(record):
    fields=('schema','policy_version','requirement','contract_revision_id','analysis_plan_revision_id',
            'binding','reference_plane_id','case_axes','cases','evidence_classes','uncertainty_policy',
            'quality_check_ids','prerequisite_ids')
    closed(record,'frozen',fields)
    rebuilt=freeze_requirement(**{k:v for k,v in record.items() if k not in ('schema','policy_version','cases')})
    if not same(record,rebuilt):raise ValueError('Frozen requirement was altered or uses an unsupported policy')
    return record


def _interval_verdict(comparator, low, high, target):
    if comparator=='le':return 'PASS' if high<=target else 'FAIL' if low>target else 'UNKNOWN'
    if comparator=='ge':return 'PASS' if low>=target else 'FAIL' if high<target else 'UNKNOWN'
    if comparator=='between':
        return 'PASS' if target[0]<=low<=high<=target[1] else 'FAIL' if high<target[0] or low>target[1] else 'UNKNOWN'
    return 'PASS' if low==high==target else 'FAIL' if target<low or target>high else 'UNKNOWN'


def evaluate_claim(frozen, case_results, *, expected_binding, expected_frozen=None,
                   validate_evidence=None):
    """Evaluate a sampled numerical claim through a trusted raw-evidence adapter.

    Callback: validate_evidence(artifact_id, case=case, frozen=frozen). It must
    recompute the metric and verify quality against raw artifacts, not echo a
    client record. No callback or no independently retained frozen contract
    produces UNKNOWN. Every result is explicitly not physical qualification.
    """
    validate_frozen(frozen)
    cases={c['case_id']:c for c in frozen['cases']}
    if not isinstance(case_results,list) or len(case_results)>len(cases):raise ValueError('Invalid case result list')
    supplied={}
    for row in case_results:
        closed(row,'case_result',('case_id','artifact_id'))
        if row['case_id'] not in cases or row['case_id'] in supplied:raise ValueError('Unexpected or duplicate case')
        identifier(row['artifact_id'],'artifact_id');supplied[row['case_id']]=row['artifact_id']
    base={'policy_version':POLICY,'requirement_id':frozen['requirement']['id'],
        'contract_revision_id':frozen['contract_revision_id'],'analysis_plan_revision_id':frozen['analysis_plan_revision_id'],
        'verdict':'UNKNOWN','readiness':'BLOCKED_DEPENDENCY','coverage_complete':False,
        'required_cases':len(cases),'admitted_cases':0,'claim_scope':'sampled_numerical_only',
        'requirement_origin':frozen['requirement']['origin'],
        'requirement_authority_verified':False,
        'uncertainty_policy':frozen['uncertainty_policy'],'physical_qualified':False,'cases':[]}
    def blocked(reason,state='BLOCKED_DEPENDENCY'):
        return {**base,'readiness':state,'reason_code':reason}
    if not same(expected_binding,frozen['binding']):return blocked('SOURCE_BINDING_STALE','STALE')
    if expected_frozen is None:return blocked('INDEPENDENT_FROZEN_CONTRACT_REQUIRED')
    validate_frozen(expected_frozen)
    if not same(expected_frozen,frozen):return blocked('CONTRACT_CONTENT_STALE','STALE')
    if validate_evidence is None:return blocked('TRUSTED_RAW_EVIDENCE_ADAPTER_REQUIRED')
    if not callable(validate_evidence):raise ValueError('Trusted evidence adapter must be callable')
    requirement=frozen['requirement'];target=requirement['target']
    if target is None:return blocked('REPORTED_ONLY_NO_THRESHOLD')
    targets=target if requirement['comparator']=='between' else [target]
    quantities=[units.validate_quantity(t) for t in targets]
    if any((q['unit'],q['quantity_kind'])!=(quantities[0]['unit'],quantities[0]['quantity_kind']) for q in quantities):raise ValueError('Target quantity mismatch')
    target_numbers=[Fraction(str(q['value'])) for q in quantities]
    target_value=target_numbers if requirement['comparator']=='between' else target_numbers[0]
    intervals=[];details=[]
    for cid,case in cases.items():
        detail={'case_id':cid,'verdict':'UNKNOWN','readiness':'NOT_RUN','reason_code':'MISSING_CASE'}
        if cid in supplied:
            try:
                derived=validate_evidence(supplied[cid],case=deepcopy(case),frozen=deepcopy(frozen))
                closed(derived,'derived',('artifact_id','case_id','coordinates','metric_id','binding','reference_plane_id','evidence_class',
                    'execution_state','numerical_readiness','value','uncertainty','raw_refs','quality_checks','prerequisites','evidence_domains'))
                if derived['artifact_id']!=supplied[cid] or derived['case_id']!=cid:raise ValueError('Derived artifact/case identity differs')
                if derived['metric_id']!=requirement['metric'] or not same(derived['coordinates'],case['coordinates']):
                    raise ValueError('Derived metric or actual case coordinates differ')
                if not same(derived['binding'],frozen['binding']):
                    detail.update(readiness='STALE',reason_code='DERIVED_BINDING_STALE');details.append(detail);continue
                if derived['reference_plane_id']!=frozen['reference_plane_id']:raise ValueError('Reference plane differs')
                if derived['evidence_class'] not in frozen['evidence_classes']:raise ValueError('Evidence class is not admitted')
                if derived['evidence_class']=='FORMAL_PROOF':raise ValueError('A formal proof is not a sampled numerical metric')
                if derived['evidence_class']=='SYNTHETIC' and set(requirement['required_evidence']) & {'device_circuit','em_extracted','integrated_cosim','measured'}:
                    raise ValueError('Synthetic evidence cannot close a physical-domain requirement')
                if derived['execution_state']!='succeeded' or derived['numerical_readiness']!='READY':
                    state=derived['numerical_readiness']
                    detail.update(readiness=state if state in STATES and state!='READY' else 'NUMERICAL_FAILURE',reason_code='NUMERICAL_EVIDENCE_NOT_READY');details.append(detail);continue
                _strings(derived['raw_refs'],'raw_refs',nonempty=True)
                _strings(derived['evidence_domains'],'evidence_domains')
                if not set(requirement['required_evidence']).issubset(derived['evidence_domains']):raise ValueError('Required evidence domains absent')
                for name,required_ids in [('quality_checks',frozen['quality_check_ids']),('prerequisites',frozen['prerequisite_ids'])]:
                    checks=derived[name]
                    if not isinstance(checks,dict) or set(checks)!=set(required_ids):raise ValueError('Required '+name+' incomplete')
                    for check in checks.values():
                        closed(check,name,('verdict','evidence_refs'))
                        _strings(check['evidence_refs'],'evidence_refs',nonempty=True)
                        if check['verdict']!='PASS':raise ValueError('Evidence quality/prerequisite did not pass')
                value=units.validate_quantity(derived['value'])
                if not same(value,derived['value']) or (value['unit'],value['quantity_kind'])!=(quantities[0]['unit'],quantities[0]['quantity_kind']):raise ValueError('Derived metric must use exact canonical target quantity')
                uncertainty=derived['uncertainty']
                closed(uncertainty,'uncertainty',('kind','lower','upper','source_ref'))
                if uncertainty['kind']!=frozen['uncertainty_policy']:raise ValueError('Uncertainty policy differs')
                if not isinstance(uncertainty['source_ref'],str) or not uncertainty['source_ref']:raise ValueError('Uncertainty source required')
                bounds=[units.validate_quantity(uncertainty[k]) for k in ('lower','upper')]
                if any(not same(q,uncertainty[k]) or (q['unit'],q['quantity_kind'])!=(value['unit'],value['quantity_kind']) for q,k in zip(bounds,('lower','upper'))):raise ValueError('Uncertainty quantity differs')
                low,high=[Fraction(str(q['value'])) for q in bounds];point=Fraction(str(value['value']))
                if not low<=point<=high:raise ValueError('Invalid enclosing interval')
                if uncertainty['kind']=='sampled_point' and not low==point==high:raise ValueError('Point policy cannot contain an interval')
                if uncertainty['kind']=='certified_enclosure' and 'enclosure_certificate' not in frozen['quality_check_ids']:raise ValueError('Certified enclosure needs a trusted certificate check')
                intervals.append((low,high));detail.update(verdict=_interval_verdict(requirement['comparator'],low,high,target_value),
                    readiness='READY',reason_code='EVALUATED',artifact_id=supplied[cid])
            except (ValueError,TypeError,KeyError,OverflowError) as exc:
                detail.update(readiness='INVALID_INPUT',reason_code='EVIDENCE_CONTRACT_INVALID',message=str(exc))
        details.append(detail)
    complete=len(intervals)==len(cases)
    base.update(cases=details,coverage_complete=complete,admitted_cases=len(intervals))
    statistic=requirement['scope']['statistic']
    verdicts=[d['verdict'] for d in details]
    if statistic in ('pointwise','worst_case') and 'FAIL' in verdicts:
        return {**base,'verdict':'FAIL','readiness':'READY','reason_code':'QUALIFIED_CASE_VIOLATES_REQUIREMENT'}
    if not complete:
        state=next((s for s in ('INVALID_INPUT','STALE','NUMERICAL_FAILURE','CANCELLED','BUDGET_EXHAUSTED','BLOCKED_DEPENDENCY','NOT_RUN') if any(d['readiness']==s for d in details)),'BLOCKED_DEPENDENCY')
        return {**base,'readiness':state,'reason_code':'CASE_COVERAGE_INCOMPLETE'}
    if statistic in ('mean','percentile'):
        if statistic=='mean':
            low,high=[sum((v[i] for v in intervals),Fraction(0))/len(intervals) for i in (0,1)]
        else:
            rank=max(1,math.ceil(requirement['scope']['percentile']/100*len(intervals)))-1
            low,high=[sorted(v[i] for v in intervals)[rank] for i in (0,1)]
        verdict=_interval_verdict(requirement['comparator'],low,high,target_value)
    else:verdict='PASS' if all(v=='PASS' for v in verdicts) else 'UNKNOWN'
    if verdict=='PASS' and requirement['scope'].get('frequency_band_hz'):
        return {**base,'readiness':'BLOCKED_DEPENDENCY','reason_code':'CONTINUOUS_BAND_UNQUALIFIED'}
    return {**base,'verdict':verdict,'readiness':'READY',
            'reason_code':'THRESHOLD_INTERVAL_OVERLAP' if verdict=='UNKNOWN' else 'SAMPLED_REQUIREMENT_EVALUATED'}
