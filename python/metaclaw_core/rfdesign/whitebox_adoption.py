"""Pure adoption preparation over the existing canonical revision transaction.

The returned project is a candidate, never a committed physical adoption. The
runtime owns atomic publication and actual device-aware verification jobs.
"""
from copy import deepcopy
from .project import PRODUCTS, _dependency_order, apply_transaction, validate_project
from .records import has_errors, same


def transitive_products(changed):
    """Use the existing product graph; preserve independent analytical artifacts."""
    affected=set(changed)
    if not affected<=set(PRODUCTS):raise ValueError('Unknown canonical product')
    for name in _dependency_order():
        _,parents,_ = PRODUCTS[name]
        if any(parent in affected for parent in parents):affected.add(name)
    return [name for name in PRODUCTS if name in affected]


def interface_diff(before,after):
    """Compare complete physical interface projections, not friendly pin names."""
    fields=('external_pins','terminals','ports','supplies','keepouts','validity_domain')
    missing=[name for name in fields if name not in before or name not in after]
    changed=[name for name in fields if not same(before.get(name),after.get(name))]
    return {'changed_fields':changed,'incomplete_fields':missing,
            'parent_reroute_required':bool(missing or set(changed)&{'external_pins','terminals','ports','supplies','keepouts'}),
            'before':{k:deepcopy(before.get(k)) for k in fields},
            'after':{k:deepcopy(after.get(k)) for k in fields}}


def prepare_adoption(project,transaction,*,baseline,candidate,baseline_projection=None,candidate_projection=None):
    """CAS/idempotency preview; no stale geometry/results or physical gate bypass."""
    if has_errors(validate_project(project)):raise ValueError('Valid canonical parent required')
    expected={'project_id':project['project_id'],'design_id':project['design_id'],
        'architecture':project['architecture'],'design_revision_id':project['revision']['design_revision_id']}
    if baseline.get('binding')!=expected:raise ValueError('Baseline white-box source differs from parent')
    from .whitebox import validate_whitebox
    validate_whitebox(project,baseline,layout_projection=baseline_projection)
    result=apply_transaction(project,transaction)
    if result['status'] not in ('applied','replayed'):
        return {'schema':'metahz.rfdesign-whitebox-adoption-plan/v1','status':result['status'],
                'transaction':deepcopy(result),'committed':False,'native_jobs_launched':0}
    draft=result['project'];binding=dict(expected,design_revision_id=draft['revision']['design_revision_id'])
    if candidate.get('binding')!=binding:raise ValueError('Candidate was not compiled from exact transaction revision')
    validate_whitebox(draft,candidate,layout_projection=candidate_projection)
    if candidate.get('source_projection') is None or baseline.get('source_projection') is None:
        raise ValueError('Both white-box source projections are mandatory')
    from .process_geometry import source_input
    if not same(candidate['source_projection'],source_input(draft)) or not same(baseline['source_projection'],source_input(project)):
        raise ValueError('Candidate source parameters differ from canonical transaction')
    old={c['component_id']:c for c in baseline['components']};new={c['component_id']:c for c in candidate['components']}
    if old.keys()!=new.keys():raise ValueError('Component roster changed; explicit architecture migration required')
    changes=[]
    for cid in old:
        if same(old[cid],new[cid]):continue
        diff=interface_diff(old[cid]['interface'],new[cid]['interface'])
        changes.append({'component_id':cid,'interface_diff':diff,
            'source_changed':not same(old[cid].get('source'),new[cid].get('source'))
                or not same(old[cid].get('source_parameters'),new[cid].get('source_parameters')),
            'device_or_parameter_change':not same(old[cid].get('devices'),new[cid].get('devices'))})
    invalidated=transitive_products(('physical_model','channel_state_models')) if changes else []
    checks=['source_authenticity','physical_terminal_connectivity','process_drc','device_aware_lvs',
            'parasitic_ownership','loaded_channel_both_states'] if changes else []
    return {'schema':'metahz.rfdesign-whitebox-adoption-plan/v1','status':'blocked_pending_verification' if changes else 'no_component_change',
        'binding':expected,'candidate_binding':binding,'transaction_request':deepcopy(transaction),
        'candidate_project':draft,'component_changes':changes,'invalidated_products':invalidated,
        'required_checks':checks,'blocked_component_ids':[c['component_id'] for c in candidate['components'] if c['status']!='source_valid'],
        'optimization_decision':{'status':'blocked_no_qualified_physical_objective','candidate_rank':None,
            'field_driven_qualification':False,'reason':'Source/mask changes and historical fixture metrics do not establish loaded physical RF improvement'},
        'committed':False,'physical_qualified':False,'native_jobs_launched':0,
        'publication_rule':'Runtime must verify exact candidate artifacts and required physical gates before atomic parent adoption; this plan is not approval.'}
