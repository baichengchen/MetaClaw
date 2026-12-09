"""Closed routing bias planning and fresh finite-cap/native binding.

This module dispatches no process. A suggested supply is a prospective probe,
not a prediction that its actual transistor point is admitted. Failed points
remain in the ordered twelve-entry history. Neither reaching the target nor
compiling all eighteen AC terminal equations is physical qualification.
"""
from copy import deepcopy
import math

from . import conditional_native_bias60 as native_dc
from . import routing60
from .routing_interface60 import compile_routing_interface
from .technology60 import PDK_ROOT, model_limits, validate_operating_point

SCHEMA = 'metahz.rfic60-routing-bias-observation/1'
POLICY = 'routing_native_probe0p70_step0p04_headroom0p01_bisect12_v1'
POLICY_V2 = 'routing_native_probe0p82_step0p04_headroom0p01_remaining11_v2'


def search_policy(protocol, *, policy=POLICY):
    """Freeze the selection rule before observing any new native result."""
    routing60.validate_protocol(protocol)
    if policy not in (POLICY,POLICY_V2):raise ValueError('Explicit named prospective search policy required')
    result=dict(policy=policy, protocol=deepcopy(protocol), first_supply_V=.70 if policy==POLICY else .82,
        maximum_upward_step_V=.04, minimum_step_V=1e-6,
        measured_VBE_headroom_V=.01, minimum_VBE_slope_envelope=1.,
        observed_positive_VBE_slope_multiplier=2., maximum_evaluations=12,
        bracket_method='bisection', upper_endpoint_is_not_an_automatic_probe=True,
        stop_on_numerical_or_model_failure=True, current_readback_required=True,
        accepted_bias=False, physical_qualification=False, native_calls=0)
    if policy==POLICY_V2:
        result.update(maximum_evaluations=11,prior_issued_evaluations=1,aggregate_maximum_evaluations=12,
            first_global_trial_index=2,prior_failed_observation_used_for_search=False)
    return result


def _finite(value):
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError('Finite actual numeric bias observation required')
    return float(value)


def _checks(protocol,ic,ib,ie,vbe,vce,vbc,temp,numerical):
    model=True
    try:validate_operating_point(dict(vbe_V=vbe,vce_V=vce,collector_current_A=ic,temperature_C=temp),nx=10)
    except ValueError:model=False
    return dict(numerical=numerical,model=model,
        target=abs(ic-protocol['collector_target_A'])<=protocol['target_tolerance_A'],
        collector_cap=0<ic<=protocol['collector_max_A'],
        emitter_cap=abs(ie)<=protocol['emitter_absolute_max_A'],
        base_cap=abs(ib)<=protocol['base_absolute_max_A'],forward_active=vbc<=0,
        reference_temperature=temp<=protocol['maximum_reference_temperature_C'])


def electrical_observation(trial, point, *, policy=POLICY):
    """Pure derived summary; callers must use the raw replay entry for evidence.

    This helper deliberately cannot accept a bias or authorize AC. Its result
    can guide a next probe only; model, source and current evidence is reopened
    separately at the final freeze.
    """
    protocol=trial['routing_protocol'];search_policy(protocol,policy=policy)
    if (not isinstance(trial.get('bias_trial'),dict) or point.get('candidate_id')!=trial['candidate_id']
            or point.get('bias')!=trial['bias'] or point.get('schema')!=native_dc.SCHEMA):
        raise ValueError('Actual point must bind the exact canonical bias trial')
    q=point['devices']['Q1'];v=q['terminal_voltages_V'];i=q['terminal_currents_into_A']
    if set(v)!={'C','B','E','BN'} or set(i)!=set(v):raise ValueError('All four Q1 terminals required')
    v={k:_finite(x) for k,x in v.items()};i={k:_finite(x) for k,x in i.items()}
    temp=_finite(q['temperature_C']);ic=i['C'];vbe=v['B']-v['E'];vce=v['C']-v['E'];vbc=v['B']-v['C']
    checks=_checks(protocol,ic,i['B'],i['E'],vbe,vce,vbc,temp,point['metrics']['numerical_gates_passed'] is True)
    return dict(schema=SCHEMA,policy=policy,trial_id=trial['candidate_id'],
        geometry_candidate_id=trial['bias_trial']['geometry_candidate_id'],
        base_supply_V=_finite(trial['bias']['base_bias_supply_V']),collector_current_A=ic,
        base_current_A=i['B'],emitter_current_A=i['E'],vbe_V=vbe,vce_V=vce,vbc_V=vbc,
        temperature_C=temp,checks=checks,electrical_target_passed=all(checks.values()),
        native_raw_directory=point['raw_directory'],current_reference_gate_evaluated=False,
        accepted_bias=False,physical_qualification=False)


def read_trial_observation(trial,reduction,run_directory,*,solver_receipt=None,pdk_root=PDK_ROOT,policy=POLICY):
    """Reconstruct the trial and reopen all26 voltages/all18 native currents.

    Out-of-range native points are retained as failed observations. They cannot
    be used for AC admission by the strict native point validator.
    """
    routing60.validate_routing_bias_source(trial,pdk_root=pdk_root)
    point=native_dc.readback_native_point(trial,reduction,run_directory,
        solver_receipt=solver_receipt,pdk_root=pdk_root)
    return dict(point=point,observation=electrical_observation(trial,point,policy=policy))


def _decision(protocol,history,*,policy=POLICY):
    frozen=search_policy(protocol,policy=policy);maximum=frozen['maximum_evaluations']
    def result(status,voltage=None,reason=None):
        return dict(status=status,next_base_supply_V=voltage,reason=reason,
            observations_used=len(history),remaining_evaluations=maximum-len(history),
            accepted_bias=False,AC_admitted=False,physical_qualification=False)
    if not history:return result('probe',frozen['first_supply_V'],'Frozen initial low-supply probe' if policy==POLICY else 'Separate prospective0.82V probe; original failed evaluation remains spent')
    last=history[-1];checks=last['checks']
    if not checks['numerical'] or not checks['model']:
        return result('stop',reason='Retain failed actual numerical/model point; no automatic continuation')
    if last['electrical_target_passed']:
        return result('target_pending_current_replay',reason='Fresh every-cut/neck current replay and final native binding required')
    if len(history)==maximum:return result('stop',reason='Frozen twelve-evaluation budget exhausted')
    low=[r for r in history if r['collector_current_A']<protocol['collector_target_A'] and
         all(value for key,value in r['checks'].items() if key!='target')]
    high=[r for r in history if r['collector_current_A']>=protocol['collector_target_A']]
    if low and high:
        a=max(low,key=lambda r:r['base_supply_V']);b=min(high,key=lambda r:r['base_supply_V'])
        if a['base_supply_V']>=b['base_supply_V']:
            return result('stop',reason='Observed current is not a monotone supply bracket')
        voltage=(a['base_supply_V']+b['base_supply_V'])/2
    else:
        if not all(value for key,value in checks.items() if key!='target'):
            return result('stop',reason='Current, temperature or forward-active cap failed before target bracket')
        if last['collector_current_A']>=protocol['collector_target_A']:
            return result('stop',reason='First probe exceeds target; no lower supply permitted by protocol')
        voltage=last['base_supply_V']+.04
    # Even a bracket midpoint must respect the actual measured VBE headroom
    # of its lower neighbor. This empirical envelope is not a guaranteed model
    # predictor, so the next actual point is always independently validated.
    lower=[r for r in history if r['base_supply_V']<voltage]
    if not lower:return result('stop',reason='No measured lower-supply point for model-headroom admission')
    anchor=max(lower,key=lambda r:r['base_supply_V']);slope=1.
    for a in history:
        dv=anchor['base_supply_V']-a['base_supply_V']
        if dv>0:slope=max(slope,2*(anchor['vbe_V']-a['vbe_V'])/dv)
    headroom=model_limits()['vbe_valid_V'][1]-.01-anchor['vbe_V']
    voltage=min(voltage,anchor['base_supply_V']+max(0.,headroom)/slope,protocol['base_supply_bracket_V'][1])
    voltage=round(voltage,12)
    if voltage-anchor['base_supply_V']<1e-6 or any(abs(voltage-r['base_supply_V'])<1e-9 for r in history):
        return result('stop',reason='No distinct probe remains within measured model headroom')
    return result('probe',voltage,'Measured-headroom bounded probe or bracket bisection')


def suggest_next_bias(protocol,history,*,policy=POLICY):
    """Replay exact ordered policy; never trust the history as native evidence."""
    frozen=search_policy(protocol,policy=policy)
    if not isinstance(history,list) or len(history)>frozen['maximum_evaluations']:raise ValueError('Ordered at-most-twelve history must fit remaining aggregate trial budget')
    identifiers=set();root=None
    for index,row in enumerate(history):
        if (not isinstance(row,dict) or row.get('schema')!=SCHEMA or row.get('policy')!=policy
                or not isinstance(row.get('trial_id'),str) or row['trial_id'] in identifiers
                or row.get('accepted_bias') is not False or row.get('physical_qualification') is not False):
            raise ValueError('Distinct retained conditional trial observations required')
        identifiers.add(row['trial_id']);root=row['geometry_candidate_id'] if root is None else root
        if row['geometry_candidate_id']!=root:raise ValueError('One frozen geometry per bias history required')
        if policy==POLICY_V2 and row['trial_id']!=root+f'_bias_{index+2:02d}':
            raise ValueError('Distinct global trial identity must account for the prior issued point')
        expected=_decision(protocol,history[:index],policy=policy)
        if expected['status']!='probe' or _finite(row['base_supply_V'])!=expected['next_base_supply_V']:
            raise ValueError('Bias history departed from the frozen prospective selection policy')
        for key in ('collector_current_A','base_current_A','emitter_current_A','vbe_V','vce_V','vbc_V','temperature_C'):
            _finite(row[key])
        checks=row.get('checks',{})
        if set(checks)!={'numerical','model','target','collector_cap','emitter_cap','base_cap','forward_active','reference_temperature'} or any(type(v) is not bool for v in checks.values()):
            raise ValueError('Complete explicit measured electrical checks required')
        expected_checks=_checks(protocol,row['collector_current_A'],row['base_current_A'],row['emitter_current_A'],
            row['vbe_V'],row['vce_V'],row['vbc_V'],row['temperature_C'],checks['numerical'])
        if checks!=expected_checks:raise ValueError('Checks differ from actual recorded electrical values')
        if type(row.get('electrical_target_passed')) is not bool or row['electrical_target_passed']!=all(checks.values()):
            raise ValueError('Electrical target summary is inconsistent')
    return _decision(protocol,history,policy=policy)


def prepare_trial_reduction(root_scene,root_descriptor,trial,raw_arrays,cad,contract,basis_directory,*,
                            completion_path,memory_budget_bytes,checkpoint,pdk_root=PDK_ROOT,basis_context=None):
    """Reopen the exact geometry-root basis before rebinding a new supply.

    No root result flags or old point are copied. The default independently
    replays all conductor/material/cap data and paired numerical states. An
    optional opaque context reuses one complete replay in this owning process;
    every exact input is compared and immutable numeric views are returned. Only the
    canonical bias trial supplies the new identity/base voltage.
    """
    from .candidate_static_basis60 import read_candidate_basis
    routing60.validate_routing_source(root_scene,pdk_root=pdk_root)
    routing60.validate_routing_bias_source(trial,pdk_root=pdk_root)
    if (trial['bias_trial']['geometry_candidate_id']!=root_scene['candidate_id']
            or trial['routing_protocol']!=root_scene['routing_protocol']
            or any(trial[key]!=root_scene[key] for key in ('layout','partition','numerical_geometry','domain','technology'))):
        raise ValueError('Trial must retain the exact independently reconstructed geometry root')
    descriptor=compile_routing_interface(trial,pdk_root=pdk_root)
    if any(descriptor[k]!=root_descriptor[k] for k in ('unique_caps','ports','external_conductors','numerical_electrodes','source_incidence')):
        raise ValueError('Trial contact/source/material geometry differs from fresh basis')
    if basis_context is None:
        replay=read_candidate_basis(raw_arrays,cad,contract,root_descriptor,root_scene,basis_directory,
            completion_path=completion_path,memory_budget_bytes=memory_budget_bytes,checkpoint=checkpoint,pdk_root=pdk_root)
    else:
        from .candidate_basis_context60 import replay_context
        replay=replay_context(basis_context,raw_arrays,cad,contract,root_descriptor,root_scene,basis_directory,
            completion_path=completion_path,memory_budget_bytes=memory_budget_bytes,checkpoint=checkpoint,pdk_root=pdk_root)
    r=replay['numerical_reduction']
    reduction=native_dc.bind_reduction(trial,descriptor,replay['bound']['system'].contact_ids,
        r['G_S'],r['independent_joule_gram'],pdk_root=pdk_root)
    return dict(descriptor=descriptor,reduction=reduction,basis_replay=replay,
        trial_id=trial['candidate_id'],geometry_candidate_id=root_scene['candidate_id'],
        fresh_basis_replayed=True,old_operating_point_inherited=False,accepted_bias=False,
        basis_replay_scope='owning_process_once' if basis_context is not None else 'this_call',
        AC_admitted=False,physical_qualification=False,native_calls=0)


def _current_reference_gate(fields,point,root_scene,protocol):
    """Measured reference criterion only, never a lifetime/crowding signoff."""
    from .candidate_dc_fields60 import SCHEMA as FIELD_SCHEMA, FRACTIONS
    names={v['object_id'] for v in root_scene['numerical_geometry']['conductors']}
    rows=[v for v in fields['objects'] if v['physical_scene_object']]
    if (fields.get('schema')!=FIELD_SCHEMA or fields.get('candidate_id')!=root_scene['candidate_id']
            or len(rows)!=len(names) or {v['object_id'] for v in rows}!=names
            or fields.get('terminal_voltages_V')!=point['node_voltages_V']
            or fields.get('all_physical_objects_observed') is not True
            or fields.get('all_requested_section_areas_verified') is not True
            or fields.get('fragment_loss_counted_once') is not True):
        raise ValueError('Complete actual-point object/current-section observation required')
    maximum=0.
    for row in rows:
        via=row['layer'].startswith(('Via','TopVia')) or row['layer']=='Cont'
        expected={(axis,f) for axis in ((2,) if via else (0,1)) for f in FRACTIONS}
        sections=row['sections']
        if (len(sections)!=len(expected) or {(v['axis'],v['fraction']) for v in sections}!=expected
                or row.get('requested_sections')!=len(expected) or row.get('complete_section_area_verified') is not True):
            raise ValueError('Every prescribed metal-axis/via-cut section required')
        for v in sections:
            current=_finite(v['absolute_current_A']);reference=_finite(v['PDK_reference_current_A'])
            if current<0 or reference<=0:raise ValueError('Positive PDK reference and absolute flux required')
            maximum=max(maximum,current/reference)
    joule=_finite(fields['complete_original_cell_Joule_W']);native=_finite(point['metrics']['independent_basis_Joule_W'])
    error=abs(joule-native)/max(abs(joule),abs(native),1e-300)
    if error>1e-10:raise ValueError('Actual field Joule differs from the reopened native point')
    return dict(passed=maximum<=1/protocol['current_margin'],
        maximum_absolute_flux_to_PDK_reference=maximum,maximum_allowed_ratio=1/protocol['current_margin'],
        complete_objects=len(rows),actual_native_Joule_relative_error=error,
        criterion='All fixed physical metal-axis/via-cut sections satisfy the frozen1.5 current-reference margin',
        limited_to_prescribed_sections=True,lifetime_signoff=False,crowding_qualified=False,
        mesh_convergence_verified=False,physical_qualification=False)


def freeze_bias_for_ac(root_scene,root_descriptor,trial_records,raw_arrays,cad,contract,basis_directory,*,
                       completion_path,memory_budget_bytes,checkpoint,pdk_root=PDK_ROOT,include_context=False,basis_context=None,policy=POLICY):
    """Fresh basis + every native history point + final current replay, no run.

    ``trial_records`` is the supervisor's complete ordered history, each with
    exactly trial, run_directory and solver_receipt. The separate owned ledger
    still enforces all issued evaluations, including failed processes without
    readable native data. This importer cannot prove that omitted runs never
    occurred or authenticate a caller-supplied execution receipt.

    Returns a conditional frozen point/deck only if every numerical, target,
    model and measured reference-current criterion passes. A failed current
    criterion returns its complete observations with no AC deck. External EM,
    physical interface, native provenance and spatial convergence stay open.
    ``include_context`` adds only the freshly replayed in-memory reduction and
    descriptor for an immediate AC reader; callers must not persist this context
    as native evidence. The default persisted-result shape is unchanged.
    ``basis_context`` may reuse the owning DC operation's one full immutable
    replay. Every native history point and final physical current section are
    still independently observed; no context is read from a serialized receipt.
    """
    from . import native60
    from .candidate_dc_fields60 import observe_current_fields
    maximum=search_policy(root_scene['routing_protocol'],policy=policy)['maximum_evaluations']
    if not isinstance(trial_records,list) or not 1<=len(trial_records)<=maximum:
        raise ValueError('Complete bounded ordered native trial history required')
    if any(not isinstance(r,dict) or set(r)!={'trial','run_directory','solver_receipt'} for r in trial_records):
        raise ValueError('Exact original trial/native-directory/receipt history required')
    last=trial_records[-1];trial=last['trial'];protocol=root_scene['routing_protocol']
    context_args={} if basis_context is None else dict(basis_context=basis_context)
    prepared=prepare_trial_reduction(root_scene,root_descriptor,trial,raw_arrays,cad,contract,basis_directory,
        completion_path=completion_path,memory_budget_bytes=memory_budget_bytes,checkpoint=checkpoint,pdk_root=pdk_root,**context_args)
    replay=prepared['basis_replay'];numerical=replay['numerical_reduction'];history=[];points=[]
    for record in trial_records:
        checkpoint();source=record['trial']
        routing60.validate_routing_bias_source(source,pdk_root=pdk_root)
        if (source['bias_trial']['geometry_candidate_id']!=root_scene['candidate_id']
                or source['routing_protocol']!=protocol):
            raise ValueError('Every native history point must belong to the same frozen geometry/protocol')
        descriptor=compile_routing_interface(source,pdk_root=pdk_root)
        reduction=native_dc.bind_reduction(source,descriptor,replay['bound']['system'].contact_ids,
            numerical['G_S'],numerical['independent_joule_gram'],pdk_root=pdk_root)
        policy_args={} if policy==POLICY else dict(policy=policy)
        read=read_trial_observation(source,reduction,record['run_directory'],
            solver_receipt=record['solver_receipt'],pdk_root=pdk_root,**policy_args)
        history.append(read['observation']);points.append(read['point'])
        suggest_next_bias(protocol,history,policy=policy)
    if suggest_next_bias(protocol,history,policy=policy)['status']!='target_pending_current_replay':
        raise ValueError('Actual reopened history does not end at the frozen electrical target')
    point=points[-1]
    native_dc.validate_native_point(trial,prepared['reduction'],point,pdk_root=pdk_root)
    fields=observe_current_fields(replay,point['node_voltages_V'],root_scene,contract,raw_arrays,cad,
        memory_budget_bytes=memory_budget_bytes,checkpoint=checkpoint)
    gate=_current_reference_gate(fields,point,root_scene,protocol)
    deck=None;regular=None
    if gate['passed']:
        deck,regular=native60.compile_deck(trial,prepared['reduction'],point,protocol['RF_frequencies_hz'],pdk_root=pdk_root)
    result=dict(schema='metahz.rfic60-routing-bias-freeze/1',policy=search_policy(protocol,policy=policy),
        geometry_candidate_id=root_scene['candidate_id'],trial=deepcopy(trial),observed_history=history,
        source_dc=point,current_reference_gate=gate,current_field_observations=fields,
        frequencies_hz=deepcopy(protocol['RF_frequencies_hz']),source_columns=18,
        AC_deck=deck,regular_frequency_grid=regular,accepted_bias=gate['passed'],
        conditional_AC_deck_prepared=gate['passed'],rebias_after_RF=False,
        all_original_native_terminals_retained=True,old_DC_or_AC_inherited=False,
        native_evidence_verified=False,aggregate_issued_run_budget_verified=False,
        physical_qualification=False,physical_interface_qualified=False,
        mesh_convergence_verified=False,native_calls=0)
    if include_context:
        result['prepared_context']=dict(reduction=prepared['reduction'],descriptor=prepared['descriptor'])
    return result
