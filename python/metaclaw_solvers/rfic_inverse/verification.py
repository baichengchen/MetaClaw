"""Fresh, separately budgeted finalist comparison and coherent field recovery."""
from pathlib import Path
import uuid
import numpy as np

from metaclaw_core import yaml_io
from .objectives import amplifier_metrics,rank_key


def compact(entry):return {**entry,'layout':None,'circuit':None}


def qualified_finalist(entry,*,guards_admitted):
    return bool(entry.get('eligible') is True and entry['metrics']['stability_defined']
                and guards_admitted and entry.get('guard_stability_passed') is True)


def complete_verification(converged,entries,*,guards_admitted,field_proof):
    return bool(converged and any(qualified_finalist(e,guards_admitted=guards_admitted) for e in entries)
                and field_proof.get('passed') is True)


def final_operation_projection(ledger):
    """Project every charged operation; the shared ledger remains authoritative.

    Each fresh candidate consumes two static-conduction meshes, DC, compact AC, a native bank preparation,
    and a separate PNGF update. The baseline and one finalist each need final
    and refined evaluations. This check neither reserves nor enlarges a budget.
    """
    usage=ledger.snapshot()
    limit=ledger.allocation['families']['final']
    bundled=bool(usage.get('accounting_policy'))
    consumed=(usage.get('charged_family_counts',{}) if bundled else usage['counts']).get('final',0)
    operations=['static_conduction_coarse','static_conduction_fine','native_DC','native_compact_AC',
                'fresh_native_PNGF_bank','PNGF_material_update']
    required=4*len(operations)
    available=max(0,limit-consumed)
    required_units=4 if bundled else required
    return dict(evaluation_bundles=4,operations_per_bundle=operations,
        required_final_operations=required,consumed_final_operations=usage['counts'].get('final',0),
        available_final_operations=None if bundled else available,final_allocation=limit,
        family_accounting_unit='bundle' if bundled else 'operation',required_family_units=required_units,
        consumed_family_units=consumed,available_family_units=available,
        fits_frozen_allocation=available>=required_units,allocation_changed=False)


def refinement_error(coarse,refined):
    if (coarse['candidate_id']!=refined['candidate_id'] or coarse['parameters']!=refined['parameters']
            or coarse['partition_revision']!=refined['partition_revision']):raise ValueError('Refinement candidate binding mismatch')
    first_grid=coarse.get('numerical_grid');second_grid=refined.get('numerical_grid')
    if (not first_grid or not second_grid or first_grid.get('axes_m')==second_grid.get('axes_m')
            or second_grid.get('refinement_qualified') is not True):
        raise ValueError('An independently qualified different numerical grid is required; fresh same-mesh execution is not refinement')
    arrays=[]
    for entry in (coarse,refined):
        with np.load(Path(entry['artifacts']['directory'])/'coupled-response.npz',allow_pickle=False) as data:
            arrays.append((data['frequencies_Hz'].copy(),data['S'].copy()))
    if not np.array_equal(arrays[0][0],arrays[1][0]):raise ValueError('Refinement frequency grids differ')
    delta=float(np.max(np.abs(arrays[0][1]-arrays[1][1])))
    gains=[20*np.log10(np.maximum(np.abs(s[:,1,0]),1e-15)) for _,s in arrays]
    return dict(maximum_complex_S_change=delta,maximum_gain_change_dB=float(np.max(np.abs(gains[0]-gains[1]))))


def verify_finalists(evaluator,baseline,finalists):
    if not finalists:raise ValueError('An evaluated non-baseline finalist is required')
    campaign=evaluator.campaign;root=evaluator.root/'verification'/('attempt_'+uuid.uuid4().hex[:12])
    root.mkdir(parents=True,exist_ok=False)
    projection=final_operation_projection(evaluator.ledger)
    if not projection['fits_frozen_allocation']:
        reason=(f"Four fresh final/refined candidate bundles require {projection['required_family_units']} "
            f"final {projection['family_accounting_unit']} units and {projection['required_final_operations']} native operations; "
            f"only {projection['available_family_units']} family units remain in the frozen allocation")
        proof=dict(schema='metahz.rfic-finalist-verification/1',passed=False,candidates=[],
            gates=dict(P6=dict(status='blocked',reason=reason,budget_projection=projection),
                       P7=dict(status='blocked',reason='No qualified finalist verification; no field job launched')),
            fields=dict(passed=False,reason='Final verification allocation is insufficient'),
            promoted_finalists=0,budget_projection=projection,budget_decision=reason)
        yaml_io.write_yaml(root/'verification.yaml',proof,max_bytes=4*1024*1024)
        return proof
    selected=finalists[0]
    frequencies=sorted(set(campaign['analysis']['final_frequencies_Hz']+campaign['analysis']['guard_frequencies_Hz']))
    responses={}
    for candidate in (baseline,selected):
        pair=[]
        for fidelity in ('final','refined'):
            pair.append(evaluator.evaluate(candidate,fresh=True,frequencies_Hz=frequencies,family='final',fidelity=fidelity))
        responses[candidate['id']]=pair
    errors={identity:refinement_error(*pair) for identity,pair in responses.items()}
    converged=all(e['maximum_complex_S_change']<=campaign['numerical']['complex_S_refinement_max']
        and e['maximum_gain_change_dB']<=campaign['numerical']['gain_refinement_max_dB'] for e in errors.values())
    final=[responses[c['id']][1] for c in (baseline,selected)]
    # Gain/match constraints apply to the frozen in-band interval. Guard stability
    # is an additional eligibility gate, not an invented broadband gain target.
    for entry in final:
        full=entry['metrics'];entry['guard_metrics']=[row for row in full['frequencies'] if row['frequency_Hz'] in campaign['analysis']['guard_frequencies_Hz']]
        with np.load(Path(entry['artifacts']['directory'])/'coupled-response.npz',allow_pickle=False) as data:
            idx=[i for i,f in enumerate(data['frequencies_Hz']) if f in campaign['analysis']['final_frequencies_Hz']]
            entry['metrics']=amplifier_metrics(campaign['analysis']['final_frequencies_Hz'],data['S'][idx],full['dc_power_W'],campaign['specification'],metal_area_um2=full['metal_area_um2'])
        entry['guard_stability_passed']=bool(entry['guard_metrics']) and all(row['mu'] is not None and row['mu_prime'] is not None
            and row['mu']>=1. and row['mu_prime']>=1. for row in entry['guard_metrics'])
        entry['status']='completed_feasible' if entry['metrics']['feasible'] and entry['guard_stability_passed'] else 'completed_infeasible'
        # Verification produces its own immutable bound evaluation, preserving
        # the raw full-band native evaluation in its original file.
        path=root/(entry['id']+'.yaml');entry['artifacts']={**entry['artifacts'],'evaluation':str(path)}
        yaml_io.write_yaml(path,entry,max_bytes=16*1024*1024)
    guards_admitted=bool(campaign['analysis']['guard_frequencies_Hz'])
    eligible=[entry for entry in final if qualified_finalist(entry,guards_admitted=guards_admitted)]
    best=min(eligible,key=rank_key) if eligible else min(final,key=rank_key)
    field_proof=dict(passed=False,reason='Finalist numerical refinement or guard stability failed')
    if converged and eligible:
        from .pngf_adapter import recover_candidate_fields
        field_proof=recover_candidate_fields(evaluator,best,root/'fields',evaluator.ledger)
    gates=dict(P6=dict(status=('passed' if eligible else 'failed') if converged and guards_admitted else ('blocked' if converged else 'failed'),refinement=errors,
        guard_coverage=campaign['numerical']['guard_coverage'],in_band_refinement_passed=converged,
        guard_stability={entry['candidate_id']:entry['guard_stability_passed'] for entry in final}),
        P7=dict(status='passed' if field_proof.get('passed') is True else 'blocked',evidence=field_proof))
    proof=dict(schema='metahz.rfic-finalist-verification/1',passed=complete_verification(converged,final,guards_admitted=guards_admitted,field_proof=field_proof),
        baseline=compact(final[0]),selected=compact(best),candidates=[compact(e) for e in final],
        gates=gates,fields=field_proof,promoted_finalists=1,
        budget_projection=projection,
        budget_decision='Four fresh complete candidate evaluation bundles require at least 24 numerical operations; shared ledger checks every actual dispatch')
    yaml_io.write_yaml(root/'verification.yaml',proof,max_bytes=4*1024*1024)
    return proof
