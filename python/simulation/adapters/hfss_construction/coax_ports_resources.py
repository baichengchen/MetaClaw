"""Resource/completion proof for an actual 2D-only HFSS port eigensolve.

Port-adaptation completion is distinct from achieved DeltaZo convergence. A
configured tolerance or a 3D DeltaS record never supplies the missing scalar.
"""
from __future__ import annotations
import re

from . import coax_ports_only as ports
from . import quantities

SCHEMA=ports.RESOURCE_SCHEMA


def require(ok,message):
    if not ok:raise ValueError('HFSS ports-only resource proof: '+message)


def from_study(study,*,excitation_count):
    ports.setup_policy(study)
    require(excitation_count==6 and study.get('outputs')==[ports.output_spec()], 'Exactly six natural modes and their typed Gamma export required')
    policy=study['solver_hints']['coax_ports_only_policy']
    return ports.resource_contract(policy['port_accuracy_percent'],policy.get('triangle_refinement'),
        curved_surface=policy.get('curved_surface'),curved_extension=policy.get('curved_extension'))


def triangle_statistics(lines):
    """Read actual named port counts; no inference from requested settings."""
    rows=[]
    for i,line in enumerate(lines):
        matches=re.findall(r'\b(P\d+) Triangles:\s*(\S+?)(?=,|\s|$)',line)
        if not matches:continue
        require(len(matches)==2 and {p for p,_ in matches}=={'P1','P2'},
            'Exact two-port native triangle-count roster required')
        require(all(re.fullmatch(r'\d+',n) is not None for _,n in matches),
            'Native triangle counts must be exact positive integer literals')
        counts={p:int(n) for p,n in matches}
        require(all(n>0 for n in counts.values()),'Positive actual native port triangle counts required')
        rows.append({'line':i+1,'raw':line,'counts':counts})
    return {'native_count_rows':rows,'final_reported_counts':rows[-1]['counts'] if rows else None,
        'counts_are_observed_not_inferred_from_properties':True,'mesh_connectivity_identity_verified':False}


def distinct_triangle_refinement(previous,current):
    a=previous.get('final_reported_counts');b=current.get('final_reported_counts')
    valid=all(isinstance(v,dict) and set(v)=={'P1','P2'}
        and all(type(n) is int and n>0 for n in v.values()) for v in [a,b])
    changed=valid and all(b[p]>a[p] for p in ['P1','P2'])
    return {'distinct_spatial_refinement_established':bool(changed),'previous_actual_counts':a,
        'current_actual_counts':b,'criterion':'Strictlyincreased actualtrianglecount on BOTHports; equalcounts leave connectivity/distinctness unknown',
        'native_scalar_DeltaZo_achieved_known':False}


def assess(raw,*,expected_project,expected_design,expected_setup,expected_frequency,contract):
    accuracy=contract.get('port_accuracy_percent') if isinstance(contract,dict) else None
    triangle=contract.get('triangle_refinement') if isinstance(contract,dict) else None
    try:
        require(ports.admitted_resource_setup(contract,ports.setup_properties(accuracy,triangle,
            curved_surface=contract.get('curved_surface'),curved_extension=contract.get('curved_extension'))),
            'Exact typed2D contract and closed native triangle policy required')
    except (ValueError,TypeError,AttributeError) as error:
        return {'accepted':False,'observed':{},'errors':[str(error)],'line_count':0,
            'gpu_use_claimed':False,'native_2d_convergence_verified':False,'scientific_validation_verified':False}
    from .port_only_resources import assess as parse_profile
    return parse_profile(raw,expected_project=expected_project,expected_design=expected_design,
        expected_setup=expected_setup,expected_frequency=expected_frequency,contract=contract)


def convergence(resource_solve,fresh_errors):
    profile=resource_solve.get('profile',{})
    return {'accepted':False,'native_2d_convergence_verified':False,
        'native_port_adaptation_completed':profile.get('observed',{}).get('native_2d_process_completion_verified') is True,
        'fresh_errors':list(fresh_errors),'required_remaining_gate':'Actual native per-port achieved DeltaZo/adaptation stopping evidence',
        'no_3d_MaxDeltaS_substitution':True,
        'configured_PortAccuracy_percent':profile.get('expected',{}).get('discrete_profile_contract',{}).get('port_accuracy_percent')}
