"""Closed PCB port-mesh sources and finite evidence comparisons, never EM solves.

The original v1/v2 cases stay unchanged. This opt-in changes only the two
declared triangle controls on the fixed AP2/EX8 six-mode source. Independent
modal agreement never manufactures a vendor stopping or physical flag.
"""
from copy import deepcopy
import math

base=globals().get('_pcb_v2')
if base is None:
    from . import pcb_line_v2 as base

SCHEMA='metaclaw.pcb-port-mesh-source/1'
SCHEMA_V2='metaclaw.pcb-port-mesh-source/2'
SCHEMA_V3='metaclaw.pcb-port-mesh-source/3'
ACTION_V3='analyze_pcb_ports_long_final_mesh_refinement_v3'
EVIDENCE_V3='metaclaw.pcb-independent-modal-port-long-final-refinement/3'
LONG_CASES=('a2_e8_ports_refine_16k32k','a2_e8_ports_refine_32k64k')
PROFILE=base.PROFILE
ACTION='analyze_pcb_ports_mesh_refinement_v1'
ACTION_V2='analyze_pcb_ports_final_mesh_refinement_v2'
EVIDENCE='metaclaw.pcb-independent-modal-port-refinement/1'
EVIDENCE_V2='metaclaw.pcb-independent-modal-port-final-refinement/2'
MEASUREMENT='metaclaw.pcb-port-mesh-measurement/1'
CASES=('a2_e8_ports_refine_4k8k','a2_e8_ports_refine_8k16k')
TRIANGLES=((4000,8000),(8000,16000))
ADDITIONAL_CASES=('a2_e8_ports_refine_16k32k',)
SUPPORTED_CASES=(*CASES,*ADDITIONAL_CASES)
FINAL_CASES=SUPPORTED_CASES
COARSE='a2_e8_ports_coarse'
ZO_TOLERANCE=.00025
GAMMA_TOLERANCE=.005
GAMMA_FLOOR_PER_M=1e-9
MODES=tuple((port,mode)for port in('P1','P2')for mode in(1,2,3))
require=base.require
values_equal=base.values_equal
body_bounds=base.body_bounds
aperture_bounds=base.aperture_bounds
transverse_bounds=base.transverse_bounds
MATERIALS=base.MATERIALS
DIRECT_HZ=base.DIRECT_HZ
GATES=base.GATES


def selected(simir):
    return (type(simir)is dict and simir.get('metadata',{}).get('canonical_design',{}).get('kind')=='finite_copper_pcb_line_v2'
        and 'port_refinement'in simir.get('metadata',{}).get('canonical_design',{}).get('request',{}))


def operation(case):
    require(type(case)is str and case in SUPPORTED_CASES,'closed port-refinement case required')
    return dict(action=ACTION if case in CASES else ACTION_V2,case=case,
        evidence_kind=EVIDENCE if case in CASES else EVIDENCE_V2)


def declaration(case):
    operation(case);minimum,maximum=TRIANGLES[CASES.index(case)]if case in CASES else(16000,32000)
    value=deepcopy(base.declaration(COARSE))
    value.update(schema=SCHEMA,case=case,level=case.rsplit('_',1)[-1],
        port_min_triangles=minimum,port_max_triangles=maximum,
        independent_modal_mesh_refinement=dict(schema=EVIDENCE,Zo_relative_tolerance=ZO_TOLERANCE,
            Gamma_relative_tolerance=GAMMA_TOLERANCE,Gamma_component_floor_per_m=GAMMA_FLOOR_PER_M,
            both_consecutive_pairs_required=True,native_stopping_reason_verified=False))
    if case in ADDITIONAL_CASES:
        value.update(schema=SCHEMA_V2,independent_modal_mesh_refinement=dict(schema=EVIDENCE_V2,
            Zo_relative_tolerance=ZO_TOLERANCE,Gamma_relative_tolerance=GAMMA_TOLERANCE,
            Gamma_component_floor_per_m=GAMMA_FLOOR_PER_M,required_final_case_roster=list(FINAL_CASES),
            both_final_consecutive_pairs_required=True,historical_initial_pair_retained=True,
            native_stopping_reason_verified=False))
    return value


def source(case):
    value=deepcopy(base.source(COARSE));value['metadata']['pcb_line']=declaration(case)
    value['metadata']['id']='pcb_line_port_refinement_'+case
    hints=value['studies'][0]['solver_hints']
    hints['pcb_v2_case']=case;hints['pcb_port_refinement_case']=case
    return value


def long_operation(case):
    require(type(case)is str and case in LONG_CASES,'closed long-port case required')
    return dict(action=ACTION_V3,case=case,evidence_kind=EVIDENCE_V3)

def long_operational_profile(case):
    long_operation(case)
    memory,api,whole=(64<<30,4800,6000)if case==LONG_CASES[0]else(256<<30,19000,21000)
    return dict(schema='metaclaw.owned-storage-phase-profile/4',profile='pcb-long-port-refinement-v1',
        case=case,phases=['host-before-license','worker-before-native-admission','worker-before-analyze','worker-after-analyze'],
        memory_bytes=memory,actual_Analyze_API_wall_seconds=api,whole_seconds=whole,sample_journal_bytes=512<<20)

def long_source(case):
    long_operation(case);value=deepcopy(base.source(COARSE))
    d=deepcopy(base.declaration(COARSE));minimum,maximum=(16000,32000)if case==LONG_CASES[0]else(32000,64000)
    d.update(schema=SCHEMA_V3,case=case,level=case.rsplit('_',1)[-1],port_min_triangles=minimum,port_max_triangles=maximum,
        port_operational_profile=long_operational_profile(case),
        independent_modal_mesh_refinement=dict(schema=EVIDENCE_V3,Zo_relative_tolerance=ZO_TOLERANCE,
            Gamma_relative_tolerance=GAMMA_TOLERANCE,Gamma_component_floor_per_m=GAMMA_FLOOR_PER_M,
            required_final_case_roster=['a2_e8_ports_refine_8k16k',*LONG_CASES],
            both_final_consecutive_pairs_required=True,all_historical_initial_pairs_retained=True,native_stopping_reason_verified=False))
    value['metadata']['pcb_line']=d;value['metadata']['id']='pcb_line_long_port_refinement_'+case
    hints=value['studies'][0]['solver_hints'];hints['pcb_v2_case']=case;hints['pcb_port_refinement_case']=case
    hints['pcb_port_refinement_profile']='long-v3'
    return value

def validate(simir):
    try:
        d=simir['metadata']['pcb_line']
        expected=long_source(d['case'])if d.get('schema')==SCHEMA_V3 else source(d['case'])
        require(base.values_equal(expected,simir),'complete fixed port-refinement source differs')
        return deepcopy(d)
    except(KeyError,TypeError)as error:
        raise ValueError('PCB port refinement: complete source required')from error


def setup_properties(study):
    long=study.get('solver_hints',{}).get('pcb_port_refinement_profile')=='long-v3'
    cases=[case for case in (LONG_CASES if long else SUPPORTED_CASES)if base.values_equal((long_source(case)if long else source(case))['studies'][0],study)]
    require(len(cases)==1,'exact port-refinement study required')
    value=deepcopy(base.setup_properties(base.source(COARSE)['studies'][0]));d=long_source(cases[0])['metadata']['pcb_line']if long else declaration(cases[0])
    value['props'].update(PortMinTri=d['port_min_triangles'],PortMaxTri=d['port_max_triangles'])
    value['pcb_line_case']=d['case']
    return value


def reopen_after_analyze(hfss,simir,path,*,desktop,factory,port,ownership,built):
    from . import pcb_line_canonical as canonical
    require(selected(simir),'fresh port-refinement source required')
    canonical.projection(simir)
    name=str(hfss.oproject.GetName());desktop.odesktop.CloseProject(name)
    require(name not in list(desktop.odesktop.GetProjectList()),'solved port project did not close')
    opened=desktop.odesktop.OpenProject(str(path))
    require(opened is not None and str(opened.GetName())==name,'fresh solved port reopen refused')
    fresh=factory(version='2024.2',project=name,design='HFSSDesign1',new_desktop=False,
        non_graphical=True,close_on_exit=False,machine='127.0.0.1',port=port,
        aedt_process_id=ownership['process']['process_id'])
    require(fresh.desktop_class.aedt_process_id==ownership['process']['process_id']and fresh.desktop_class.port==port,
        'fresh port wrapper escaped its actual owned Desktop')
    proof=canonical.verify_reopened(fresh,simir,path,built,phase='fresh_reopen_after_analyze')
    return fresh,dict(verified=True,saved_source=proof,phase='fresh_reopen_after_analyze',
        source_result_lineage='Fresh create-only project constructed from this exact source, one original Analyze, saved and reopened on the same owned Desktop; no donor or result import path')


def observe_SI(hfss,simir,output,*,run_id,project_path):
    from pathlib import Path
    import json
    from . import pcb_line_canonical as canonical,pcb_port_solution_observation as observation
    plain=canonical.projection(simir);require(selected(simir),'exact fresh port-refinement action required')
    target=Path(output);target.mkdir(exist_ok=False)
    expected=simir['metadata']['canonical_design']['request_sha256']
    context=observation.port_context(plain)
    value=observation.collect(hfss,source_request=expected,output=target,source_context=context)
    # Unsupported discovery remains in raw evidence and must fail THIS
    # required six-Zo gate, even if a general diagnostic call completed.
    require(observation.validate_summary(value,expected,source_context=context)
        and value.get('unsupported')==[]and len(value.get('datasets',[]))==1,
        'all six actual complex SI-Zo values required for port refinement')
    path=target/'port-SI-observation.json'
    wrapper=dict(schema='metaclaw.pcb-port-refinement-SI-observation/1',accepted=True,
        run_id=run_id,case=plain['metadata']['pcb_line']['case'],project_path=str(Path(project_path).resolve()),
        source_request_sha256=expected,observation=value,native_2d_convergence_verified=False,
        native_stopping_reason_verified=False,physical_qualified=False)
    with path.open('x',encoding='utf-8')as stream:json.dump(wrapper,stream,indent=2,allow_nan=False)
    return dict(wrapper,native_files=[str(path),value['raw_path']])


def run_with_original_analyze_receipt(hfss,invoke,*,project_path,run_id,source_request,guard_nonce):
    """Exactly one original call on this instance; preserve errors and restore."""
    from pathlib import Path
    import os
    import re
    import time
    from metaclaw_core import owned_storage as core
    project=core.canonical_path(project_path);root=project.parent.parent
    require(project==root/'project/CanonicalDesign.aedt'and project.is_file(),
        'exact existing owned project path required for original Analyze receipt')
    require(type(run_id)is str and run_id and type(source_request)is str and re.fullmatch('[0-9a-f]{64}',source_request)
        and type(guard_nonce)is str and re.fullmatch('[0-9a-f]{32}',guard_nonce),'source/run/fresh guard nonce required')
    evidence=core.canonical_path(root/'evidence',directory=True)
    binding=dict(run_id=run_id,source_request=source_request,project_path=str(project),setup='pcb_line',
        worker_pid=os.getpid(),worker_before_analyze_nonce=guard_nonce)
    original=hfss.analyze_setup
    receipt=dict(schema='metaclaw.pcb-port-original-analyze/1',setup='pcb_line',
        original_calls=0,original_API_returned_literal_True=False)
    attempts=0
    def observed(*args,**kwargs):
        nonlocal attempts
        attempts+=1
        require(attempts==1 and args and args[0]=='pcb_line',
            'exactly one original pcb_line Analyze call required')
        entered=time.monotonic_ns()
        core._write_committed(evidence/'port-refinement-api-entry.json',dict(
            schema='metaclaw.pcb-port-original-api-entry/1',binding=binding,entered_ns=entered),64<<10)
        primary=None;started=time.monotonic_ns();receipt['original_calls']+=1
        try:
            value=original(*args,**kwargs)
            receipt['original_API_returned_literal_True']=value is True
            return value
        except BaseException as error:
            primary=error;raise
        finally:
            ended=time.monotonic_ns()
            terminal=dict(schema='metaclaw.pcb-port-original-api-end/1',binding=binding,entry_ns=entered,
                actual_api_started_ns=started,actual_api_ended_ns=ended,actual_api_elapsed_s=(ended-started)/1e9,
                original_API_returned_literal_True=receipt['original_API_returned_literal_True'],
                error=None if primary is None else dict(type=type(primary).__name__,message=str(primary)[:1024]))
            try:core._write_committed(evidence/'port-refinement-api-end.json',terminal,64<<10)
            except BaseException as ledger_error:
                if primary is None:raise
                primary.add_note('Original Analyze terminal ledger failed: '+str(ledger_error))
    try:
        hfss.analyze_setup=observed
        result=invoke()
        require(receipt['original_calls']==1 and receipt['original_API_returned_literal_True']is True,
            'normal resource invocation lacks one successful original Analyze')
        return result,receipt
    finally:
        hfss.analyze_setup=original


def _finite(value):
    return type(value)in(int,float)and math.isfinite(value)


def _measurement(value,case,*,long=False):
    from . import pcb_line_canonical as canonical,pcb_port_solution_observation as observation
    fields={'schema','case','source_request','run_id','project_path','closure_proof','original_analyze_completed',
        'fresh_analyze_completed','native_2d_convergence_verified','native_stopping_reason_verified',
        'physical_qualified','actual_triangle_counts','Zo_observation','Gamma_spectrum'}
    require(type(value)is dict and set(value)==fields and value.get('schema')==MEASUREMENT and value.get('case')==case,
        'exact ordered port measurement schema/case required')
    simir=value['source_request'];plain=canonical.projection(simir)
    expected=long_source(case)if long else base.source(COARSE)if case==COARSE else source(case)
    require(base.values_equal(plain,expected),'complete physical source differs from its closed case')
    require(type(value.get('run_id'))is str and value['run_id']and type(value.get('project_path'))is str and value['project_path'],
        'distinct native run and project identities required')
    closure=value.get('closure_proof')
    required={'api_handles_listener_jobs_closed','source_binding_verified','fresh_P0_clean','artifact_seals_verified'}
    require(type(closure)is dict and set(closure)==required and all(closure[k]is True for k in required),
        'actual closed native evidence and artifact authority required')
    require(value.get('original_analyze_completed')is True and value.get('fresh_analyze_completed')is(case!=COARSE),
        'original versus fresh native Analyze provenance differs')
    require(all(value.get(k)is False for k in('native_2d_convergence_verified','native_stopping_reason_verified','physical_qualified')),
        'independent refinement cannot overwrite native/physical flags')
    counts=value.get('actual_triangle_counts')
    require(type(counts)is dict and set(counts)=={'P1','P2'}and all(type(n)is int and n>0 for n in counts.values()),
        'actual two-port triangle counts required')
    d=plain['metadata']['pcb_line']
    require(all(d['port_min_triangles']<=n<=d['port_max_triangles']for n in counts.values()),
        'actual triangle counts outside the source controls')
    zo=value.get('Zo_observation')
    require(observation.validate_summary(zo,simir['metadata']['canonical_design']['request_sha256'])
        and zo.get('unsupported')==[]and len(zo.get('datasets',[]))==1,'actual all-six SI-Zo observation required')
    z=zo['datasets'][0]
    require(z.get('axes',{}).get('Freq',{}).get('values')==[14.01e9]and z.get('variation_keys_match')is True,
        'Zo frequency/nominal binding differs')
    gamma=value.get('Gamma_spectrum')
    require(type(gamma)is dict and gamma.get('schema')=='metaclaw.pcb-line-port-spectrum/1'
        and gamma.get('case')==case and base.values_equal(gamma.get('source'),d)
        and gamma.get('native_run_id')==value['run_id']and gamma.get('project_path')==value['project_path']
        and gamma.get('frequency_hz')==14.01e9 and gamma.get('unit_context')=='alpha:Np/m;beta:rad/m;time:+jwt',
        'actual Gamma source/run/frequency/units differ')
    rows=gamma.get('modes')
    require(type(rows)is list and len(rows)==6,'all six Gamma rows required')
    for row,(port,mode)in zip(rows,MODES):
        require(row.get('port')==port and type(row.get('mode'))is int and row['mode']==mode
            and row.get('native_expression')==f'Gamma({port}:{mode})'
            and all(_finite(row.get(k))for k in('alpha_per_m','beta_rad_per_m')),'Gamma identity or finite SI values differ')
    return value


def _pair(old,new):
    """Frozen V1 arithmetic, shared without a changed tolerance or floor."""
    counts=all(new['actual_triangle_counts'][p]>old['actual_triangle_counts'][p]for p in('P1','P2'))
    indicators=[]
    for i,(port,mode)in enumerate(MODES):
        a=old['Zo_observation']['datasets'][0]['modes'][i]
        b=new['Zo_observation']['datasets'][0]['modes'][i]
        za=complex(a['real_ohm'][0],a['imag_ohm'][0]);zb=complex(b['real_ohm'][0],b['imag_ohm'][0])
        require(abs(za)>0 and abs(zb)>0,'nonzero complex Zo denominators required')
        zo=abs(zb-za)/max(abs(za),abs(zb))
        ga=old['Gamma_spectrum']['modes'][i];gb=new['Gamma_spectrum']['modes'][i]
        alpha=abs(gb['alpha_per_m']-ga['alpha_per_m']);beta=abs(gb['beta_rad_per_m']-ga['beta_rad_per_m'])
        gn=abs(complex(ga['alpha_per_m'],ga['beta_rad_per_m']));delta=abs(complex(alpha,beta))
        complex_indicator=delta/max(gn,GAMMA_FLOOR_PER_M)
        alpha_indicator=alpha/max(abs(ga['alpha_per_m']),GAMMA_FLOOR_PER_M)
        beta_indicator=beta/max(abs(ga['beta_rad_per_m']),GAMMA_FLOOR_PER_M)
        require(all(math.isfinite(v)for v in(zo,complex_indicator,alpha_indicator,beta_indicator)),
            'nonfinite refinement indicator')
        accepted=zo<=ZO_TOLERANCE and all(v<=GAMMA_TOLERANCE for v in(complex_indicator,alpha_indicator,beta_indicator))
        indicators.append(dict(port=port,mode=mode,previous_Zo_ohm=[za.real,za.imag],current_Zo_ohm=[zb.real,zb.imag],
            Zo_complex_absolute_difference_ohm=abs(zb-za),Zo_complex_relative_difference=zo,
            Gamma_complex_absolute_difference_per_m=delta,alpha_absolute_difference_per_m=alpha,
            beta_absolute_difference_rad_per_m=beta,Gamma_complex_indicator=complex_indicator,
            alpha_indicator=alpha_indicator,beta_indicator=beta_indicator,
            Gamma_complex_floor_dominated=gn<GAMMA_FLOOR_PER_M,
            alpha_floor_dominated=abs(ga['alpha_per_m'])<GAMMA_FLOOR_PER_M,
            beta_floor_dominated=abs(ga['beta_rad_per_m'])<GAMMA_FLOOR_PER_M,accepted=accepted))
    return dict(previous_case=old['case'],current_case=new['case'],previous_run_id=old['run_id'],
        current_run_id=new['run_id'],actual_triangles_strictly_increased_on_both_ports=counts,
        rows=indicators,accepted=counts and all(r['accepted']for r in indicators))


def compare_measurements(measurements):
    """All six modes, both pairs; no mode permutation, correction or omission."""
    require(type(measurements)is list and len(measurements)==3,'exact three complete measurements required')
    rows=[_measurement(row,case)for row,case in zip(measurements,(COARSE,*CASES))]
    require(len({r['run_id']for r in rows})==3 and len({r['project_path']for r in rows})==3,
        'distinct actual native runs and project artifacts required')
    pairs=[_pair(old,new)for old,new in zip(rows,rows[1:])]
    passed=all(pair['accepted']for pair in pairs)
    return dict(schema=EVIDENCE,accepted=passed,independent_modal_mesh_refinement_verified=passed,
        both_consecutive_pairs_required=True,Zo_relative_tolerance=ZO_TOLERANCE,Gamma_relative_tolerance=GAMMA_TOLERANCE,
        Gamma_floor_per_m=GAMMA_FLOOR_PER_M,pairs=pairs,native_2d_convergence_verified=False,
        native_stopping_reason_verified=False,physical_qualified=False,
        floor_acceptance_meaning='Floor-dominated Gamma is an absolute finite numerical indicator, never attenuation-loss or cutoff qualification',
        limitation='Finite agreement of natively indexed modes; no native stopping, degenerate-field-basis, loss or complete physical qualification')


def compare_final_measurements(measurements):
    """Retain all four levels; admit only the predeclared two final pairs."""
    require(type(measurements)is list and len(measurements)==4,'all four ordered measured levels required')
    rows=[_measurement(row,case)for row,case in zip(measurements,(COARSE,*FINAL_CASES))]
    require(len({r['run_id']for r in rows})==4 and len({r['project_path']for r in rows})==4,
        'four distinct actual native runs and projects required')
    original=compare_measurements(rows[:3])
    pairs=[*original['pairs'],_pair(rows[2],rows[3])]
    passed=all(pair['accepted']for pair in pairs[1:])
    return dict(schema=EVIDENCE_V2,accepted=passed,independent_modal_mesh_refinement_verified=passed,
        complete_case_roster=[COARSE,*FINAL_CASES],required_final_case_roster=list(FINAL_CASES),
        both_final_consecutive_pairs_required=True,historical_initial_pair_retained=True,
        original_three_level_protocol=original,all_adjacent_pairs=pairs,
        Zo_relative_tolerance=ZO_TOLERANCE,Gamma_relative_tolerance=GAMMA_TOLERANCE,
        Gamma_floor_per_m=GAMMA_FLOOR_PER_M,native_2d_convergence_verified=False,
        native_stopping_reason_verified=False,physical_qualified=False,
        floor_acceptance_meaning=original['floor_acceptance_meaning'],
        limitation='Additional finite mesh evidence only; original coarse protocol and all native stopping/physical flags retain their own verdicts')


def compare_long_final_measurements(measurements):
    """Five actual levels retain old failures; both newest adjacent pairs must pass."""
    require(type(measurements)is list and len(measurements)==5,'five ordered original and long-port measurements required')
    cases=(COARSE,*CASES,*LONG_CASES)
    rows=[_measurement(row,case,long=i>=3)for i,(row,case)in enumerate(zip(measurements,cases))]
    require(len({r['run_id']for r in rows})==5 and len({r['project_path']for r in rows})==5,'five distinct native runs and projects required')
    historical=compare_measurements(rows[:3]);pairs=[_pair(a,b)for a,b in zip(rows,rows[1:])]
    passed=all(p['accepted']for p in pairs[-2:])
    return dict(schema=EVIDENCE_V3,accepted=passed,independent_modal_mesh_refinement_verified=passed,
        complete_case_roster=list(cases),required_final_case_roster=[CASES[-1],*LONG_CASES],
        historical_original_protocol=historical,all_adjacent_pairs=pairs,both_final_consecutive_pairs_required=True,
        actual_triangles_required_within_each_source_floor_and_strictly_increased=True,
        Zo_relative_tolerance=ZO_TOLERANCE,Gamma_relative_tolerance=GAMMA_TOLERANCE,Gamma_floor_per_m=GAMMA_FLOOR_PER_M,
        native_2d_convergence_verified=False,native_stopping_reason_verified=False,physical_qualified=False,
        second_new_case_eligible_only_after_first_new_pair_passes=True,
        limitation=historical['limitation'])
