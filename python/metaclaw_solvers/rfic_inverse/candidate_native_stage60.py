"""Separate owned routing DC search and frozen-bias native AC operations.

The default only describes prospective limits. DC has at most12 issued points,
including failed probes and unreadable results. AC requires a closed accepted
DC operation and independently repeats its final admission. Neither operation
dispatches a mesh, a static factor, a Maxwell solve, or an automatic successor.
"""
from pathlib import Path
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import traceback

import numpy as np

from . import candidate_native60 as candidate
from . import candidate_native_process60 as process
from . import candidate_basis_stage60 as basis_owner
from .candidate_stage_process60 import _read, _save, _bytes, _capture_source, _job_ids
from .candidate_stages60 import utc_now
from .conditional_capture60 import InventoryCheckpoint

SCHEMA='metahz.rfic60-candidate-native-operation/1'
DC_LIMITS=dict(mode='dc',total_seconds=7200,cleanup_seconds=60,committed_memory_bytes=16*2**30,
    output_bytes=8*2**30,receipt_reserve_bytes=16*2**20,required_free_disk_bytes=12*2**30,
    worker_overhead_bytes=512*2**20,native_timeout_seconds=60,maximum_issued_points=12,
    maximum_version_probes=12,native_threads=2,maximum_AC_runs=0,GPU_calls=0)
DC_V2_LIMITS=dict(DC_LIMITS,total_seconds=6644,maximum_issued_points=11,maximum_version_probes=11)
AC_LIMITS=dict(DC_LIMITS,mode='ac',total_seconds=3600,native_timeout_seconds=180,
    maximum_issued_points=1,maximum_version_probes=1,maximum_AC_runs=1)


def _closed_basis(root):
    root=Path(root).resolve(strict=True);value=_read(root/'completion.json',2**20)
    if (value.get('schema')!=basis_owner.SCHEMA or value.get('status')!='static_basis_completed'
            or value.get('dispatched') is not True or value.get('failure') is not None
            or type(value.get('returncode')) is not int or value['returncode']!=0
            or value.get('result_directory')!=str(root/'result')
            or value.get('cleanup',{}).get('reaped') is not True
            or value['cleanup'].get('remaining_owned_pids')!=[] or value['cleanup'].get('cleanup_errors')!=[]):
        raise ValueError('Exact clean original paired-basis operation required')
    result=_read(root/'result/basis-result.json',2**20);step=result.get('correction_count')
    if type(step) is not int or not 0<=step<=2 or result.get('final_state_file')!=f'state-{step:02d}.npz':
        raise ValueError('Closed original final paired basis file required')
    return root,result


def _closed_dc(root):
    root=Path(root).resolve(strict=True);value=_read(root/'completion.json',2**20)
    result=_read(root/'stage-result.json',2**20)
    if (value.get('schema')!=SCHEMA or value.get('mode')!='dc' or value.get('status')!='dc_completed_clean'
            or value.get('failure') is not None or value.get('dispatched') is not True
            or type(value.get('returncode')) is not int or value['returncode']!=0
            or value.get('cleanup',{}).get('reaped') is not True
            or value['cleanup'].get('remaining_owned_pids')!=[] or value['cleanup'].get('cleanup_errors')!=[]
            or result.get('status')!='dc_campaign_completed' or result.get('accepted_bias') is not True):
        raise ValueError('Clean actually accepted DC operation required before separate AC')
    return root,result


def validate_policy(packet,scene):
    name=packet.get('policy',{}).get('policy')
    expected=candidate.search_policy(scene['routing_protocol'],policy=name)
    if (packet.get('schema')!='metahz.rfic60-routing-bias-prospective-packet/1'
            or packet.get('status')!='source_prepared_no_native_execution'
            or packet.get('maximum_coupled_DC_evaluations')!=12
            or packet.get('native_calls')!=0 or packet.get('physical_qualification') is not False
            or packet.get('policy')!=expected):
        raise ValueError('Exact pre-frozen prospective bias policy required')
    if name==candidate.POLICY_V2:
        prior=packet.get('prior_issued')
        if (not isinstance(prior,dict) or set(prior)!={'operation','issued_evaluations','trial_id','base_supply_V'}
                or prior['issued_evaluations']!=1 or type(prior['issued_evaluations']) is not int
                or prior['base_supply_V']!=.70 or prior['trial_id']!=scene['candidate_id']+'_bias_01'
                or type(prior['operation']) is not str or not Path(prior['operation']).is_absolute()):
            raise ValueError('Exact original spent evaluation identity required for remaining-eleven policy')
    elif 'prior_issued' in packet:raise ValueError('Original policy has no inherited budget')
    return name


def _prior_budget(policy,packet,basis_root,checkpoint):
    """Authenticate the one spent failed probe without treating it as search data."""
    name=validate_policy(policy,packet['scene'])
    if name==candidate.POLICY:return dict(prior_issued=0,remaining=12,operation=None)
    from datetime import datetime
    root=Path(policy['prior_issued']['operation']).resolve(strict=True)
    end=_read(root/'completion.json');result=_read(root/'stage-result.json');allocation=_read(root/'allocation.json')
    if (end.get('schema')!=SCHEMA or end.get('mode')!='dc' or end.get('status')!='dc_completed_clean'
            or end.get('dispatched') is not True or type(end.get('returncode')) is not int or end['returncode']!=0
            or end.get('failure') is not None or end.get('cleanup',{}).get('reaped') is not True
            or end['cleanup'].get('remaining_owned_pids')!=[] or end['cleanup'].get('cleanup_errors')!=[]
            or result.get('status')!='dc_campaign_completed' or result.get('candidate_id')!=packet['candidate_id']
            or result.get('issued_points')!=1 or result.get('readable_points')!=1 or result.get('accepted_bias') is not False
            or result.get('AC_runs')!=0 or allocation.get('limits')!=DC_LIMITS
            or Path(allocation['basis_operation']).resolve()!=Path(basis_root).resolve()
            or _read(root/'inputs/prepared-cad.json')!=packet):
        raise ValueError('Original failed one-point DC closure and exact same geometry/basis required')
    elapsed=end.get('elapsed_seconds')
    if type(elapsed) not in (int,float) or not 0<elapsed<=553:
        raise ValueError('Original elapsed DC time must fit the fixed spent553-second reservation')
    previous=_read(root/'inputs/bias-policy.json')
    _originals(allocation['input_binding'],checkpoint)
    if validate_policy(previous,packet['scene'])!=candidate.POLICY:raise ValueError('Only the original first policy may supply this spent point')
    created=datetime.fromisoformat(policy['created_at']);completed=datetime.fromisoformat(end['completed_at'])
    if created.tzinfo is None or completed.tzinfo is None or created<=completed:
        raise ValueError('New prospective policy must be timestamped after preserved original completion')
    issued=process.issued_history(root,maximum=12);records=_read(root/'trial-records.json',64*2**20)
    observation=_read(root/'observation-001.json');ledger=_read(root/'native-ledger-final.json',8*2**20)
    if (len(issued)!=1 or len(records)!=1 or len(ledger['executions'])!=1
            or issued[0]['trial_id']!=policy['prior_issued']['trial_id'] or issued[0]['base_supply_V']!=.70
            or records[0]['trial']['candidate_id']!=issued[0]['trial_id']
            or observation['observation']['trial_id']!=issued[0]['trial_id']
            or observation['observation']['checks']['numerical'] is not False
            or observation['point']['metrics']['numerical_gates_passed'] is not False
            or observation['observation']['policy']!=candidate.POLICY
            or result['decision']!=candidate.suggest_next_bias(packet['protocol'],[observation['observation']])
            or _read(root/'final-decision.json')!=result['decision']):
        raise ValueError('Complete failed original issued/native history must remain unchanged')
    native=root/'point-001/native'
    if Path(records[0]['run_directory']).resolve()!=native:raise ValueError('Original spent point directory differs')
    proof=process.verify_native_provenance(native,records[0]['solver_receipt'],ledger,root/'dependencies',
        expected_case='routing_actual_finite_cap_DC',expected_resources=dict(dc_points=1,source_rhs=0,frequencies_Hz=[]),checkpoint=checkpoint)
    if proof!=_read(root/'provenance-001.json'):raise ValueError('Original spent native provenance changed')
    checkpoint()
    return dict(prior_issued=1,remaining=11,operation=str(root),prior_failure_preserved=True,
        prior_observation_used_for_search=False,aggregate_maximum=12,prior_elapsed_seconds=elapsed,
        prior_reserved_seconds=553,remaining_total_seconds=6647,aggregate_total_seconds=7200)


def _aggregate_budget(policy,packet,basis_root,checkpoint,prior_preparation):
    budget=_prior_budget(policy,packet,basis_root,checkpoint)
    if budget['prior_issued']==0:
        if prior_preparation is not None:raise ValueError('Original policy cannot inherit a failed preparation')
        return budget
    if prior_preparation is None:raise ValueError('Original spent predispatch preparation is required')
    root=Path(prior_preparation).resolve(strict=True);end=_read(root/'completion.json')
    elapsed=end.get('elapsed_seconds')
    if (end.get('schema')!=SCHEMA or end.get('mode')!='dc' or end.get('status')!='native_stage_failed'
            or end.get('dispatched') is not False or end.get('returncode') is not None
            or end.get('failure')!={'type':'ValueError','message':'Bounded regular original input required: worker.log'}
            or end.get('cleanup',{}).get('reaped') is not True
            or end['cleanup'].get('all_owned_processes_gone') is not True
            or end['cleanup'].get('remaining_owned_pids')!=[] or end['cleanup'].get('cleanup_errors')!=[]
            or type(elapsed) not in (int,float) or not 0<elapsed<=3
            or list(root.glob('issued-*.json')) or (root/'owned-process.json').exists()
            or _read(root/'inputs/prepared-cad.json')!=packet or _read(root/'inputs/bias-policy.json')!=policy):
        raise ValueError('Exact original no-dispatch preparation and spent-three-second ceiling required')
    basis_owner._same_bytes(root/'inputs/basis/completion.json',Path(basis_root)/'completion.json',checkpoint)
    return dict(budget,prior_preparation_operation=str(root),prior_preparation_elapsed_seconds=elapsed,
        prior_preparation_reserved_seconds=3,remaining_total_seconds=6644,total_reserved_prior_seconds=556)


def _copy(original,target,*,guard,maximum):
    original=basis_owner._regular(original,maximum);size=original.stat().st_size;guard.admit(size)
    target=Path(target);target.parent.mkdir(parents=True,exist_ok=True);copied=0
    with original.open('rb') as source,target.open('xb') as dest:
        while True:
            guard();chunk=source.read(min(2**20,size-copied+1))
            if not chunk:break
            copied+=len(chunk)
            if copied>size:raise ValueError('Original input grew during native stage capture')
            dest.write(chunk)
    if copied!=size:raise ValueError('Original input shortened during native stage capture')
    basis_owner._same_bytes(original,target,guard)
    return dict(original=str(original.resolve()),staged=str(target.resolve()),bytes=size)


def _optional_empty_log(path,relative,*,issued_indices=()):
    return (relative in {'worker.log','native/stderr.log',*(f'point-{i:03d}/native/stderr.log' for i in issued_indices)}
        and path.stat().st_size==0)


def _spent_files(prior,checkpoint,*,prefix='spent-dc'):
    prior=Path(prior);visited=0;rows=[]
    issued=[r['index'] for r in process.issued_history(prior,maximum=12)]
    for base,dirs,files in os.walk(prior,followlinks=False):
        checkpoint();visited+=len(dirs)+len(files)
        if visited>8192:raise MemoryError('Finite original spent-operation inventory required')
        dirs[:]=[d for d in dirs if d not in ('source-at-dispatch','ledger','inputs','__pycache__')]
        if any((Path(base)/d).is_symlink() for d in dirs):raise ValueError('Prior operation directory symlink refused')
        for filename in files:
            path=Path(base)/filename;relative=path.relative_to(prior).as_posix()
            if _optional_empty_log(path,relative,issued_indices=issued):continue
            rows.append((path,prefix+'/'+relative))
    return rows


def _originals(binding,checkpoint):
    for row in binding:
        checkpoint();original=basis_owner._regular(row['original'],row['bytes'])
        staged=basis_owner._regular(row['staged'],row['bytes'])
        if original.stat().st_size!=row['bytes'] or staged.stat().st_size!=row['bytes']:
            raise ValueError('Original native input length differs from capture')
        basis_owner._same_bytes(original,staged,checkpoint)


def _write_functions(out,guard):
    def write(name,value):
        raw=json.dumps(value,indent=2,allow_nan=False).encode();guard.admit(len(raw));path=out/name
        path.parent.mkdir(parents=True,exist_ok=True)
        with path.open('xb') as stream:stream.write(raw)
    def event(name,data):
        row=json.dumps(dict(at=utc_now(),event=name,data=data),allow_nan=False)+'\n';guard.admit(len(row.encode()))
        with (out/'events.jsonl').open('a',encoding='utf8') as stream:stream.write(row)
    def arrays(name,values):
        guard.admit(sum(a.nbytes for a in values.values())+65536*len(values))
        with (out/name).open('xb') as stream:np.savez(stream,**values)
        guard()
    return write,event,arrays


def _freeze_record(frozen):
    record=dict(frozen);fields=dict(record['current_field_observations'])
    record.pop('prepared_context',None)
    arrays=fields.pop('field_arrays');record['current_field_observations']=fields
    return record,arrays


def _reopen_dc(dc_root,basis_root,packet,raw,cad,*,memory_budget_bytes,checkpoint,dependencies=None):
    """Complete original issued history and same-call basis/current replay."""
    from .native_evidence60 import _npz
    dc_root,dc_result=_closed_dc(dc_root);allocation=_read(dc_root/'allocation.json')
    policy=_read(dc_root/'inputs/bias-policy.json',2**20);name=validate_policy(policy,packet['scene'])
    limits=DC_LIMITS if name==candidate.POLICY else DC_V2_LIMITS
    budget=_aggregate_budget(policy,packet,basis_root,checkpoint,allocation.get('prior_preparation_operation'))
    if allocation.get('limits')!=limits or allocation.get('basis_operation')!=str(basis_root):
        raise ValueError('DC and its finite allocation require this exact original basis')
    _originals(allocation['input_binding'],checkpoint)
    previous_packet=_read(dc_root/'inputs/prepared-cad.json')
    if previous_packet!=packet:raise ValueError('Exact native root scene, descriptors and source contract required')
    records=_read(dc_root/'trial-records.json',64*2**20);issued=process.issued_history(dc_root,maximum=budget['remaining'])
    if (not 1<=len(issued)<=budget['remaining'] or len(records)!=len(issued)
            or dc_result['issued_points']!=len(issued) or dc_result['readable_points']!=len(issued)):
        raise ValueError('Complete issued and readable DC history required for AC')
    snapshot=_read(dc_root/'native-ledger-final.json',8*2**20)
    if len(snapshot['executions'])!=len(issued):raise ValueError('No missing original DC campaign operation admitted')
    proofs=[]
    for index,(record,reservation) in enumerate(zip(records,issued),1):
        if reservation['trial_id']!=record['trial']['candidate_id'] or reservation['base_supply_V']!=record['trial']['bias']['base_bias_supply_V']:
            raise ValueError('Original issued DC identities or supplies differ')
        if name==candidate.POLICY_V2 and reservation['trial_id']!=packet['candidate_id']+f'_bias_{index+1:02d}':
            raise ValueError('Global DC issued identity reused the prior evaluation')
        expected=dc_root/f'point-{index:03d}'/'native'
        if Path(record['run_directory']).resolve()!=expected:raise ValueError('Every original DC directory must belong to its issued point')
        proofs.append(process.verify_native_provenance(expected,record['solver_receipt'],snapshot,dc_root/'dependencies',
            expected_case='routing_actual_finite_cap_DC',expected_resources=dict(dc_points=1,source_rhs=0,frequencies_Hz=[]),checkpoint=checkpoint))
    if dependencies is not None:
        dependencies=Path(dependencies)
        old=_read(dc_root/'dependencies-roster.json',2**20);new=_read(dependencies.parent/'dependencies-roster.json',2**20)
        if [r['relative'] for r in old]!=[r['relative'] for r in new]:raise ValueError('Frozen DC/AC model and executable rosters differ')
        for row in new:basis_owner._same_bytes(dc_root/'dependencies'/row['relative'],dependencies/row['relative'],checkpoint)
    frozen=candidate.freeze_bias_for_ac(packet['scene'],packet['descriptor'],records,raw,cad,packet['contact_contract'],
        basis_root/'result',completion_path=basis_root/'completion.json',memory_budget_bytes=memory_budget_bytes,
        checkpoint=checkpoint,pdk_root=packet['pdk_root'],include_context=True,policy=name)
    context=frozen['prepared_context'];record,fields=_freeze_record(frozen)
    if record!=_read(dc_root/'frozen-bias.json',64*2**20) or not record['accepted_bias']:
        raise ValueError('Every actual final section and native point must reproduce the frozen DC admission')
    previous=_npz(dc_root/'current-field-arrays.npz',byte_limit=512*2**20,max_members=8,checkpoint=checkpoint)
    if previous.keys()!=fields.keys() or any(not np.array_equal(previous[k],a) for k,a in fields.items()):
        raise ValueError('Original complete final current arrays differ from independent replay')
    _originals(allocation['input_binding'],checkpoint)
    return dict(frozen=record,reduction=context['reduction'],descriptor=context['descriptor'],
        issued_DC_points=len(issued)+budget['prior_issued'],DC_provenance=proofs)


def read_completed_lineage(ac_operation,*,expected_scene,expected_descriptor,memory_budget_bytes,checkpoint,
                           expected_basis_operation=None):
    """Independently reopen native lineage before later Maxwell GPU admission.

    No native process, factor or solve runs. The caller must own the finite CPU
    readback allocation. Complete original basis/cell/Gram, every issued native
    DC point, all prescribed current sections and all18x5 AC raw columns replay.
    Physical interface/mesh/current-field accuracy remain unqualified.
    """
    from . import native60
    from .native_evidence60 import _npz
    if not callable(checkpoint) or type(memory_budget_bytes) is not int or not 0<memory_budget_bytes<=16*2**30:
        raise ValueError('Owned finite native lineage readback required')
    root=Path(ac_operation).resolve(strict=True);completion=_read(root/'completion.json',2**20)
    result=_read(root/'stage-result.json',2**20);allocation=_read(root/'allocation.json')
    if (completion.get('schema')!=SCHEMA or completion.get('mode')!='ac' or completion.get('status')!='ac_completed_clean'
            or completion.get('dispatched') is not True or completion.get('failure') is not None
            or type(completion.get('returncode')) is not int or completion['returncode']!=0
            or completion.get('cleanup',{}).get('reaped') is not True or completion['cleanup'].get('remaining_owned_pids')!=[]
            or completion['cleanup'].get('cleanup_errors')!=[] or allocation.get('limits')!=AC_LIMITS
            or result.get('status')!='ac_characterization_completed' or result.get('native_processes')!=1
            or result.get('source_columns')!=18 or result.get('frequencies_hz')!=[58e9,59e9,60e9,61e9,62e9]
            or result.get('rebias') is not False or result.get('physical_qualification') is not False):
        raise ValueError('Exact clean complete all18/five-frequency AC operation required')
    _originals(allocation['input_binding'],checkpoint)
    basis_root,_=_closed_basis(allocation['basis_operation'])
    if expected_basis_operation is not None and basis_root!=Path(expected_basis_operation).resolve():
        raise ValueError('Unexpected native geometry-root basis operation')
    packet=_read(root/'inputs/prepared-cad.json')
    if packet['scene']!=expected_scene or packet['descriptor']!=expected_descriptor or result['candidate_id']!=expected_scene['candidate_id']:
        raise ValueError('Maxwell and native exact original geometry/descriptor differ')
    validate_policy(_read(root/'inputs/bias-policy.json',2**20),packet['scene'])
    if _read(root/'inputs/bias-policy.json')!=_read(Path(allocation['dc_operation'])/'inputs/bias-policy.json'):
        raise ValueError('AC must retain the exact accepted DC prospective policy and spent-budget binding')
    raw=basis_owner.load_raw_mesh(root/'inputs/original-mesh-arrays.npz',_read(root/'inputs/original-mesh-arrays.json',2**20),checkpoint=checkpoint)
    cad=_read(root/'inputs/cad-result.json')
    reopened=_reopen_dc(allocation['dc_operation'],basis_root,packet,raw,cad,memory_budget_bytes=memory_budget_bytes,
        checkpoint=checkpoint,dependencies=root/'dependencies')
    frozen=reopened['frozen'];trial=frozen['trial'];summary=_read(root/'native-summary.json',8*2**20)
    if (summary.get('candidate_id')!=trial['candidate_id'] or result['trial_id']!=trial['candidate_id']
            or summary.get('source_dc')!=frozen['source_dc'] or summary.get('source_columns')!=18
            or summary.get('frequencies_hz')!=frozen['frequencies_hz']):
        raise ValueError('Original AC summary differs from the actually frozen point')
    issued=process.issued_history(root,maximum=1);snapshot=_read(root/'native-ledger-final.json',8*2**20)
    if (len(issued)!=1 or len(snapshot['executions'])!=1 or issued[0]['trial_id']!=trial['candidate_id']
            or issued[0]['base_supply_V']!=trial['bias']['base_bias_supply_V']):raise ValueError('Exactly one frozen-bias AC dispatch required')
    proof=process.verify_native_provenance(root/'native',summary['solver'],snapshot,root/'dependencies',
        expected_case='routing_frozen_bias_all18_AC',expected_resources=dict(dc_points=1,source_columns=18,
            frequencies_Hz=frozen['frequencies_hz']),checkpoint=checkpoint)
    networks=native60.readback(trial,reopened['reduction'],frozen['source_dc'],frozen['frequencies_hz'],root/'native',
        regular=frozen['regular_frequency_grid'],pdk_root=packet['pdk_root'])
    expected={'frequencies_hz':np.asarray(frozen['frequencies_hz'])};summaries=[]
    for n in networks:
        expected.update({n['device_id']+'_'+k:n[k] for k in ('Y_S','voltage_basis_rms_V','current_basis_into_rms_A')})
        summaries.append({k:v for k,v in n.items() if not isinstance(v,np.ndarray)})
    saved=_npz(root/'native-networks.npz',byte_limit=2**20,max_members=32,checkpoint=checkpoint)
    if saved.keys()!=expected.keys() or any(not np.array_equal(saved[k],v) for k,v in expected.items()) or summaries!=summary['devices']:
        raise ValueError('Every original saved native coefficient must equal independent all-column readback')
    _originals(allocation['input_binding'],checkpoint)
    return dict(schema='metahz.rfic60-routing-complete-native-lineage/1',candidate_id=expected_scene['candidate_id'],
        trial_id=trial['candidate_id'],basis_operation=str(basis_root),DC_operation=allocation['dc_operation'],AC_operation=str(root),
        issued_DC_points=reopened['issued_DC_points'],DC_provenance=reopened['DC_provenance'],AC_provenance=proof,
        original_geometry_descriptor_equal=True,complete_original_basis_current_DC_AC_replayed=True,
        frequencies_hz=frozen['frequencies_hz'],native_terminal_columns=18,trial=trial,source_dc=frozen['source_dc'],
        networks=networks,descriptor=reopened['descriptor'],reduction=reopened['reduction'],
        independent_native_readback_passed=True,native_runs=0,factorizations=0,
        mesh_convergence_verified=False,physical_qualification=False)


def _ledger(out,mode,limits):
    from metaclaw_core.ado.campaign import CampaignLedger
    family='routing_dc' if mode=='dc' else 'routing_ac'
    allocation=dict(schema='metahz.ado-campaign-allocation/1',campaign_id='fresh_routing_'+mode,
        created_at=utc_now(),total_seconds=limits['maximum_issued_points']*limits['native_timeout_seconds'],
        per_job_seconds=limits['native_timeout_seconds'],ram_bytes=limits['committed_memory_bytes'],
        vram_bytes=1,bank_storage_bytes=256*2**20,families={family:limits['maximum_issued_points']})
    # The existing ledger schema requires positive vram_bytes. This one-byte
    # compatibility field grants no GPU execution; the closed wrapper uses0.
    return CampaignLedger(out/'ledger',allocation),family


def _worker(path):
    from metaclaw_solvers.rfic_amplifier import native_boundary
    from . import routing60, native60, conditional_native_bias60 as dc
    path=Path(path).resolve();out=path.parent;allocation=_read(path);mode=allocation['mode']
    policy=_read(out/'inputs/bias-policy.json',2**20)
    name=validate_policy(policy,_read(out/'inputs/prepared-cad.json')['scene'])
    limits=(DC_LIMITS if name==candidate.POLICY else DC_V2_LIMITS) if mode=='dc' else AC_LIMITS
    if mode not in ('dc','ac') or allocation.get('schema')!=SCHEMA or allocation['limits']!=limits:
        raise ValueError('Exact separate native allocation required')
    guard=InventoryCheckpoint(lambda:_bytes(out),deadline=allocation['work_deadline_monotonic'],
        max_bytes=limits['output_bytes'],reserve_bytes=limits['receipt_reserve_bytes'])
    write,event,arrays=_write_functions(out,guard);source=out/'source-at-dispatch/python';ledger=None;gate=None
    def origins():
        for name,module in tuple(sys.modules.items()):
            if name.startswith(('metaclaw_solvers','metaclaw_core')) and getattr(module,'__file__',None):
                if not Path(module.__file__).resolve().is_relative_to(source):raise RuntimeError('Native stage escaped frozen source: '+name)
    try:
        origins();_originals(allocation['input_binding'],guard)
        inputs=out/'inputs';packet=_read(inputs/'prepared-cad.json');policy=_read(inputs/'bias-policy.json',2**20)
        validate_policy(policy,packet['scene'])
        basis_root,_=_closed_basis(allocation['basis_operation'])
        budget=_aggregate_budget(policy,packet,basis_root,guard,allocation.get('prior_preparation_operation'))
        write('aggregate-issued-budget.json',budget)
        raw=basis_owner.load_raw_mesh(inputs/'original-mesh-arrays.npz',_read(inputs/'original-mesh-arrays.json',2**20),checkpoint=guard)
        cad=_read(inputs/'cad-result.json');pdk=packet['pdk_root'];memory=limits['committed_memory_bytes']-limits['worker_overhead_bytes']
        gate=process.NativeDispatch(out/'dependencies/bin/ngspice_con.exe',maximum=limits['maximum_issued_points'],checkpoint=guard,event=event)
        # Existing helper's broad ngspice-* check is narrowed to exact47 by
        # this fixed trusted function before its simulation Popen is possible.
        native_boundary.native_version=gate.checked_version
        sys.addaudithook(gate.audit)
        write('execution-guard.json',dict(exact_ngspice47=True,maximum_version_probes=limits['maximum_version_probes'],
            maximum_simulations=limits['maximum_issued_points'],network=False,static_factor=False,GPU=False))
        ledger,family=_ledger(out,mode,limits);write('native-ledger-allocation.json',ledger.allocation)
        basis_context=None
        def prepare(trial):
            _originals(allocation['input_binding'],guard)
            return candidate.prepare_trial_reduction(packet['scene'],packet['descriptor'],trial,raw,cad,packet['contact_contract'],
                basis_root/'result',completion_path=basis_root/'completion.json',memory_budget_bytes=memory,checkpoint=guard,pdk_root=pdk,
                basis_context=basis_context)
        def freeze(records):
            _originals(allocation['input_binding'],guard)
            return candidate.freeze_bias_for_ac(packet['scene'],packet['descriptor'],records,raw,cad,packet['contact_contract'],
                basis_root/'result',completion_path=basis_root/'completion.json',memory_budget_bytes=memory,checkpoint=guard,pdk_root=pdk,
                basis_context=basis_context,policy=name)
        def execute(deck,directory,case,resources):
            guard.admit(256*2**20);gate.begin(directory,deck);success=False
            try:
                solver=native_boundary.execute_native(deck,directory,ledger=ledger,case=case,resources=resources,
                    cancel_check=guard,timeout_seconds=limits['native_timeout_seconds'],family=family,compact_models=True)
                snapshot=ledger.snapshot()
                proof=process.verify_native_provenance(directory,solver,snapshot,out/'dependencies',
                    expected_case=case,expected_resources=resources,checkpoint=guard)
                success=True;return solver,proof
            finally:
                counts=gate.end(successful=success)
                write(f'native-ledger-after-{gate.total:03d}.json',ledger.snapshot())
                write(f'native-dispatch-after-{gate.total:03d}.json',counts)
        if mode=='dc':
            from .candidate_basis_context60 import prepare_context,context_observation
            _originals(allocation['input_binding'],guard)
            basis_context=prepare_context(raw,cad,packet['contact_contract'],packet['descriptor'],packet['scene'],
                basis_root/'result',completion_path=basis_root/'completion.json',memory_budget_bytes=memory,
                checkpoint=guard,pdk_root=pdk)
            _originals(allocation['input_binding'],guard)
            write('fresh-basis-context.json',context_observation(basis_context))
            records=[];history=[];frozen=None
            while True:
                guard();decision=candidate.suggest_next_bias(packet['protocol'],history,policy=name)
                if decision['status']!='probe':break
                index=len(process.issued_history(out,maximum=budget['remaining']))+1
                trial=routing60.compile_bias_trial(packet['scene'],packet['parent'],packet['protocol'],
                    trial_id=packet['candidate_id']+f"_bias_{index+budget['prior_issued']:02d}",base_supply_V=decision['next_base_supply_V'],pdk_root=pdk)
                prepared=prepare(trial);reduction=prepared['reduction'];del prepared
                deck=dc.compile_dc_deck(trial,reduction,pdk_root=pdk)
                write(f'trial-{index:03d}.json',trial)
                # This immutable reservation precedes all version/native calls.
                process.reserve_point(out,maximum=budget['remaining'],trial_id=trial['candidate_id'],
                    base_supply_V=trial['bias']['base_bias_supply_V'],write=write)
                native_root=out/f'point-{index:03d}'/'native'
                solver,proof=execute(deck,native_root,'routing_actual_finite_cap_DC',dict(dc_points=1,source_rhs=0,frequencies_Hz=[]))
                observed=candidate.read_trial_observation(trial,reduction,native_root,solver_receipt=solver,pdk_root=pdk,policy=name)
                write(f'observation-{index:03d}.json',observed);write(f'provenance-{index:03d}.json',proof)
                records.append(dict(trial=trial,run_directory=str(native_root),solver_receipt=solver));history.append(observed['observation'])
                del reduction
            write('trial-records.json',records);write('final-decision.json',decision)
            if decision['status']=='target_pending_current_replay':
                frozen=freeze(records);record,fields=_freeze_record(frozen)
                arrays('current-field-arrays.npz',fields);write('frozen-bias.json',record)
                del fields,frozen;frozen=record
            accepted=frozen is not None and frozen['accepted_bias'] is True
            result=dict(status='dc_campaign_completed',candidate_id=packet['candidate_id'],
                issued_points=len(process.issued_history(out,maximum=budget['remaining'])),readable_points=len(history),
            accepted_bias=accepted,decision=decision,AC_runs=0,physical_qualification=False)
            if name==candidate.POLICY_V2:
                result.update(prior_issued_points=1,aggregate_issued_points=1+result['issued_points'],aggregate_maximum=12)
        else:
            reopened=_reopen_dc(allocation['dc_operation'],basis_root,packet,raw,cad,memory_budget_bytes=memory,
                checkpoint=guard,dependencies=out/'dependencies')
            record=reopened['frozen'];trial=record['trial'];reduction=reopened['reduction']
            deck,regular=native60.compile_deck(trial,reduction,record['source_dc'],record['frequencies_hz'],pdk_root=pdk)
            if deck!=record['AC_deck'] or record['frequencies_hz']!=[58e9,59e9,60e9,61e9,62e9]:
                raise ValueError('Exact frozen bias and five-frequency AC deck required')
            process.reserve_point(out,maximum=1,trial_id=trial['candidate_id'],base_supply_V=trial['bias']['base_bias_supply_V'],write=write)
            resources=dict(dc_points=1,source_columns=18,frequencies_Hz=record['frequencies_hz'])
            solver,proof=execute(deck,out/'native','routing_frozen_bias_all18_AC',resources)
            networks=native60.readback(trial,reduction,record['source_dc'],record['frequencies_hz'],out/'native',regular=regular,pdk_root=pdk)
            if sum(len(n['terminal_order']) for n in networks)!=18:raise ValueError('All18 native terminal columns required')
            bank={'frequencies_hz':np.asarray(record['frequencies_hz'])};summaries=[]
            for n in networks:
                bank.update({n['device_id']+'_'+k:n[k] for k in ('Y_S','voltage_basis_rms_V','current_basis_into_rms_A')})
                summaries.append({k:v for k,v in n.items() if not isinstance(v,np.ndarray)})
            arrays('native-networks.npz',bank);write('native-provenance.json',proof)
            write('native-summary.json',dict(candidate_id=trial['candidate_id'],solver=solver,devices=summaries,
                frequencies_hz=record['frequencies_hz'],source_columns=18,source_dc=record['source_dc'],physical_qualification=False))
            result=dict(status='ac_characterization_completed',candidate_id=packet['candidate_id'],trial_id=trial['candidate_id'],
                native_processes=1,frequencies_hz=record['frequencies_hz'],source_columns=18,rebias=False,physical_qualification=False)
        origins();_originals(allocation['input_binding'],guard)
        write('native-ledger-final.json',ledger.snapshot());write('native-dispatch-final.json',gate.calls)
        write('stage-result.json',result);guard();return 0
    except BaseException as exc:
        if ledger is not None:
            try:_save(out/'native-ledger-failure.json',ledger.snapshot())
            except BaseException:pass
        _save(out/'worker-failure.json',dict(at=utc_now(),type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc()))
        raise


def run_stage(*,mode,out,basis_operation,policy_path,source_root,python_executable,dc_operation=None,prior_preparation_operation=None):
    if mode not in ('dc','ac'):raise ValueError('Explicit separate DC or AC operation required')
    out=Path(out).resolve();executable=Path(python_executable).resolve();limits=DC_LIMITS if mode=='dc' else AC_LIMITS
    if os.name!='nt' or sys.version_info[:3]!=(3,11,7) or Path(sys.executable).resolve()!=executable:
        raise RuntimeError('Configured Windows CPython3.11.7 required')
    if out.exists():raise FileExistsError('Fresh create-only native operation required')
    basis_root,basis_result=_closed_basis(basis_operation)
    policy=_read(policy_path,2**20);original_packet=_read(basis_root/'inputs/prepared-cad.json')
    name=validate_policy(policy,original_packet['scene'])
    limits=(DC_LIMITS if name==candidate.POLICY else DC_V2_LIMITS) if mode=='dc' else AC_LIMITS
    if mode=='ac':
        dc_root,_=_closed_dc(dc_operation)
        if policy!=_read(dc_root/'inputs/bias-policy.json'):raise ValueError('Separate AC must retain exact accepted DC search policy')
        prior_preparation_operation=_read(dc_root/'allocation.json').get('prior_preparation_operation')
    else:dc_root=None
    started=time.monotonic();deadline=started+limits['total_seconds'];work_deadline=deadline-limits['cleanup_seconds']
    import psutil
    ancestor=out.parent
    while not ancestor.exists():ancestor=ancestor.parent
    fresh=dict(available_ram_bytes=psutil.virtual_memory().available,free_disk_bytes=shutil.disk_usage(ancestor).free)
    if fresh['available_ram_bytes']<=limits['committed_memory_bytes']+2*2**30 or fresh['free_disk_bytes']<limits['required_free_disk_bytes']:
        raise MemoryError('Fresh complete native operation memory/disk headroom unavailable')
    out.mkdir(parents=True);source=out/'source-at-dispatch/python'
    guard=InventoryCheckpoint(lambda:_bytes(out),deadline=work_deadline,max_bytes=limits['output_bytes'],reserve_bytes=limits['receipt_reserve_bytes'])
    child=None;dispatched=False;failure=None;code=None;peak=0
    try:
        budget=_aggregate_budget(policy,original_packet,basis_root,guard,prior_preparation_operation)
        binding=[];roster=_capture_source(source_root,source,checkpoint=guard);_save(out/'source-roster.json',dict(files=roster,captured_at=utc_now()))
        pairs=[(basis_root/'inputs'/n,n) for n in ('prepared-cad.json','cad-result.json','original-mesh-arrays.npz','original-mesh-arrays.json')]
        pairs.append((Path(policy_path),'bias-policy.json'));pairs.append((basis_root/'completion.json','basis/completion.json'))
        for name in ('basis-result.json','candidate-binding.json','refined-reduction-arrays.npz',basis_result['final_state_file']):
            pairs.append((basis_root/'result'/name,'basis/'+name))
        if prior_preparation_operation is not None:
            preparation=Path(prior_preparation_operation)
            for filename in ('completion.json','inputs/prepared-cad.json','inputs/bias-policy.json','inputs/basis/completion.json'):
                pairs.append((preparation/filename,'spent-preparation/'+filename))
        if budget['operation'] is not None:
            prior=Path(budget['operation']);pairs.extend(_spent_files(prior,guard))
            # The exact root packet and prior policy are required by budget replay.
            for filename in ('prepared-cad.json','bias-policy.json'):
                pairs.append((prior/'inputs'/filename,'spent-dc/inputs/'+filename))
            for index,row in enumerate(_read(prior/'allocation.json')['input_binding']):
                for kind in ('original','staged'):
                    pairs.append((Path(row[kind]),f'spent-inputs/{index:03d}-{kind}.bin'))
        if dc_root is not None:
            pairs.extend(_spent_files(dc_root,guard,prefix='prior-dc'))
        if len(pairs)>4096 or sum(p.stat().st_size for p,n in pairs)>4*2**30:
            raise MemoryError('Complete original native input snapshot exceeds finite cap')
        for original,name in pairs:binding.append(_copy(original,out/'inputs'/name,guard=guard,maximum=512*2**20))
        dependency_records=[]
        for original,relative in process.dependency_roster():
            row=_copy(original,out/'dependencies'/relative,guard=guard,maximum=32*2**20)
            binding.append(row);dependency_records.append(dict(relative=relative.as_posix(),bytes=row['bytes'],original=row['original']))
        _save(out/'dependencies-roster.json',dependency_records)
        packet=_read(out/'inputs/prepared-cad.json');validate_policy(_read(out/'inputs/bias-policy.json',2**20),packet['scene'])
        allocation=dict(schema=SCHEMA,mode=mode,issued_at=utc_now(),limits=limits,work_deadline_monotonic=work_deadline,
            total_deadline_monotonic=deadline,basis_operation=str(basis_root),dc_operation=str(dc_root) if dc_root else None,
            prior_preparation_operation=str(Path(prior_preparation_operation).resolve()) if prior_preparation_operation else None,
            aggregate_budget=budget,
            input_binding=binding,fresh_resources=fresh,candidate_id=packet['candidate_id'])
        _save(out/'allocation.json',allocation);guard()
        env=os.environ.copy();env.update(PYTHONPATH=str(source),PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',
            OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='',
            METACLAW_RFIC_NGSPICE=str(out/'dependencies/bin/ngspice_con.exe'),
            METACLAW_RFIC_DEPENDENCIES=str(out/'dependencies/amplifier'),
            METACLAW_RFIC_INVERSE_DEPENDENCIES=str(out/'dependencies/inverse'))
        from metaclaw_core import owned_process
        with (out/'worker.log').open('xb') as log,(out/'resources.jsonl').open('x',encoding='utf8') as resources:
            child=owned_process.popen([str(executable),'-B','-m','metaclaw_solvers.rfic_inverse.candidate_native_stage60',
                '--worker',str(out/'allocation.json')],cwd=out,env=env,stdout=log,stderr=subprocess.STDOUT,max_memory_bytes=limits['committed_memory_bytes'])
            dispatched=True;_save(out/'owned-process.json',dict(pid=child.pid,created_at=psutil.Process(child.pid).create_time(),
                ownership='suspended-start Windows kill-on-close Job'))
            while True:
                code=child.poll();ids=_job_ids(child);rss=0
                for pid in ids:
                    try:rss+=psutil.Process(pid).memory_info().rss
                    except psutil.NoSuchProcess:pass
                peak=max(peak,rss);guard()
                resources.write(json.dumps(dict(at=utc_now(),elapsed_seconds=time.monotonic()-started,
                    owned_pids=ids,rss_bytes=rss,output_bytes=_bytes(out),job=child.resource_usage()))+'\n');resources.flush()
                if rss>limits['committed_memory_bytes']:raise MemoryError('Complete native Job aggregate RSS ceiling')
                if code is not None:
                    if code!=0 or ids:raise RuntimeError('Native worker failed or descendants remain')
                    result=_read(out/'stage-result.json',2**20)
                    if result.get('status')!=('dc_campaign_completed' if mode=='dc' else 'ac_characterization_completed') or result.get('candidate_id')!=packet['candidate_id']:
                        raise ValueError('Complete exact-candidate native stage result required')
                    break
                time.sleep(.5)
    except BaseException as exc:failure=dict(type=type(exc).__name__,message=str(exc))
    finally:
        cleanup=basis_owner._cleanup(child,deadline=min(deadline,time.monotonic()+limits['cleanup_seconds']))
        if code is None and child is not None:code=child.returncode
        elapsed=time.monotonic()-started
        if elapsed>limits['total_seconds']:failure=failure or dict(type='AggregateDeadlineExceeded',message='Native staging, work and cleanup exceeded total allocation')
        if not cleanup['reaped']:failure=failure or dict(type='CleanupUnknown',message='Complete native Job census/closure required')
        if _bytes(out)>limits['output_bytes']-limits['receipt_reserve_bytes']:failure=failure or dict(type='OutputExceeded',message='Native complete output ceiling')
        result=dict(schema=SCHEMA,completed_at=utc_now(),mode=mode,status=mode+'_completed_clean' if failure is None else 'native_stage_failed',
            dispatched=dispatched,returncode=code,failure=failure,cleanup=cleanup,elapsed_seconds=elapsed,
            peak_observed_rss_bytes=peak,physical_qualification=False)
        _save(out/'completion.json',result)
    return result


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__);action=parser.add_mutually_exclusive_group()
    action.add_argument('--dc',action='store_true');action.add_argument('--ac',action='store_true');action.add_argument('--worker')
    for name in ('out','basis-operation','policy-path','source-root','python-executable','dc-operation','prior-preparation-operation'):parser.add_argument('--'+name)
    args=parser.parse_args(argv)
    if args.worker:return _worker(args.worker)
    if not args.dc and not args.ac:
        print(json.dumps(dict(schema=SCHEMA,status='proposal_only',DC=DC_LIMITS,AC=AC_LIMITS,native_dispatch=False),indent=2));return 0
    names=('out','basis_operation','policy_path','source_root','python_executable')
    if any(getattr(args,n) is None for n in names) or args.ac and args.dc_operation is None:
        parser.error('Explicit original basis/policy/runtime and accepted DC for AC required')
    result=run_stage(mode='dc' if args.dc else 'ac',dc_operation=args.dc_operation,
        prior_preparation_operation=args.prior_preparation_operation,**{n:getattr(args,n) for n in names})
    print(json.dumps(result,indent=2));return 0 if result['status'].endswith('_completed_clean') else 2


if __name__=='__main__':raise SystemExit(main())
