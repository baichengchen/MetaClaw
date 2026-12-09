"""Fresh complete finite-cap basis with bounded same-factor paired corrections.

No old state, bias, native compact equation, or solver request is accepted.
The caller owns the process tree, absolute time, RSS and aggregate disk caps.
A factor ceiling is an explicit reservation plus returned-fill check, not a
promise that SuperLU's transient allocations are bounded without that owner.
"""
from pathlib import Path
from datetime import datetime, timezone
import json
import math
import time

import numpy as np
from scipy import sparse
from scipy.sparse import linalg as spla

from . import conditional_dc60 as dc
from .conditional_native_bias60 import _replay_refined_system
from .maxwell_solve import original_residual

TOLERANCE=1e-10
MAX_CSR_CORRECTIONS=4
MAX_CELL_CORRECTIONS=2


def forecast(system, *, factor_nnz_limit):
    """Dynamic resident/observer/output reservation, before factor or state work."""
    if not isinstance(system,dc.StaticSystem):raise ValueError('Original StaticSystem required')
    n=system.operator.shape[0];ni=system.interior_count;nc=len(system.contact_ids)
    if (not 2<=nc<=32 or not 0<ni<n or n!=ni+nc or system.operator.shape!=(n,n)
            or system.interior_operator.shape!=(ni,ni) or system.terminal_rhs.shape!=(ni,nc)):
        raise ValueError('Complete dynamic finite-cap system required')
    if type(factor_nnz_limit) is not int or not 2*ni<=factor_nnz_limit<=2*ni*ni:
        raise ValueError('Explicit finite L plus U nonzero ceiling required')
    nt=len(system.tetrahedra);nnz=system.interior_operator.nnz
    stored=sum(a.nbytes for matrix in (system.operator,system.interior_operator)
               for a in (matrix.data,matrix.indices,matrix.indptr))
    # Include original copies/complex residual arrays, paired states/action,
    # sorted cell scatter, independent Gram and conservative factor workspace.
    numerical=(4*stored+nnz*48+n*nc*192+nt*nc*8+nt*4*(32*min(nc,4)+32)+256*2**20)
    factor_reserved=64*factor_nnz_limit+128*ni+64*2**20
    return dict(interior_unknowns=ni,reduced_unknowns=n,contacts=nc,cells=nt,
        factor_nnz_limit=factor_nnz_limit,factor_reserved_bytes=factor_reserved,
        estimated_peak_bytes=system.estimated_workspace_bytes+numerical+factor_reserved,
        maximum_retained_output_bytes=(1+MAX_CELL_CORRECTIONS)*n*nc*16+nc*nc*32+16*2**20,
        maximum_factorizations=1,maximum_numeric_solve_calls=1+MAX_CSR_CORRECTIONS+2*MAX_CELL_CORRECTIONS,
        native_compact_calls=0,physical_qualification=False)


def _validate(system, checkpoint):
    ni=system.interior_count;nc=len(system.contact_ids)
    if len(set(system.contact_ids))!=nc:raise ValueError('Unique ordered contacts required')
    for a in (system.operator,system.interior_operator):
        if not sparse.isspmatrix_csr(a) or a.dtype!=np.float64 or not a.has_canonical_format:
            raise ValueError('Canonical original real64 CSR required')
        checkpoint()
        if not np.isfinite(a.data).all():raise ValueError('Finite original CSR required')
    direct=system.operator[:ni,:ni]
    if any(not np.array_equal(getattr(direct,k),getattr(system.interior_operator,k)) for k in ('data','indices','indptr')):
        raise ValueError('Interior equation must be the exact original subblock')
    if (system.terminal_rhs.dtype!=np.float64 or not np.isfinite(system.terminal_rhs).all()
            or not np.array_equal(system.terminal_rhs,-system.operator[:ni,ni:].toarray())):
        raise ValueError('All original finite-cap RHS required')
    if np.any(np.linalg.norm(system.terminal_rhs,axis=0)<=0):raise ValueError('Every cap requires a nonzero original RHS')


def produce_basis(system, directory, *, factor_nnz_limit, memory_budget_bytes, checkpoint, admit):
    """Factor once, solve every cap column, retain both states and strict replay.

    This numerical core has no candidate-authentication authority. The separate
    candidate entry below rebinds scene/CAD/mesh/materials/caps before calling it.
    Failed observations remain in create-only histories and states. A caller
    must not interpret artifact existence as successful completion.
    """
    if not callable(checkpoint) or not callable(admit):raise ValueError('Owned checkpoint and prewrite admission required')
    plan=forecast(system,factor_nnz_limit=factor_nnz_limit)
    if type(memory_budget_bytes) is not int or not plan['estimated_peak_bytes']<=memory_budget_bytes<=16*2**30:
        raise MemoryError('Complete original static basis/factor/observer memory reservation')
    checkpoint();_validate(system,checkpoint)
    out=Path(directory)
    if not out.is_absolute() or not out.parent.is_dir():raise ValueError('Fresh absolute owned output directory required')
    admit(plan['maximum_retained_output_bytes']);out.mkdir(exist_ok=False)
    start=time.monotonic();ni=system.interior_count;nc=len(system.contact_ids);n=ni+nc
    originals=[(a,a.copy()) for a in (system.operator.data,system.operator.indices,system.operator.indptr,
        system.interior_operator.data,system.interior_operator.indices,system.interior_operator.indptr,system.terminal_rhs)]
    def unchanged():
        checkpoint()
        if any(not np.array_equal(a,b) for a,b in originals):raise ValueError('Original equation data mutated')
    def write(name,value):
        checkpoint();raw=json.dumps(value,indent=2,allow_nan=False).encode();admit(len(raw))
        with (out/name).open('xb') as f:f.write(raw)
    def bank(name,**arrays):
        checkpoint();reservation=sum(v.nbytes for v in arrays.values())+65536*len(arrays);admit(reservation)
        with (out/name).open('xb') as f:np.savez(f,**arrays)
        if (out/name).stat().st_size>reservation:raise MemoryError('Retained pair exceeded byte reservation')
        with np.load(out/name,allow_pickle=False) as z:
            if set(z.files)!=set(arrays):raise ValueError('Exact basis array roster required')
            for key,value in arrays.items():
                checkpoint()
                if z[key].dtype!=value.dtype or not np.array_equal(z[key],value):raise ValueError('Basis transport changed '+key)
    def cap_identity(high,low):
        if not np.array_equal(high[ni:],np.eye(nc)) or np.any(low[ni:]):raise ValueError('Exact finite-cap identity changed')
    def observe_csr(high,low):
        residual,relative=original_residual(A,high[:ni].astype(complex),rhs,
            state_low=low[:ni].astype(complex),checkpoint=checkpoint)
        if np.any(residual.imag):raise ValueError('Real original residual became complex')
        return residual.real.copy(),relative
    write('reservation.json',plan)
    failure=None;factor=None;solve_calls=0;csr_history=[];cell_history=[]
    try:
        A=system.interior_operator.astype(complex);rhs=system.terminal_rhs.astype(complex)
        checkpoint();t=time.monotonic()
        factor=spla.splu(system.interior_operator.tocsc(),permc_spec='MMD_AT_PLUS_A',diag_pivot_thresh=1.,
                         options={'Equil':False,'IterRefine':'NOREFINE'})
        checkpoint();unchanged()
        factor_stats=dict(factor_seconds=time.monotonic()-t,L_nnz=int(factor.L.nnz),U_nnz=int(factor.U.nnz),
            factor_count=1,permutation='MMD_AT_PLUS_A',Equil=False,automatic_refinement='NOREFINE')
        write('factor-stats.json',factor_stats)
        if factor_stats['L_nnz']+factor_stats['U_nnz']>factor_nnz_limit:raise MemoryError('Returned factor fill exceeds reservation')
        def solve(b):
            nonlocal solve_calls
            checkpoint();x=factor.solve(b);solve_calls+=1;checkpoint()
            if x.dtype!=np.float64 or x.shape!=b.shape or not np.isfinite(x).all():raise ValueError('Finite complete same-factor solve required')
            return x
        high=np.vstack((solve(system.terminal_rhs),np.eye(nc)));low=np.zeros((n,nc),float)
        _,add,_,_=dc._cell_pair_arithmetic()
        previous=math.inf
        for step in range(MAX_CSR_CORRECTIONS+1):
            cap_identity(high,low);residual,relative=observe_csr(high,low);worst=float(relative.max())
            csr_history.append(dict(step=step,relative_residuals=relative.tolist(),maximum=worst))
            write(f'CSR-step-{step:02d}.json',csr_history[-1])
            if worst<=TOLERANCE:break
            if step==MAX_CSR_CORRECTIONS or not worst<previous:raise ValueError('Finite original-CSR corrections exhausted or noncontracting')
            previous=worst;delta=solve(residual);high[:ni],low[:ni]=add(high[:ni],low[:ni],delta,0.)
        previous=math.inf
        # The physical observer sees every original cell and both state parts.
        observer_budget=memory_budget_bytes-plan['factor_reserved_bytes']-n*nc*96-A.data.nbytes
        for step in range(MAX_CELL_CORRECTIONS+1):
            cap_identity(high,low);bank(f'state-{step:02d}.npz',high=high,low=low)
            action=dc.cell_variational_action(system,high,low,memory_budget_bytes=observer_budget,checkpoint=checkpoint)
            physical=action['high']+action['low'];norm=np.linalg.norm(physical[:ni],axis=0)
            den=np.linalg.norm(physical[ni:],axis=0)
            if np.any(den<=0) or not np.isfinite(den).all():raise ValueError('Every contact needs a finite nonzero reaction')
            ratio=norm/den;_,relative=observe_csr(high,low)
            record=dict(step=step,original_CSR_relative=relative.tolist(),physical_interior_to_reaction=ratio.tolist())
            cell_history.append(record);write(f'cell-step-{step:02d}.json',record)
            if np.max(relative)>TOLERANCE:raise ValueError('Physical correction violates unchanged original CSR gate')
            if np.max(ratio)<=TOLERANCE:break
            aggregate=float(np.linalg.norm(norm))
            if step==MAX_CELL_CORRECTIONS or not aggregate<previous:raise ValueError('Finite physical-cell corrections exhausted or noncontracting')
            previous=aggregate
            for part in ('high','low'):
                delta=solve(-action[part][:ni]);high[:ni],low[:ni]=add(high[:ni],low[:ni],delta,0.)
        # Release the factor before the separate original-equation/cell/Gram replay.
        factor=None;del A,rhs,action,physical;unchanged()
        observed=_replay_refined_system(system,high,low,memory_budget_bytes=memory_budget_bytes,checkpoint=checkpoint)
        bank('refined-reduction-arrays.npz',**{name:observed[name] for name in
            ('G_S','independent_joule_gram','original_CSR_terminal_rows_S','original_relative_residuals')})
        unchanged();cap_identity(high,low)
        result=dict(schema='metahz.rfic60-fresh-static-basis/1',completed_at=datetime.now(timezone.utc).isoformat(timespec='milliseconds'),
            contact_ids=list(system.contact_ids),interior_unknowns=ni,reduced_unknowns=n,cells=len(system.tetrahedra),
            factor=factor_stats,numeric_solve_calls=solve_calls,csr_correction_count=len(csr_history)-1,
            correction_count=len(cell_history)-1,final_state_file=f'state-{len(cell_history)-1:02d}.npz',
            original_CSR_history=csr_history,physical_cell_history=cell_history,metrics=observed['metrics'],
            minimum_symmetric_eigenvalue_S=observed['minimum_symmetric_eigenvalue_S'],
            maximum_offdiagonal_S=observed['maximum_offdiagonal_S'],
            numerical_gates_passed=True,both_states_preserved=True,exact_finite_cap_identity=True,
            original_operator_modified=False,old_states_consumed=False,native_compact_calls=0,AC_runs=0,
            mesh_refinement_verified=False,physical_qualification=False,elapsed_seconds=time.monotonic()-start)
        write('basis-result.json',result)
        return result
    except BaseException as exc:
        failure=dict(type=type(exc).__name__,message=str(exc),numeric_solve_calls=solve_calls,
            original_CSR_history=csr_history,physical_cell_history=cell_history,physical_qualification=False)
        # Deadline/storage failures must be retained by the outer owner when
        # this checkpoint or its prewrite admission can no longer permit I/O.
        try:write('basis-failure.json',failure)
        except BaseException:pass
        raise
    finally:factor=None


def produce_candidate_basis(raw_arrays,cad,contract,descriptor,scene,assembly_directory,directory,*,
                            profile,memory_budget_bytes,factor_nnz_limit,checkpoint,admit,pdk_root):
    """Rebind actual candidate inputs and exact retained equations, then solve fresh."""
    from . import conditional_dc_io60 as transport
    from .candidate_static60 import _arrays
    if profile!=dc.ROUTING_PROFILE:raise ValueError('Explicit routing static resource profile required')
    if len(descriptor.get('unique_caps',{}))!=26 or len(descriptor.get('ports',[]))!=16:
        raise ValueError('Complete actual 26-cap/16-source candidate required')
    bound=dc.assemble_candidate(raw_arrays,cad,contract,descriptor,scene,profile=profile,
        memory_budget_bytes=memory_budget_bytes,checkpoint=checkpoint,pdk_root=pdk_root)
    root=Path(assembly_directory)
    path=root/'assembly-readback.json'
    if path.is_symlink() or not path.is_file() or path.stat().st_size>2**20:raise ValueError('Bounded retained candidate assembly receipt required')
    metadata=json.loads(path.read_text(encoding='utf8'))
    if (metadata.get('candidate_id')!=scene['candidate_id'] or metadata.get('conditional_member')!=descriptor['member']
            or metadata.get('contact_ids')!=list(bound['contact_ids']) or metadata.get('source_ids')!=list(bound['source_ids'])
            or metadata.get('all_serialized_arrays_reread_exactly') is not True):
        raise ValueError('Exact candidate/cap/source assembly binding required')
    retained=transport.load_static_system(root/'original-static-system.npz',metadata,profile=profile,
        memory_budget_bytes=memory_budget_bytes-bound['estimated_combined_workspace_bytes'],checkpoint=checkpoint)
    original=_arrays(bound['system'],bound['source_incidence']);restored=_arrays(retained['system'],retained['source_incidence'])
    if original.keys()!=restored.keys():raise ValueError('Complete original assembly roster differs')
    for name,a in original.items():
        checkpoint();b=restored[name]
        if a.shape!=b.shape or a.dtype!=b.dtype or not np.array_equal(a,b):raise ValueError('Reassembled candidate coefficient differs: '+name)
    del retained,restored,original
    mesh_reserved=bound['estimated_combined_workspace_bytes']-bound['system'].estimated_workspace_bytes
    result=produce_basis(bound['system'],directory,factor_nnz_limit=factor_nnz_limit,
        memory_budget_bytes=memory_budget_bytes-mesh_reserved,checkpoint=checkpoint,admit=admit)
    binding=dict(candidate_id=scene['candidate_id'],conditional_member=descriptor['member'],profile=profile,
        contact_ids=list(bound['contact_ids']),source_ids=list(bound['source_ids']),
        assembly_directory=str(root.resolve()),all_original_arrays_reassembled_equal=True,
        original_materials_and_caps_rebound=True,old_states_consumed=False,physical_qualification=False)
    raw=json.dumps(binding,indent=2).encode();checkpoint();admit(len(raw))
    with (Path(directory)/'candidate-binding.json').open('xb') as f:f.write(raw)
    return dict(result,candidate_binding=binding)


def read_candidate_basis(raw_arrays,cad,contract,descriptor,scene,artifact_directory,*,
                         completion_path,memory_budget_bytes,checkpoint,pdk_root):
    """Independent full candidate/state replay; no factor, solve or native call.

    Return the actual reconstructed system and both states for a subsequent
    native-point current observer. This is a geometry-root basis, not a trial
    operating point or a fabrication/current/field accuracy qualification.
    """
    from .conditional_native_bias60 import _read_refined_npz
    if not callable(checkpoint):raise ValueError('Owned independent replay checkpoint required')
    root=Path(artifact_directory).resolve(strict=True)
    def record(path):
        path=Path(path)
        if path.is_symlink() or not path.is_file() or not 0<path.stat().st_size<=2**20:
            raise ValueError('Bounded regular original basis record required')
        checkpoint();return json.loads(path.read_text(encoding='utf8'))
    completion=record(completion_path)
    if (completion.get('schema')!='metahz.rfic60-candidate-static-basis-operation/1'
            or completion.get('status')!='static_basis_completed' or completion.get('failure') is not None
            or type(completion.get('returncode')) is not int or completion['returncode']!=0
            or completion.get('cleanup',{}).get('reaped') is not True
            or completion['cleanup'].get('remaining_owned_pids')!=[]
            or completion['cleanup'].get('cleanup_errors')!=[]
            or completion.get('result_directory')!=str(root)):
        raise ValueError('Clean exact-result owned basis completion required')
    result=record(root/'basis-result.json');binding=record(root/'candidate-binding.json')
    step=result.get('correction_count');csr=result.get('csr_correction_count')
    contacts=list(descriptor.get('unique_caps',{}));sources=[p['id'] for p in descriptor.get('ports',[])]
    if (len(contacts)!=26 or len(sources)!=16 or len(set(sources))!=16
            or binding.get('candidate_id')!=scene['candidate_id'] or binding.get('conditional_member')!=descriptor['member']
            or binding.get('profile')!=dc.ROUTING_PROFILE or binding.get('contact_ids')!=contacts
            or binding.get('source_ids')!=sources or binding.get('all_original_arrays_reassembled_equal') is not True
            or binding.get('old_states_consumed') is not False or binding.get('physical_qualification') is not False):
        raise ValueError('Exact root-candidate 26-cap/16-source provenance required')
    if (result.get('schema')!='metahz.rfic60-fresh-static-basis/1' or type(step) is not int or not 0<=step<=MAX_CELL_CORRECTIONS
            or type(csr) is not int or not 0<=csr<=MAX_CSR_CORRECTIONS
            or result.get('final_state_file')!=f'state-{step:02d}.npz' or result.get('contact_ids')!=contacts
            or result.get('factor',{}).get('factor_count')!=1
            or result.get('numeric_solve_calls')!=1+csr+2*step
            or result.get('both_states_preserved') is not True or result.get('exact_finite_cap_identity') is not True
            or result.get('original_operator_modified') is not False or result.get('old_states_consumed') is not False
            or result.get('numerical_gates_passed') is not True or result.get('physical_qualification') is not False
            or result.get('native_compact_calls')!=0 or result.get('AC_runs')!=0):
        raise ValueError('Complete bounded fresh paired-basis producer required')
    bound=dc.assemble_candidate(raw_arrays,cad,contract,descriptor,scene,profile=dc.ROUTING_PROFILE,
        memory_budget_bytes=memory_budget_bytes,checkpoint=checkpoint,pdk_root=pdk_root)
    system=bound['system'];n=system.operator.shape[0];nc=len(system.contact_ids)
    if (result.get('interior_unknowns')!=system.interior_count or result.get('reduced_unknowns')!=n
            or result.get('cells')!=len(system.tetrahedra) or list(system.contact_ids)!=contacts):
        raise ValueError('Actual original geometry/reduced-basis dimensions differ')
    pair=_read_refined_npz(root/result['final_state_file'],{'high':(n,nc),'low':(n,nc)},
        byte_limit=min(512*2**20,n*nc*16+8192),checkpoint=checkpoint)
    saved=_read_refined_npz(root/'refined-reduction-arrays.npz',{
        'G_S':(nc,nc),'independent_joule_gram':(nc,nc),'original_CSR_terminal_rows_S':(nc,nc),
        'original_relative_residuals':(nc,)},byte_limit=2**20,checkpoint=checkpoint)
    mesh_reserved=bound['estimated_combined_workspace_bytes']-system.estimated_workspace_bytes
    observed=_replay_refined_system(system,pair['high'],pair['low'],
        memory_budget_bytes=memory_budget_bytes-mesh_reserved,checkpoint=checkpoint)
    for name,value in saved.items():
        if not np.array_equal(value,observed[name]):raise ValueError('Retained basis differs from original replay: '+name)
    if observed['metrics']!=result['metrics']:raise ValueError('Original numerical metrics differ from retained producer')
    return dict(bound=bound,high=pair['high'],low=pair['low'],numerical_reduction=observed,
        candidate_binding=binding,complete_original_CSR_cell_Gram_replayed=True,
        no_old_states_inherited=True,native_compact_calls=0,factorizations=0,
        actual_operating_point=False,current_margin_qualified=False,physical_qualification=False)
