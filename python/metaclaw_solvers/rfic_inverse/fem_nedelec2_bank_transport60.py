"""Explicit physical/coordinate Green-bank roles on the existing APF protocol.

No factorization or dispatch. The default3/17 physical profiles are unchanged.
This extracts the existing strict native event/vector rules for a separately
bound selected roster; coordinate injections are not RF ports or excitations.
"""
from pathlib import Path
import numpy as np
from scipy import sparse
from metaclaw_core import yaml_io
from .fem_apf60 import MAGIC,HEADER,_regular
from .fem_mixed_scaling60 import _scale_exact
from .fem_nedelec2_bank60 import _header,_inspect,_same_csr,_freeze
from .maxwell_solve import read_native_operator,original_residual,project_twofold,_relative_columns


def prepare_scaled_bank(operator,sources,observations,patch_indices,row_exponents,*,
                        physical_source_ids,physical_observation_ids,memory_budget_bytes):
    """Bind [R A R; R B,R U; C R;U.T R;zero] in one fixed congruence."""
    stored=sum(_header(a,n) for a,n in ((operator,'scaled A'),(sources,'scaled B'),(observations,'scaled C')))
    n=operator.shape[0];ns=sources.shape[1];no=observations.shape[0];ids=patch_indices;ex=row_exponents
    if (operator.shape!=(n,n) or sources.shape[0]!=n or observations.shape[1]!=n
        or not 1<=ns<=17 or not 1<=no<=16 or not isinstance(ids,np.ndarray) or ids.dtype!=np.int64
        or ids.ndim!=1 or not 1<=len(ids)<=64 or not isinstance(ex,np.ndarray)
        or ex.dtype not in (np.dtype('int32'),np.dtype('int64')) or ex.shape!=(n,)):
        raise ValueError('Complete scaled original bank dimensions required')
    for values,count in ((physical_source_ids,ns),(physical_observation_ids,no)):
        if not isinstance(values,tuple) or len(values)!=count or len(set(values))!=count or any(type(x) is not str or not x or len(x)>128 for x in values):
            raise ValueError('Complete unique physical source/observation roster required')
    k=len(ids);selected=k+max(ns,no)
    if selected>64:raise ValueError('Existing native64selected-column ceiling exceeded')
    estimate=8*stored+8*(n+selected+1)+24*(sources.nnz+observations.nnz+2*k)+ex.nbytes+ids.nbytes+64*2**20
    if type(memory_budget_bytes) is not int or memory_budget_bytes<estimate:raise MemoryError('Bank transport aggregate admission')
    if np.any(ids<0) or np.any(ids>=n) or np.any(np.diff(ids)<=0):raise ValueError('Sorted existing coordinate injection indices required')
    if np.any(ex<-1022) or np.any(ex>1023):raise ValueError('Finite normal reversible congruence required')
    for a in (operator,sources,observations):_inspect(a)
    values=_scale_exact(np.ones(k,complex),ex[ids])
    u=sparse.csr_matrix((values,(ids,np.arange(k))),shape=(n,k))
    b=sparse.hstack((sources,u,sparse.csr_matrix((n,selected-ns-k))),format='csr',dtype=complex)
    c=sparse.vstack((observations,u.T,sparse.csr_matrix((selected-no-k,n))),format='csr',dtype=complex)
    matrix=sparse.bmat([[operator,b],[c,sparse.csr_matrix((selected,selected))]],format='csr',dtype=complex)
    matrix.sum_duplicates();matrix.sort_indices()
    sources_roster=[dict(kind='physical',id=x) for x in physical_source_ids]+[dict(kind='coordinate_injection',original_SI_index=int(i)) for i in ids]
    sources_roster += [dict(kind='zero_padding') for _ in range(selected-len(sources_roster))]
    # Native streamed source columns must all be nonzero. The initial bank
    # contract therefore requires at least as many physical columns as rows.
    if ns<no:raise ValueError('Zero source padding is not an admitted actual RHS')
    obs_roster=[dict(kind='physical',id=x) for x in physical_observation_ids]+[dict(kind='coordinate_observation',original_SI_index=int(i)) for i in ids]
    obs_roster += [dict(kind='zero_padding') for _ in range(selected-len(obs_roster))]
    for i in range(selected):
        if not np.any(b[:,i].data!=0):raise ValueError('Every selected source must be an actual nonzero RHS')
    return dict(operator=_freeze(operator),sources=_freeze(b),observations=_freeze(c),augmented=_freeze(matrix),
        row_exponents=_freeze(ex),patch_indices=_freeze(ids),physical_source_count=ns,physical_observation_count=no,
        selected=selected,source_roles=sources_roster,observation_roles=obs_roster,
        estimated_workspace_bytes=estimate,physical_qualification=False)


def write_bank(problem,output,*,output_budget_bytes):
    """Use the exact existing MCAPF001 little-endian representation."""
    a=problem['augmented'];n=a.shape[0];selected=problem['selected']
    size=HEADER.size+8*(n+1)+24*a.nnz+8*selected
    if type(output_budget_bytes) is not int or output_budget_bytes<size+65536:raise MemoryError('Bank APF plus explicit role manifest exceeds output budget')
    path=Path(output)
    if path.exists():raise FileExistsError('New bank APF directory required')
    path.mkdir(parents=True)
    with (path/'original.apf').open('xb') as stream:
        stream.write(HEADER.pack(MAGIC,n,a.nnz,selected))
        for value,dtype in ((a.indptr,'<i8'),(a.indices,'<i8'),(a.data,'<c16'),(np.arange(n-selected,n),'<i8')):
            stream.write(np.asarray(value,dtype=dtype).tobytes())
    meta=dict(schema='metahz.enriched-selected-bank-apf/1',selected_columns=selected,
        source_roles=problem['source_roles'],observation_roles=problem['observation_roles'],
        input_bytes=size,source_port_label_is_backend_transport_only=True,native_execution=False,physical_qualification=False)
    yaml_io.write_yaml(path/'manifest.yaml',meta,overwrite=False)
    return meta


def _events(path,selected):
    """Existing fem_apf60 lifecycle rules, count-bound without RF role aliases."""
    raw=_regular(path,4*2**20).read_text(encoding='utf-8');events=[]
    if not raw.startswith('---\n'):raise ValueError('Complete native event stream required')
    for document in raw.split('---\n')[1:]:
        if not document.endswith('...\n'):raise ValueError('Incomplete native event document')
        event=yaml_io.loads(document,max_bytes=65536)
        if type(event) is not dict or event.get('schema') not in ('metaclaw.generic-apf-driver/1','metaclaw.pngf-preparation-cudss.v2'):
            raise ValueError('Unexpected generic native event schema')
        if event.get('stage') in ('failed','failure') or event.get('state')=='failed':raise ValueError('Failed native packet')
        events.append(event)
    driver=[x for x in events if x['schema']=='metaclaw.generic-apf-driver/1'];native=[x for x in events if x['schema']=='metaclaw.pngf-preparation-cudss.v2']
    if (len(driver)!=2 or [x.get('stage') for x in driver]!=['admitted','completed'] or events[0] is not driver[0] or events[-1] is not driver[-1]
        or driver[0].get('original_CSR_unchanged') is not True or driver[0].get('D_exactly_zero') is not True
        or driver[-1].get('checked_native_close') is not True or driver[-1].get('native_execution') is not True
        or driver[-1].get('selected_columns')!=selected or driver[-1].get('solved_source_columns')!=selected
        or driver[-1].get('response_file')!='response.bin' or driver[-1].get('response_order')!='column_major'
        or driver[-1].get('state_high_and_low_required') is not True or driver[-1].get('physical_qualification') is not False):
        raise ValueError('Generic admission/completion roles differ')
    close=[x for x in native if x.get('stage')=='backend_close'];done=[x for x in native if x.get('stage')=='complete']
    if (len(close)!=1 or close[0].get('state')!='completed' or close[0].get('persistent_stream_teardown_checked') is not True
        or len(done)!=1 or done[0].get('frequency_teardown_checked') is not True or done[0].get('state')!='factorized_and_returned'
        or type(done[0].get('frequency_sequence')) is not int or done[0]['frequency_sequence']!=1 or events.index(done[0])>=events.index(close[0])):
        raise ValueError('Checked frequency and persistent native teardown required')
    columns=[x for x in native if x.get('stage')=='streamed_column_residual']
    if ([x.get('column') for x in columns]!=list(range(selected)) or any(x.get('state')!='passed' or x.get('column_kind')!='port'
        or x.get('frequency_sequence')!=1 or not 0<events.index(x)<events.index(done[0]) for x in columns)):
        raise ValueError('Every actual selected source-column receipt required in order')
    for row in columns:
        value=row.get('maxwell_relative_residual')
        if type(value) not in (int,float) or not np.isfinite(value) or not 0<=value<=1e-10 or row.get('residual_tolerance')!=1e-10:raise ValueError('Native original residual receipt fails')
    return events


def read_bank_native(problem,input_file,output,*,memory_budget_bytes,checkpoint=None):
    """Rebind exact APF, all actual RHS, high/low states, responses and close."""
    a,b,c=problem['operator'],problem['sources'],problem['observations'];selected=problem['selected'];n=a.shape[0]
    estimate=problem['estimated_workspace_bytes']+12*(n+selected)*selected*16+min(n,2048)*selected*1024
    if type(memory_budget_bytes) is not int or memory_budget_bytes<estimate:raise MemoryError('Complete bank pair/output/residual admission')
    manifest=yaml_io.read_yaml(_regular(Path(input_file).parent/'manifest.yaml',65536),max_bytes=65536)
    if (manifest.get('schema')!='metahz.enriched-selected-bank-apf/1' or manifest.get('selected_columns')!=selected
        or manifest.get('source_roles')!=problem['source_roles'] or manifest.get('observation_roles')!=problem['observation_roles']):
        raise ValueError('Original physical/coordinate source and observation role manifest differs')
    original=read_native_operator(_regular(input_file,memory_budget_bytes),source_count=selected,memory_budget_bytes=memory_budget_bytes)
    if any(not _same_csr(original[key],value) for key,value in (('operator',a),('sources',b),('observations',c))):raise ValueError('Bank APF differs from exact original source and coordinate roles')
    output=Path(output);events=_events(output/'events.yaml',selected);length=(n+selected)*16
    h=np.empty((n+selected,selected),complex);l=np.empty_like(h)
    for i in range(selected):
        if checkpoint:checkpoint()
        prefix='column-1-'+str(i);meta=yaml_io.read_yaml(_regular(output/'states'/(prefix+'.yaml'),65536),max_bytes=65536)
        required=dict(schema='metaclaw.pngf-native-full-state/1',frequency_sequence=1,column=i,column_kind='port',
            augmented_unknowns=n+selected,interior_unknowns=n,schur_dimension=selected,source_port_column=i,
            state_representation='complex128_high_plus_low',state_low_required=True,full_state_retained=True,
            vector_dtype='complex128_little_endian',physical_validation=False)
        if any(type(meta.get(k)) is not type(v) or meta.get(k)!=v for k,v in required.items()):raise ValueError('Retained selected-column metadata differs')
        arrays=[]
        for suffix,key in (('.state-high.bin','state_high_file'),('.state-low.bin','state_low_file'),('.rhs.bin','source_file')):
            filename=prefix+suffix
            if meta.get(key)!=filename:raise ValueError('Retained vector filename differs')
            path=_regular(output/'states'/filename,length)
            if path.stat().st_size!=length:raise ValueError('Complete selected vector length differs')
            value=np.fromfile(path,dtype='<c16')
            if not np.isfinite(value).all():raise ValueError('Nonfinite selected vector')
            arrays.append(value)
        if not np.array_equal(arrays[2],np.r_[b[:,i].toarray().ravel(),np.zeros(selected,complex)]):raise ValueError('Retained RHS differs from physical/coordinate source')
        h[:,i],l[:,i]=arrays[:2]
    response_path=_regular(output/'response.bin',selected*selected*16)
    if response_path.stat().st_size!=selected*selected*16:raise ValueError('Complete selected response required')
    response=np.fromfile(response_path,dtype='<c16').reshape((selected,selected),order='F')
    if not np.isfinite(response).all() or np.any(h[n:]!=0) or np.any(l[n:]!=0):raise ValueError('Finite response and exactly zero boundary states required')
    zero=[i for i,r in enumerate(problem['observation_roles']) if r['kind']=='zero_padding']
    if np.any(response[zero]!=0):raise ValueError('Padded observations must be exactly zero')
    errors=[];projected=np.empty_like(response)
    for first in range(0,selected,4):
        end=min(first+4,selected)
        _,relative=original_residual(a,h[:n,first:end],b[:,first:end].toarray(),state_low=l[:n,first:end],checkpoint=checkpoint)
        if not np.isfinite(relative).all() or np.any(relative>1e-10):raise ValueError('Original selected-column residual fails')
        errors.extend(relative.tolist());projected[:,first:end]=project_twofold(c,h[:n,first:end],l[:n,first:end],checkpoint=checkpoint)
    error=_relative_columns(response,projected)
    if not np.isfinite(error).all() or np.any(error>1e-10):raise ValueError('Selected original-pair response differs')
    return dict(high=h,low=l,response=response,projected_response=projected,original_each_source_residual=errors,
        response_each_source_relative_error=error,source_roles=problem['source_roles'],observation_roles=problem['observation_roles'],
        all_original_columns_and_close_verified=True,retained_event_count=len(events),physical_qualification=False,
        no_RF_normalization_inferred_from_coordinate_columns=True)
