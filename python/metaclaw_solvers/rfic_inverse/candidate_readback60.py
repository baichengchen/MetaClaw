"""All original candidate source equations, power and H-jump current readback.

Pure bounded reader; native lifecycle authorization/cleanup remains the owned
caller's obligation. Actual fields are never replaced by impressed currents.
"""
from pathlib import Path,PurePosixPath
from datetime import datetime,timezone
import json,math
import numpy as np
from scipy import sparse
from metaclaw_core import yaml_io
from . import fem_apf60 as apf
from . import fem_mixed_scaling60 as scaling
from . import maxwell_solve as arithmetic
from . import fem_nedelec2_hybrid60 as hybrid
from . import fem_chart_current60 as current
from . import candidate_gpu_contract60 as gpu
from . import candidate_maxwell_io60 as io
from .candidate_frequency60 import _remaining
from .paired_csr60 import CompiledPairedCSR
from .charge_correction60 import paired_product
NS=17

def sampled_python_parity(matrix,high,low,sources,*,electric_size,paired_backend,
                          memory_budget_bytes,checkpoint):
 """Check complete actual rows using independent Python arithmetic.

 Deterministic rows span the original E and auxiliary blocks. Column
 compaction preserves every stored term and its order. All seventeen actual
 high/low/source columns enter product and ordered residual comparisons.
 This is sampled evidence, not full Python replay or field accuracy.
 """
 if not isinstance(paired_backend,CompiledPairedCSR) or not callable(checkpoint):
  raise ValueError('Explicit compiled backend and owned checkpoint required')
 if not sparse.issparse(matrix) or matrix.format!='csr':
  raise ValueError('Original mixed CSR operator required')
 n=matrix.shape[0]
 if (matrix.dtype!=np.complex128 or matrix.shape!=(n,n)
     or type(electric_size) is not int or not 0<electric_size<n
     or not isinstance(high,np.ndarray) or high.dtype!=np.complex128 or high.shape!=(n,17)
     or not isinstance(low,np.ndarray) or low.dtype!=np.complex128 or low.shape!=high.shape
     or not sparse.issparse(sources) or sources.shape!=(n,17)):
  raise ValueError('Original mixed operator and all17 actual paired sources required')
 rows=np.unique(np.r_[np.linspace(0,electric_size-1,min(32,electric_size),dtype=np.int64),
                       np.linspace(electric_size,n-1,min(32,n-electric_size),dtype=np.int64)])
 checkpoint()
 counts=matrix.indptr[rows+1]-matrix.indptr[rows]
 terms=int(counts.sum());maximum=int(counts.max(initial=0))
 # Admit row copies, index maps, all17 pairs, Python full expansions and
 # simultaneous native/Python outputs before any sampled matrix allocation.
 estimate=terms*2048+maximum*len(rows)*4*256+16*2**20
 if type(memory_budget_bytes) is not int or memory_budget_bytes<estimate:
  raise MemoryError('Sampled Python/native parity workspace exceeds admission')
 selected=matrix[rows];columns=np.unique(selected.indices)
 if not len(columns):columns=np.array([0],np.int64)
 sample=sparse.csr_matrix((selected.data.copy(),np.searchsorted(columns,selected.indices),
                          selected.indptr.copy()),shape=(len(rows),len(columns)))
 arithmetic._csr(sample,name='Complete original sampled rows')
 h=np.ascontiguousarray(high[columns]);l=np.ascontiguousarray(low[columns])
 rhs=np.ascontiguousarray(sources[rows].toarray(),dtype=complex)
 comparisons=0
 def exact(actual,expected,name):
  nonlocal comparisons
  if (not np.isfinite(actual).all() or not np.isfinite(expected).all()
      or not np.array_equal(np.ascontiguousarray(actual).view(np.uint64),
                            np.ascontiguousarray(expected).view(np.uint64))):
   raise ValueError('Actual sampled Python/native '+name+' arithmetic differs')
  comparisons+=1
 for first in range(0,17,4):
  checkpoint();last=min(first+4,17)
  kwargs=dict(memory_budget_bytes=memory_budget_bytes,chunk_rows=len(rows),checkpoint=checkpoint)
  expected=paired_product(sample,h[:,first:last],l[:,first:last],**kwargs)
  observed=paired_backend.product(sample,h[:,first:last],l[:,first:last],**kwargs)
  for actual,reference in zip(observed,expected):exact(actual,reference,'paired product')
  expected=arithmetic._compensated_difference(sample,h[:,first:last],rhs[:,first:last],
   state_low=l[:,first:last],chunk_rows=len(rows),checkpoint=checkpoint)
  observed=paired_backend.difference(sample,h[:,first:last],l[:,first:last],rhs[:,first:last],**kwargs)
  exact(observed,expected,'ordered residual')
 return dict(schema='metahz.rfic60-sampled-python-paired-parity/1',
  sampled_arithmetic_parity_passed=True,original_row_ids=rows.tolist(),
  original_rows=n,electric_rows=electric_size,sampled_rows=len(rows),
  complete_sampled_nonzeros=terms,compact_columns=len(columns),actual_sources=17,
  exact_array_comparisons=comparisons,product_high_low_bitwise_equal=True,
  ordered_residual_bitwise_equal=True,all_stored_terms_and_order_preserved=True,
  estimated_workspace_bytes=estimate,full_original_Python_parity_verified=False,
  full_equation_and_current_checks_still_required=True,physical_qualification=False)


def _coherence_batch_rows(memory_budget_bytes):
 """Reserve complete expansions, keeping each norm in its original1024 rows."""
 if type(memory_budget_bytes) is not int or memory_budget_bytes<16*2**20:
  raise MemoryError('Bounded compensated state-coherence workspace required')
 # Both136-term real/imag expansions, the old and replacement term lists,
 # Dekker/two_sum temporaries, finite checks, output pairs and norm scratch.
 # Inputs are views of the already reserved original high/low states.
 rows=min(8192,1024*((memory_budget_bytes-8*2**20)//(8192*1024)))
 return rows,8*2**20+8192*rows


def state_coherence(high,low,*,electric_size,memory_budget_bytes,checkpoint):
 """Independent original E, auxiliary H-coordinate and full-state coherence.

 Every actual column and both state parts enter compensated complex products
 and sums. No port projection or impressed current can establish this gate.
 """
 if (not callable(checkpoint) or type(electric_size) is not int or
     not isinstance(high,np.ndarray) or high.dtype!=np.complex128 or
     not isinstance(low,np.ndarray) or low.dtype!=np.complex128 or
     high.shape!=low.shape or high.ndim!=2 or high.shape[1]!=17 or
     not 0<electric_size<len(high)):
  raise ValueError('Complete original17-column mixed high/low state required')
 batch_rows,_=_coherence_batch_rows(memory_budget_bytes)
 weights=np.r_[apf.coherent_weights(profile=apf.S1_PROFILE),-1+0j]
 norms=[]
 for first,last in ((0,electric_size),(electric_size,len(high))):
  numerator=denominator=0.
  for begin in range(first,last,batch_rows):
   checkpoint();end=min(begin+batch_rows,last)
   h=high[begin:end];l=low[begin:end]
   if not np.isfinite(h).all() or not np.isfinite(l).all():raise ValueError('Finite complete original states required')
   # Keep the complete product/sum expansions until all source terms and the
   # separately solved column cancel. Sequential twofold compression loses
   # small terms when large intermediate sources cancel much later.
   # Expansions are elementwise across rows. Amortize Python dispatch across
   # several original blocks without changing any row's arithmetic order.
   dh,dl=arithmetic.combine_twofold_states(h,l,weights[:,None],chunk_rows=batch_rows,checkpoint=checkpoint)
   # Preserve the original1024-row norms, their tails and sequential hypot
   # order exactly; neither E/aux boundaries nor reductions are regrouped.
   for local in range(0,end-begin,1024):
    checkpoint();stop=min(local+1024,end-begin)
    delta=(dh[local:stop]+dl[local:stop])[:,0]
    actual=h[local:stop,16]+l[local:stop,16]
    numerator=math.hypot(numerator,float(arithmetic._norm_columns(delta[:,None])[0]))
    denominator=math.hypot(denominator,float(arithmetic._norm_columns(actual[:,None])[0]))
  norms.append((numerator,denominator))
 norms.append((math.hypot(*(r[0] for r in norms)),math.hypot(*(r[1] for r in norms))))
 relative=[a/max(b,1e-300) for a,b in norms]
 if not all(math.isfinite(v) for v in relative):raise ValueError('Finite original state coherence required')
 return dict(electric_relative=relative[0],auxiliary_relative=relative[1],mixed_relative=relative[2],
  original_state_coherence_passed=all(v<=1e-10 for v in relative),relative_limit=1e-10,
  both_original_state_parts_consumed=True,actual_column=16,independent_basis_columns=16,
  auxiliary_scope='original mixed auxiliary coordinates; not a spatial H-field norm or accuracy claim',
  physical_qualification=False)

def cell_norms(values,offsets,checkpoint=None):
 """Stable complete norms for mixed3/12-row cells; no uniform12 assumption."""
 if values.ndim!=2 or offsets.ndim!=1 or offsets.dtype.kind not in 'iu' or offsets[0]!=0 or offsets[-1]!=len(values):raise ValueError('Closed cell-offset roster required')
 if not np.isin(np.diff(offsets),(3,12)).all() or not np.isfinite(values).all():raise ValueError('Finite degree-aware local rows required')
 result=np.empty((len(offsets)-1,values.shape[1]))
 for first in range(0,len(result),4096):
  if checkpoint:checkpoint()
  end=min(first+4096,len(result));startrow=int(offsets[first]);endrow=int(offsets[end])
  local=offsets[first:end+1]-startrow;absolute=abs(values[startrow:endrow])
  maximum=np.maximum.reduceat(absolute,local[:-1],axis=0)
  repeated=np.repeat(np.where(maximum==0,1,maximum),np.diff(local),axis=0)
  result[first:end]=maximum*np.sqrt(np.add.reduceat((absolute/repeated)**2,local[:-1],axis=0))
 return result

def lower_residual_diagnostics(residual,de,wz,offsets,checkpoint=None):
 numerator=cell_norms(residual,offsets,checkpoint)
 scale=cell_norms(de,offsets,checkpoint)+cell_norms(wz,offsets,checkpoint)
 denominator=np.maximum(scale,np.maximum(scale.max(axis=0)*1e-12,1e-300))
 relative=numerator/denominator
 total=arithmetic._norm_columns(residual)/np.maximum(arithmetic._norm_columns(de)+arithmetic._norm_columns(wz),1e-300)
 worst=np.argmax(relative,axis=0)
 return dict(each_lower_global_relative=total.tolist(),each_maximum_cell_relative=relative.max(axis=0).tolist(),
  worst_cell_ids=worst.tolist(),all_cells_consumed=len(offsets)-1,
  degree_aware_auxiliary_row_count=int(offsets[-1]),denominator='norm(De)+norm(W_inverse*z); per-source1e-12 maximum-cell floor; absolute1e-300',
  within_retained_1e10_residual_limit=bool(np.all(total<=1e-10) and np.all(relative<=1e-10)))

def pair_quadratic(matrix,high,low,backend,checkpoint,memory_budget_bytes):
 """Full complex quadratic form with both original state/product components.

 Compensated sparse product plus per-column math.fsum of every product term;
 no whole-volume polynomial construction or fitted power normalization.
 """
 out=np.empty(high.shape[1],complex)
 for begin in range(0,high.shape[1],4):
  end_source=min(begin+4,high.shape[1])
  if checkpoint:checkpoint()
  product=paired_product if backend is None else backend.product
  oh,ol=product(matrix.astype(complex),high[:,begin:end_source],low[:,begin:end_source],memory_budget_bytes=memory_budget_bytes,checkpoint=checkpoint)
  for local_column,column in enumerate(range(begin,end_source)):
   def terms(imaginary):
    for first in range(0,len(high),65536):
     if checkpoint:checkpoint()
     end=min(first+65536,len(high))
     for left in (high[first:end,column],low[first:end,column]):
      for right in (oh[first:end,local_column],ol[first:end,local_column]):
       product=left.conj()*right
       yield from product.imag if imaginary else product.real
   out[column]=complex(math.fsum(terms(False)),math.fsum(terms(True)))
 return out

def admit_min2_history(events,*,cells,auxiliary_exponent,columns=NS):
 rows=[v for v in events if isinstance(v,dict) and v.get('stage')=='streamed_column_residual']
 if [r.get('column') for r in rows]!=list(range(columns)):raise ValueError('All actual source stopping records required')
 records=[]
 for row in rows:
  if row.get('state')!='passed' or row.get('mixed_cell_count')!=cells or row.get('auxiliary_exponent')!=auxiliary_exponent or row.get('residual_tolerance')!=1e-10 or row.get('minimum_streamed_corrections')!=2:raise ValueError('Unchanged min2 original stopping policy required')
  history=row.get('mixed_residual_history');old=row.get('residual_history')
  if not isinstance(history,list) or not 3<=len(history)<=4 or not isinstance(old,list) or len(old)!=len(history):raise ValueError('Initial check and two or three actual corrections required')
  values=np.asarray(history);original=np.asarray(old)
  if values.dtype.kind not in 'if' or values.shape!=(len(history),3) or not np.isfinite(values).all() or np.any(values<0):raise ValueError('Complete finite three-norm history required')
  if original.dtype.kind not in 'if' or original.shape!=(len(history),) or not np.isfinite(original).all() or np.any(original<0):raise ValueError('Complete finite transported history required')
  final=[row.get(k) for k in ('maxwell_relative_residual','original_SI_global_relative','original_SI_local_relative')]
  if any(type(v) not in (int,float) or not math.isfinite(v) or not 0<=v<=1e-10 for v in final) or np.any(values[-1]>1e-10):raise ValueError('All unchanged1e-10 final stopping gates required')
  if final[1:]!=history[-1][1:] or final[0]!=old[-1]:raise ValueError('Final history and stopping values differ')
  cell=row.get('worst_original_cell')
  if type(cell) is not int or not -1<=cell<cells or cell==-1 and final[2]!=0:raise ValueError('Bound original worst-cell identity required')
  records.append(dict(column=row['column'],corrections=len(history)-1,original_SI_global=final[1],original_SI_local=final[2],transported=final[0]))
 return dict(actual_sources=len(records),records=records,native_history_passed=True,independent_original_SI_readback_required=True)

def power_diagnostics(voltage,currents,joule,electric,magnetic,radiated,frequency_hz):
 omega=2*math.pi*frequency_hz
 source=np.sum(voltage*currents.conj(),axis=0)
 assembled=joule+radiated+1j*omega*(magnetic-electric)
 relative=np.abs(source-assembled)/np.maximum(np.abs(source),1e-300)
 real_relative=abs(source.real-(joule+radiated))/np.maximum(abs(source.real),1e-300)
 return dict(source_power=source,assembled_matrix_power=assembled,complex_relative=relative,real_relative=real_relative,
  joule_RMS_W=joule,radiation_RMS_W=radiated,electric_integral_J=electric,magnetic_integral_J=magnetic,
  phasor='exp(+j omega t)',amplitudes='RMS',physical_interface_qualified=False)


def validate_native_binding(rebound,binding):
 """Match the fresh physical and retained APF identity to the GPU allocation."""
 gpu.validate_binding(binding)
 if rebound.get('source_rebind_verified') is not True:raise ValueError('Fresh original candidate binding required')
 system=rebound['system'];meta=rebound['restored']['metadata'];nt=len(system.tetrahedra)
 offsets=system.auxiliary_offsets;n=system.operator.shape[0]+17;augmented=rebound['restored']['APF']
 gpu.exact(binding,candidate_id=meta['bound']['candidate_id'],conditional_member=meta['bound']['conditional_member'],
  frequency_hz=system.frequency_hz,n=n,nnz=augmented.nnz,electric=system.electric_size,
  auxiliary=int(offsets[-1]),cells=nt,auxiliary_exponent=int(rebound['frequency_system'].congruence.row_exponents[-1]))
 counts={str(k):int(np.sum(np.diff(offsets)==k)) for k in (3,12)}
 if binding['cell_degree_counts']!=counts:raise ValueError('Native allocation differs from original complete cell roster')
 return dict(binding)


def read_closed_native_operation(rebound,operation,*,expected_ac_operation,checkpoint):
 """Read exact owned factor/download closure before numerical replay.

 This admits only the current closed candidate_gpu_stage60 factor contract.
 Failed wrappers/recoveries require a separately reviewed explicit route; a
 successful native exit cannot silently erase their operational failures.
 """
 if not callable(checkpoint):raise ValueError('Owned readback checkpoint required')
 root=Path(operation).resolve();ac=Path(expected_ac_operation).resolve()
 if root.is_symlink() or not root.is_dir():raise ValueError('Original owned native operation required')
 def read(name):
  path=root/name;gpu.regular(path,maximum=4*2**20)
  return io._read_json(path,checkpoint)
 closed=read('completion.json');recovered=None
 if (root/'recovery-allocation.json').exists():
  # Explicit download-only recovery of a lost local wrapper: the original
  # operation stays unclosed and unmodified; its issued allocation and remote
  # identity bind the separately owned download and read-only cleanup verify.
  gpu.exact(closed,status='native_process_completed_download_recovered',failure=None,native_process_completed=True,
   download_complete=True,all_owned_processes_gone=True,gpu_calls=0,physical_qualification=False)
  issued=read('recovery-allocation.json')
  gpu.exact(issued,schema='metahz.rfic60-factor-download-recovery/1',dispatch=False,gpu_calls=0,physical_qualification=False)
  original=Path(issued['original_operation']).resolve()
  if original==root or original.is_symlink() or not original.is_dir() or (original/'completion.json').exists():
   raise ValueError('Distinct unclosed original native operation required for download recovery')
  def read_original(name):
   path=original/name;gpu.regular(path,maximum=4*2**20)
   return io._read_json(path,checkpoint)
  intent=read_original('dispatch-intent.json');allocation=read_original('allocation.json')
  if not (issued['remote_root']==closed['remote_root']==intent['remote_root']==allocation['remote_root']):
   raise ValueError('Recovered download must bind the original dispatched remote run')
  recovered=dict(original_operation=str(original),original_completion_absent=True,remote_root=issued['remote_root'])
 else:
  gpu.exact(closed,status='native_process_completed_download_complete',failure=None,analysis_only=False,
   dispatch_attempted=True,native_process_completed=True,download_complete=True,all_owned_processes_gone=True,
   physical_qualification=False)
  allocation=read('allocation.json')
 gpu.exact(allocation,schema='metahz.rfic60-candidate-gpu-allocation/1',execute=True,
  native_lineage_readback_passed=True,physical_qualification=False)
 if allocation!=read('remote/allocation.json'):raise ValueError('Downloaded native allocation differs from the original issued record')
 binding=validate_native_binding(rebound,allocation['inputs']);gpu.validate_plan(binding,allocation['plan'])
 if (allocation['plan']['analysis_only'] or Path(allocation['native_ac_operation']).resolve()!=ac
     or (Path(allocation['assembly_operation']).resolve()/'outputs')!=Path(rebound['restored']['result']['directory']).resolve()
     or Path(allocation['native_lineage']['AC_operation']).resolve()!=ac):
  raise ValueError('Exact factor, assembly and frozen native-AC lineage required')
 envelope=read('remote/envelope-result.json')
 gpu.exact(envelope,status='native_process_completed',failure=None,native_process_dispatched=True,
  native_process_completed=True,native_process_returncode=0,analysis_only=False,physical_qualification=False)
 gpu.exact(envelope['cleanup'],reaped=True,returncode=0)
 cleanup=read('remote-ownership-verify.json' if recovered else 'cleanup.json')
 gpu.validate_cleanup(cleanup)
 download=read('download.json');gpu.exact(download,complete=True)
 native=root/'remote/native';checkpoint();roster=gpu.raw_artifact_roster(native,binding)
 transfers=download.get('transfers')
 if not isinstance(transfers,list) or not 1<=len(transfers)<=2048:raise ValueError('Complete bounded download inventory required')
 seen=set();total=0
 for row in transfers:
  if not isinstance(row,dict) or set(row)!={'path','bytes'} or type(row['path']) is not str:
   raise ValueError('Exact original download inventory row required')
  relative=PurePosixPath(row['path'])
  if relative.is_absolute() or '..' in relative.parts or '\\' in row['path'] or ':' in row['path'] or row['path'] in seen:
   raise ValueError('Distinct relative original download identity required')
  checkpoint();gpu.integer(row['bytes'],'download bytes',1)
  gpu.regular(root/'remote'/Path(*relative.parts),expected=row['bytes']);seen.add(row['path']);total+=row['bytes']
 required={'allocation.json','envelope-result.json','native/events.yaml','native/response.bin'}
 required.update('native/'+r['name'] for r in roster['raw_files'])
 required.update('native/states/column-1-'+str(i)+'.yaml' for i in range(17))
 if not required<=seen or download.get('download_bytes')!=total:raise ValueError('All original native outputs must occur in the complete download receipt')
 events_path=native/'events.yaml'
 events=yaml_io.load_all(events_path.read_text(encoding='utf8'),max_bytes=2**20)
 admission=[v for v in events if isinstance(v,dict) and v.get('schema')=='metaclaw.generic-apf-driver/1' and v.get('stage')=='admitted']
 if len(admission)!=1:raise ValueError('Exactly one original native driver admission required')
 plan=allocation['plan']
 gpu.exact(admission[0],device_budget_bytes=plan['device_bytes'],host_budget_bytes=plan['host_bytes'],
  untracked_device_headroom_bytes=plan['device_headroom_bytes'])
 return dict(native_directory=str(native),native_binding=binding,native_operation=str(root),download_recovery=recovered,
  assembly_operation=allocation['assembly_operation'],native_ac_operation=str(ac),
  owned_factor_and_download_receipts_verified=True,complete_raw_artifact_extents_verified=roster,
  original_numerical_readback_required=True,source_current_readback_required=True,
  independent_complete_matrix_reassembly=False,physical_qualification=False)


def strict_current_observation(values,impressed):
 expected=np.column_stack((np.eye(16,dtype=complex),apf.coherent_weights(profile=apf.S1_PROFILE)))
 if (not isinstance(values,np.ndarray) or values.shape!=(16,17) or values.dtype!=np.complex128
     or not np.isfinite(values).all() or not np.array_equal(impressed,expected)):
  raise ValueError('Finite complete16 sheet observations and actual17 canonical sources required')
 errors=np.linalg.norm(values-impressed,axis=0)/np.linalg.norm(impressed,axis=0)
 coherent=values[:,16];basis=values[:,:16]@apf.coherent_weights(profile=apf.S1_PROFILE)
 coherence=float(np.linalg.norm(coherent-basis)/max(np.linalg.norm(coherent),1e-300))
 if not np.isfinite(errors).all() or not math.isfinite(coherence):raise ValueError('Finite complete current errors required')
 return dict(each_source_relative_current_error=errors.tolist(),observed_current_coherence_relative=coherence,
  within_one_percent_current_gate=bool(np.all(errors<=.01)),actual_coherent_current_within_1e10=coherence<=1e-10,
  strict_current_gate_passed=bool(np.all(errors<=.01) and coherence<=1e-10),
  current_gate_scope='All16 measured sheets for each16 basis plus actual coherent source',
  impressed_current_fitted_or_substituted=False,physical_qualification=False)


def observe_currents(rebound,high,low,*,memory_budget_bytes,checkpoint,paired_backend=None):
 """Use generic exact hybrid state projection and every signed source chart."""
 if rebound.get('source_rebind_verified') is not True:raise ValueError('Fresh source geometry rebind required')
 space=rebound['space'];system=rebound['system'];bound=space.bound
 a=bound['arrays'];rows={v['id']:v for v in bound['sources']};plans=[]
 for name in apf.S1_SOURCE_IDS:
  checkpoint();faces=bound['finite_face_arrays']['source:'+name]
  plans.append(current.plan_source(a['nodes_m'],a['tetrahedra'],faces['triangles'],faces['owner_cells'],
   a['cell_region_codes'],np.asarray(rows[name]['corners_m'],np.float64),source_id=name,
   memory_budget_bytes=memory_budget_bytes,checkpoint=checkpoint))
 ids=np.unique(np.concatenate([p['required_element_ids'] for p in plans]))
 if not np.all(np.diff(system.auxiliary_offsets)[ids]==12):raise ValueError('Every source owner must have its complete enriched auxiliary rows')
 prepared=hybrid.PreparedHybridPairs(system,high,low,memory_budget_bytes=memory_budget_bytes)
 needed=prepared.estimated_workspace_bytes+len(ids)*4*3*17*16+128*2**20
 if needed>memory_budget_bytes:raise MemoryError('Complete actual source H trace workspace admission')
 h=np.empty((len(ids),4,3,17),complex)
 for first in range(0,len(ids),64):
  checkpoint();end=min(first+64,len(ids));part=ids[first:end]
  ph,pl=prepared.extract(part,memory_budget_bytes=memory_budget_bytes,checkpoint=checkpoint,paired_backend=paired_backend)
  h[first:end]=current.auxiliary_vertex_fields(a['nodes_m'][a['tetrahedra'][part]],ph[:,20:],pl[:,20:],
   frequency_hz=system.frequency_hz,memory_budget_bytes=memory_budget_bytes,checkpoint=checkpoint,
   paired_backend=paired_backend)['H_auxiliary_A_m']
 del prepared
 values=[];rows=[]
 for plan in plans:
  observed=current.observe_source(plan,ids,h,memory_budget_bytes=memory_budget_bytes,checkpoint=checkpoint)
  values.append(observed['current_RMS_A'])
  rows.append({k:v for k,v in observed.items() if not isinstance(v,np.ndarray)})
 values=np.asarray(values);diagnostics=strict_current_observation(values,space.currents)
 return dict(**diagnostics,observed_current_RMS_A=values,impressed_current_RMS_A=space.currents,
  element_ids=ids,H_auxiliary_A_m=h,rows=rows,complete_source_columns=17,
  both_state_parts_consumed=True,native_fields_consumed=True,integer_products_compensated_before_geometry=True,
  current_observation_completed=True,frequency_hz=system.frequency_hz,candidate_id=bound['candidate_id'],
  conditional_member=bound['conditional_member'],mesh_convergence_verified=False,full_field_accuracy_verified=False)


class _Output:
 def __init__(self,directory,budget,memory_budget,checkpoint,admit):
  if not callable(checkpoint) or not callable(admit) or type(budget) is not int or budget<=0:
   raise ValueError('Owned checkpoint and positive output/prewrite admission required')
  self.root=Path(directory);self.budget=budget;self.memory_budget=memory_budget;self.reserved=0;self.check=checkpoint;self.admit=admit
  checkpoint();self.root.mkdir(parents=False,exist_ok=False)
 def reserve(self,size):
  self.check()
  if type(size) is not int or size<0 or self.reserved+size>self.budget:raise MemoryError('Complete readback output exceeds allocation')
  self.admit(size);self.reserved+=size
 def json(self,name,value):
  raw=io._json(value);self.reserve(len(raw))
  with (self.root/name).open('xb') as stream:stream.write(raw)
  if io._read_json(self.root/name,self.check)!=json.loads(raw):raise ValueError('Written readback JSON differs')
 def arrays(self,name,**values):
  if any(not isinstance(v,np.ndarray) for v in values.values()):raise ValueError('Typed numeric output arrays required')
  size=sum(v.nbytes+1024 for v in values.values())
  if 3*size+2**20>self.memory_budget:raise MemoryError('Combined readback output reread workspace')
  self.reserve(size)
  values={k:np.ascontiguousarray(v) for k,v in values.items()}
  roster={k:io._header(v) for k,v in values.items()}
  with (self.root/name).open('xb') as stream:np.savez(stream,**values)
  observed=io.read_array_bank(self.root/name,roster,memory_budget_bytes=self.memory_budget,
   file_budget_bytes=size,checkpoint=self.check)
  io._equal_arrays(observed,values,self.check)


def retain_current(out,result):
 out.arrays('source-currents.npz',observed_current_RMS_A=result['observed_current_RMS_A'],
  impressed_current_RMS_A=result['impressed_current_RMS_A'],
  each_source_relative_current_error=np.asarray(result['each_source_relative_current_error']))
 out.arrays('owner-H-auxiliary.npz',element_ids=result['element_ids'],
  H_auxiliary_vertex_xyz_A_m=result['H_auxiliary_A_m'].reshape(len(result['element_ids']),12,17),
  vertex_component_shape=np.array([4,3],np.int64))
 out.json('current-result.json',{k:v for k,v in result.items() if not isinstance(v,np.ndarray)})


def run_current_readback(rebound,native_directory,output_directory,*,native_binding,memory_budget_bytes,
                         output_budget_bytes,checkpoint,admit,paired_backend=None,progress=None):
 """Separate current deliverable; repeat scaled packet gates, not full SI power."""
 binding=validate_native_binding(rebound,native_binding);native=Path(native_directory);freq=rebound['frequency_system']
 if progress is not None and not callable(progress):raise ValueError('Explicit optional progress callback required')
 def phase(name):
  checkpoint()
  if progress:progress(name)
 memory_budget_bytes=_remaining(memory_budget_bytes,rebound['resident_bytes_upper'])
 out=_Output(output_directory,output_budget_bytes,memory_budget_bytes,checkpoint,admit)
 gpu.regular(native/'events.yaml',maximum=2**20)
 events=yaml_io.load_all((native/'events.yaml').read_text(encoding='utf8'),max_bytes=2**20)
 out.json('all17-min2-native-stopping.json',admit_min2_history(events,cells=binding['cells'],auxiliary_exponent=binding['auxiliary_exponent']))
 phase('all17_scaled_native_equations')
 packet=apf.read_native_control(freq.congruence.operator,freq.congruence.sources,freq.congruence.observations,
  Path(rebound['assembly_directory'])/'apf/original.apf',native,memory_budget_bytes=memory_budget_bytes,
  checkpoint=checkpoint,profile=apf.S1_PROFILE,paired_backend=paired_backend)
 out.json('scaled-native-numerical-readback.json',{k:v for k,v in packet.items() if k not in ('high','low','response')})
 n=rebound['system'].operator.shape[0]
 phase('recover_original_high_low')
 high,low=scaling.recover_pair(freq.congruence,packet['high'][:n],packet['low'][:n],
  memory_budget_bytes=memory_budget_bytes,checkpoint=checkpoint)
 del packet
 memory_budget_bytes=_remaining(memory_budget_bytes,high.nbytes+low.nbytes)
 if paired_backend is not None:
  phase('sampled_original_Python_arithmetic_parity')
  parity=sampled_python_parity(rebound['system'].operator,high,low,freq.sources,
   electric_size=rebound['system'].electric_size,paired_backend=paired_backend,
   memory_budget_bytes=memory_budget_bytes,checkpoint=checkpoint)
  out.json('sampled-python-arithmetic-parity.json',parity)
 else:parity=None
 phase('independent_original_field_state_coherence')
 coherence=state_coherence(high,low,electric_size=rebound['system'].electric_size,
  memory_budget_bytes=memory_budget_bytes,checkpoint=checkpoint)
 out.json('original-state-coherence.json',coherence)
 if not coherence['original_state_coherence_passed']:raise ValueError('Original state coherence failed; complete diagnostics retained')
 phase('all17_original_H_jump_currents')
 result=observe_currents(rebound,high,low,memory_budget_bytes=memory_budget_bytes,checkpoint=checkpoint,paired_backend=paired_backend)
 result['original_state_coherence']=coherence
 result['sampled_python_arithmetic_parity']=parity
 out.memory_budget=memory_budget_bytes;retain_current(out,result)
 return {k:v for k,v in result.items() if not isinstance(v,np.ndarray)}


def run_readback(rebound,native_directory,output_directory,*,native_binding,memory_budget_bytes,
                 output_budget_bytes,checkpoint,admit,paired_backend=None,include_current=True,progress=None):
 """Complete fixed numerical reader; caller owns dispatch/closure admission.

 A false measured current gate is retained as a failed physical criterion; it
 cannot be substituted, fitted away or promoted by numerical equation success.
 The native allocation and APF/events/states are checked here, but no wrapper
 cleanup or native provenance claim is inferred from a caller-provided record.
 """
 if paired_backend is not None and not isinstance(paired_backend,CompiledPairedCSR):
  raise ValueError('Explicit original paired backend instance required')
 if type(include_current) is not bool:raise ValueError('Explicit current-readback selection required')
 if progress is not None and not callable(progress):raise ValueError('Explicit optional progress callback required')
 def phase(name):
  checkpoint()
  if progress:progress(name)
 binding=validate_native_binding(rebound,native_binding);system=rebound['system'];freq=rebound['frequency_system']
 memory_budget_bytes=_remaining(memory_budget_bytes,rebound['resident_bytes_upper'])
 n=system.operator.shape[0];ne=system.electric_size;nt=len(system.tetrahedra)
 matrices=rebound['restored']['matrices'];native=Path(native_directory)
 if native.is_symlink() or not native.is_dir():raise ValueError('Original native directory required')
 if type(memory_budget_bytes) is not int or memory_budget_bytes<256*n*17+256*2**20:
  raise MemoryError('Complete all17 native/original pair and equation workspace admission')
 out=_Output(output_directory,output_budget_bytes,memory_budget_bytes,checkpoint,admit);start=datetime.now(timezone.utc)
 out.json('input-binding.json',dict(assembly_directory=rebound['assembly_directory'],native_directory=str(native.resolve()),
  candidate_binding=binding,source_ids=list(apf.S1_SOURCE_IDS),frequency_hz=system.frequency_hz,
  fresh_geometry_material_cap_source_binding=True,independent_complete_matrix_reassembly=False,
  native_lifecycle_receipt_required=True,native_execution_verified=False,physical_qualification=False))
 events_path=native/'events.yaml';gpu.regular(events_path,maximum=2**20)
 events=yaml_io.load_all(events_path.read_text(encoding='utf8'),max_bytes=2**20)
 out.json('all17-min2-native-stopping.json',admit_min2_history(events,cells=nt,auxiliary_exponent=binding['auxiliary_exponent']))
 phase('all17_scaled_native_equations')
 packet=apf.read_native_control(freq.congruence.operator,freq.congruence.sources,freq.congruence.observations,
  Path(rebound['assembly_directory'])/'apf/original.apf',native,memory_budget_bytes=memory_budget_bytes,
  checkpoint=checkpoint,profile=apf.S1_PROFILE,paired_backend=paired_backend)
 out.json('scaled-native-numerical-readback.json',{k:v for k,v in packet.items() if k not in ('high','low','response')})
 phase('recover_original_high_low')
 high,low=scaling.recover_pair(freq.congruence,packet['high'][:n],packet['low'][:n],
  memory_budget_bytes=memory_budget_bytes,checkpoint=checkpoint)
 response=packet['response'];del packet
 # Retained original pairs coexist with dense RHS/residual, De/Wz and norm
 # scratch. Reserve all of those before nested sparse/current/output helpers;
 # helpers additionally count their own arguments conservatively.
 retained_pair_and_equation_bytes=high.nbytes+low.nbytes+response.nbytes+6*16*n*17+32*2**20
 memory_budget_bytes=_remaining(memory_budget_bytes,retained_pair_and_equation_bytes)
 out.memory_budget=memory_budget_bytes
 if paired_backend is not None:
  phase('sampled_original_Python_arithmetic_parity')
  parity=sampled_python_parity(system.operator,high,low,freq.sources,electric_size=ne,
   paired_backend=paired_backend,memory_budget_bytes=memory_budget_bytes,checkpoint=checkpoint)
  out.json('sampled-python-arithmetic-parity.json',parity)
 else:parity=None
 phase('independent_original_field_state_coherence')
 coherence=state_coherence(high,low,electric_size=ne,memory_budget_bytes=memory_budget_bytes,checkpoint=checkpoint)
 out.json('original-state-coherence.json',coherence)
 def project(matrix,h=high,l=low):
  return arithmetic.project_twofold(matrix.astype(complex),h,l,checkpoint=checkpoint,
   paired_backend=paired_backend,memory_budget_bytes=memory_budget_bytes)
 phase('all17_original_SI_equations')
 voltage=project(freq.observations);projection=arithmetic._relative_columns(voltage,response)
 source=freq.sources.toarray()
 residual,global_relative=arithmetic.original_residual(system.operator,high,source,state_low=low,
  checkpoint=checkpoint,paired_backend=paired_backend,memory_budget_bytes=memory_budget_bytes)
 electric_relative=arithmetic._norm_columns(residual[:ne])/arithmetic._norm_columns(source[:ne])
 if np.any(source[ne:]!=0):raise ValueError('Original lower RHS must be exactly zero')
 del source
 phase('every_cell_lower_equations')
 de=project(system.integer_curl,high[:ne],low[:ne]);wz=project(system.inverse_curl_metric,high[ne:],low[ne:])
 lower=lower_residual_diagnostics(residual[ne:],de,wz,system.auxiliary_offsets,checkpoint)
 passed=bool(np.all(global_relative<=1e-10) and np.all(electric_relative<=1e-10) and
  np.all(projection<=1e-10) and lower['within_retained_1e10_residual_limit'] and coherence['original_state_coherence_passed'])
 out.json('original-SI-equations.json',dict(each_original_global_relative17=global_relative.tolist(),
  each_electric_relative17=electric_relative.tolist(),each_original_C_projection_relative17=projection.tolist(),
  lower=lower,original_state_coherence=coherence,numerical_equation_gates_passed=passed,physical_qualification=False))
 del residual,de,wz
 currents=rebound['space'].currents
 out.arrays('conditional16port-original-SI-response.npz',voltage_all17=voltage,Z16=voltage[:,:16],
  current_all17=currents,frequency_hz=np.array([system.frequency_hz]))
 energies={}
 for name,section in [('epsilon_mass',slice(0,ne)),('sigma_mass',slice(0,ne)),
                       ('inverse_curl_metric',slice(ne,None)),('radiation_mass',slice(0,ne))]:
  phase('matrix_power_'+name)
  energies[name]=pair_quadratic(matrices[name],high[section],low[section],paired_backend,checkpoint,memory_budget_bytes)
 omega=2*math.pi*system.frequency_hz
 power=power_diagnostics(voltage,currents,energies['sigma_mass'].real,energies['epsilon_mass'].real,
  energies['inverse_curl_metric'].real/omega**2,energies['radiation_mass'].real,system.frequency_hz)
 out.arrays('matrix-power-diagnostics.npz',**{k:v for k,v in power.items() if isinstance(v,np.ndarray)},
  **{'quadratic_'+k:v for k,v in energies.items()})
 z=voltage[:,:16];norm=max(float(np.linalg.norm(z,2)),1e-300)
 reciprocity=float(np.linalg.norm(z-z.T)/max(np.linalg.norm(z),1e-300))
 negative=max(0.,-float(np.linalg.eigvalsh((z+z.conj().T)/2).min())/norm)
 scattering=np.linalg.solve((z+50*np.eye(16)).T,(z-50*np.eye(16)).T).T
 maximum_sigma=float(np.linalg.svd(scattering,compute_uv=False).max())
 current_result=None
 if include_current:
  phase('all17_original_H_jump_currents')
  current_result=observe_currents(rebound,high,low,memory_budget_bytes=memory_budget_bytes,
   checkpoint=checkpoint,paired_backend=paired_backend)
  retain_current(out,current_result)
 result=dict(schema='metahz.rfic60-candidate-numerical-readback/1',started_at=start.isoformat(timespec='milliseconds'),
  completed_at=datetime.now(timezone.utc).isoformat(timespec='milliseconds'),candidate_binding=binding,
  candidate_id=binding['candidate_id'],conditional_member=binding['conditional_member'],frequency_hz=system.frequency_hz,
  source_ids=list(apf.S1_SOURCE_IDS),all17_sources_consumed=True,numerical_equation_gates_passed=passed,
  original_state_coherence=coherence,
  sampled_python_arithmetic_parity=parity,
  matrix_power_real_relative17=power['real_relative'].tolist(),matrix_power_complex_relative17=power['complex_relative'].tolist(),
  matrix_power_reference_tolerance=1e-9,matrix_power_within_reference_tolerance=bool(np.all(power['real_relative']<=1e-9) and np.all(power['complex_relative']<=1e-9)),
  complete_matrix_power_integrals_consumed=True,reciprocity_relative=reciprocity,negative_passivity_relative=negative,
  maximum_50ohm_scattering_singular_value=maximum_sigma,passive_numerical_gate_passed=bool(maximum_sigma<=1+1e-8),
  strict_current_gate_passed=current_result['strict_current_gate_passed'] if current_result else False,
  current_observation_completed=include_current,source_current_verified=False,power_field_integral_crosscheck_verified=False,
  rebound_resident_bytes_upper=rebound['resident_bytes_upper'],original_pair_and_equation_reserve_bytes=retained_pair_and_equation_bytes,
  mesh_convergence_verified=False,boundary_distance_qualified=False,full_field_accuracy_verified=False,
  native_lifecycle_verified=False,physical_qualification=False,complete_amplifier_qualified=False,native_solver_execution_by_reader=False)
 out.json('numerical-summary.json',result)
 if not passed or maximum_sigma>1+1e-8:raise ValueError('Original numerical equation/passivity gates failed; complete diagnostics retained')
 return result

