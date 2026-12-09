"""Compose closed routing field operations with the independently replayed bias.

This CPU-only reader dispatches no solver. Its caller owns the deadline, memory,
input leases and process closure. It preserves failed current/power diagnostics
and never turns algebraic agreement into spatial or physical qualification.
"""
from pathlib import Path, PurePosixPath
from datetime import datetime, timezone
import csv
import io
import json

import numpy as np

from . import candidate_gpu_contract60 as gpu
from . import candidate_stage_process60 as owner
from . import coupling60
from . import routing60
from .candidate_native_stage60 import read_completed_lineage
from .contract60 import frozen_specification
from .coupling import CONVENTION
from .fem_apf60 import S1_PROFILE, S1_SOURCE_IDS, coherent_weights
from .native_evidence60 import _npz

FREQUENCIES = (58e9, 59e9, 60e9, 61e9, 62e9)
SCHEMA = 'metahz.rfic60-routing-composition/1'
POWER_SCOPE = 'original_discrete_matrix_quadratic_closure; algebraic equation consistency, not an independent spatial field-integral crosscheck'


def discretization_binding(operation, checkpoint):
    """Resolve one closed base assembly; frequency alone cannot select a mesh."""
    root = Path(operation).resolve(strict=True)
    allocation = _json(root/'allocation.json', checkpoint)
    mode = allocation.get('mode')
    if mode not in ('assembly','frequency'):
        raise ValueError('Known closed assembly or direct frequency producer required')
    base = root if mode == 'assembly' else Path(allocation['assembly_operation']).resolve(strict=True)
    if mode == 'frequency' and base == root:
        raise ValueError('Direct frequency requires a distinct original base assembly')
    records = {}
    for path, expected_mode in ((root,mode),(base,'assembly')):
        end = _json(path/'completion.json',checkpoint)
        gpu.exact(end,mode=expected_mode,status=expected_mode+'_completed_clean',dispatched=True,returncode=0,failure=None)
        cleanup = end.get('cleanup',{})
        if (cleanup.get('all_owned_processes_gone') is not True or cleanup.get('remaining_owned_pids') != []
                or any(cleanup.get(k) for k in ('error','close_error','cleanup_errors','input_lease_close_error'))):
            raise ValueError('Base discretization producer must be independently closed')
        declared = _json(path/'allocation.json',checkpoint)
        if declared.get('mode') != expected_mode:
            raise ValueError('Frequency must resolve directly to an original assembly')
        meta = _json(path/'outputs/assembly-metadata.json',checkpoint)
        gpu.exact(meta,native_execution=False,native_factorization=False,physical_qualification=False)
        records[path] = (declared,meta)
    original,reference = records[base]; _,metadata = records[root]
    # These contain exact topology/material/source declarations and the complete
    # original assembly policy. Scaling is frequency dependent and is excluded.
    for key in ('bound','candidate_summary','plan','matrix_shapes','finite_face_array_map',
                'geometry_array_names','coefficient_array_names','source_definitions','numerical_source_profile'):
        before,after = reference[key],metadata[key]
        if key in ('bound','candidate_summary'):
            before = {k:v for k,v in before.items() if k != 'frequency_hz'}
            after = {k:v for k,v in after.items() if k != 'frequency_hz'}
            if key == 'candidate_summary' and mode == 'frequency':
                frequency_annotations = dict(nondispersive_reference_frequency_hz=reference['frequency_hz'],
                    exact_frequency_sample=True,interpolated=False,original_coefficients_reused_without_changes=True)
                gpu.exact(after,**frequency_annotations)
                after = {k:v for k,v in after.items() if k not in frequency_annotations}
        if before != after:
            raise ValueError('Frequency changed the original base discretization: '+key)
    summary = reference['candidate_summary']
    if (original['enrichment'] != summary['enrichment']
            or metadata['candidate_summary']['frequency_hz'] != metadata['frequency_hz']
            or mode == 'frequency' and (allocation['enrichment'] != original['enrichment']
                or allocation['frequency_hz'] != metadata['frequency_hz'])):
        raise ValueError('Exact original enrichment/frequency producer binding required')
    return dict(base_assembly_operation=str(base), mesh_operation=str(Path(original['mesh_directory']).resolve()),
        enrichment=original['enrichment'], plan=reference['plan'], matrix_shapes=reference['matrix_shapes'],
        dimensions={k:summary[k] for k in ('nodes','tetrahedra','regions','conductor_cells','required_complete_cells',
            'marked_cells','electric_before_caps','electric_after_caps','auxiliary','mixed_after_caps',
            'augmented_unknowns','source_columns','exterior_triangles')},
        same_base_discretization_required=True)


def _json(path, checkpoint):
    checkpoint()
    gpu.regular(path, maximum=64*2**20)
    return owner._read(path)


def _closed(path, mode, checkpoint):
    root = Path(path).resolve(strict=True)
    end = _json(root/'completion.json', checkpoint)
    gpu.exact(end, mode=mode, status=mode+'_completed_clean', dispatched=True,
              returncode=0, failure=None, physical_qualification=False)
    cleanup = end.get('cleanup', {})
    if (cleanup.get('all_owned_processes_gone') is not True
            or cleanup.get('remaining_owned_pids') != []
            or any(cleanup.get(k) for k in ('error', 'close_error', 'cleanup_errors', 'input_lease_close_error'))):
        raise ValueError('Complete owned field operation closure required')
    allocation = _json(root/'allocation.json', checkpoint)
    stage = _json(root/'stage-result.json', checkpoint)
    gpu.exact(stage, status=mode+'_completed', mode=mode, native_calls=0,
              gpu_calls=0, original_input_read_leases=True, physical_qualification=False)
    if (stage['candidate_id'] != allocation['candidate_id']
            or stage['source_member'] != allocation['member']
            or stage['frequency_hz'] != allocation['frequency_hz']):
        raise ValueError('Field producer allocation/result identity differs')
    return root, allocation, stage


def _errors(value, name, bound=None):
    array = np.asarray(value)
    if (array.shape != (17,) or np.iscomplexobj(array) or not np.isfinite(array).all()
            or np.any(array < 0) or bound is not None and np.any(array > bound)):
        raise ValueError('Complete finite original seventeen-source diagnostic required: '+name)
    return array.copy()


def _coherence(record):
    gpu.exact(record, original_state_coherence_passed=True, relative_limit=1e-10,
              both_original_state_parts_consumed=True, actual_column=16, independent_basis_columns=16)
    for key in ('electric_relative','auxiliary_relative','mixed_relative'):
        value = record.get(key)
        if type(value) not in (int,float) or not np.isfinite(value) or not 0 <= value <= 1e-10:
            raise ValueError('Independent original electric/auxiliary/mixed state coherence required')
    return record


def _native_closure(root, *, binding, assembly, ac, checkpoint):
    """Independently reopen the original factor/download chain, without solving."""
    root=Path(root).resolve();gpu.validate_binding(binding)
    end=_json(root/'completion.json',checkpoint)
    gpu.exact(end,status='native_process_completed_download_complete',failure=None,analysis_only=False,
        dispatch_attempted=True,native_process_completed=True,download_complete=True,
        all_owned_processes_gone=True,physical_qualification=False)
    allocation=_json(root/'allocation.json',checkpoint)
    gpu.exact(allocation,schema='metahz.rfic60-candidate-gpu-allocation/1',execute=True,
        native_lineage_readback_passed=True,physical_qualification=False)
    if (allocation!=_json(root/'remote/allocation.json',checkpoint) or allocation['inputs']!=binding
            or Path(allocation['assembly_operation']).resolve()!=assembly
            or Path(allocation['native_ac_operation']).resolve()!=ac
            or Path(allocation['native_lineage']['AC_operation']).resolve()!=ac):
        raise ValueError('Original GPU allocation, exact inputs or frozen native lineage differs')
    gpu.validate_plan(binding,allocation['plan'])
    if allocation['plan']['analysis_only']:
        raise ValueError('Symbolic output is not a completed original field solve')
    envelope=_json(root/'remote/envelope-result.json',checkpoint)
    gpu.exact(envelope,status='native_process_completed',failure=None,native_process_dispatched=True,
        native_process_completed=True,native_process_returncode=0,analysis_only=False,physical_qualification=False)
    gpu.exact(envelope['cleanup'],reaped=True,returncode=0)
    cleanup=_json(root/'cleanup.json',checkpoint)
    gpu.validate_cleanup(cleanup)
    download=_json(root/'download.json',checkpoint);gpu.exact(download,complete=True)
    roster=gpu.raw_artifact_roster(root/'remote/native',binding)
    transfers=download.get('transfers');seen=set();total=0
    if not isinstance(transfers,list) or not 1<=len(transfers)<=2048:
        raise ValueError('Complete bounded original download inventory required')
    for row in transfers:
        if not isinstance(row,dict) or set(row)!={'path','bytes'} or type(row['path']) is not str:
            raise ValueError('Exact original download row required')
        name=PurePosixPath(row['path'])
        if name.is_absolute() or '..' in name.parts or '\\' in row['path'] or ':' in row['path'] or row['path'] in seen:
            raise ValueError('Confined distinct original download paths required')
        gpu.integer(row['bytes'],'download bytes',1);checkpoint()
        gpu.regular(root/'remote'/Path(*name.parts),expected=row['bytes'])
        seen.add(row['path']);total+=row['bytes']
    required={'allocation.json','envelope-result.json','native/events.yaml','native/response.bin'}
    required.update('native/'+r['name'] for r in roster['raw_files'])
    required.update('native/states/column-1-'+str(i)+'.yaml' for i in range(17))
    if not required<=seen or download.get('download_bytes')!=total:
        raise ValueError('Every original field artifact must occur in the complete download receipt')


def load_fields(numerical_operations, current_operations, *, ac_operation,
                root_scene, root_descriptor, checkpoint, pdk_root=None):
    """Read only exact direct samples; a measured current never replaces its RHS."""
    if (not isinstance(numerical_operations, (list, tuple)) or not 1 <= len(numerical_operations) <= 5
            or not isinstance(current_operations, (list, tuple))):
        raise ValueError('One to five direct numerical operations and explicit current list required')
    ac = Path(ac_operation).resolve(strict=True)
    observed = {}
    for path in current_operations:
        root, allocation, stage = _closed(path, 'current', checkpoint)
        number = allocation['frequency_hz']
        if number in observed:
            raise ValueError('Duplicate current frequency')
        record = _json(root/'outputs/current-result.json', checkpoint)
        gpu.exact(record,candidate_id=allocation['candidate_id'],conditional_member=allocation['member'],frequency_hz=number)
        gpu.exact(record,complete_source_columns=17,native_fields_consumed=True,impressed_current_fitted_or_substituted=False)
        _coherence(record['original_state_coherence'])
        errors = _errors(record.get('each_source_relative_current_error'), 'current')
        coherence = record.get('observed_current_coherence_relative')
        if (type(coherence) not in (int, float) or not np.isfinite(coherence) or not 0 <= coherence <= 1e-10
                or record.get('both_state_parts_consumed') is not True
                or record.get('within_one_percent_current_gate') is not bool(np.all(errors <= .01))
                or record.get('actual_coherent_current_within_1e10') is not bool(coherence <= 1e-10)
                or record.get('strict_current_gate_passed') is not bool(np.all(errors <= .01) and coherence <= 1e-10)):
            raise ValueError('Complete actual current diagnostics required')
        if stage['result'] != record:
            raise ValueError('Current producer result differs from retained observation')
        observed[number] = dict(root=root, allocation=allocation, errors=errors, record=record)
    rows = []
    expected_current = np.column_stack((np.eye(16, dtype=complex), coherent_weights(profile=S1_PROFILE)))
    identities = set(); band_discretization = None; band_native_dimensions = None
    for path in numerical_operations:
        root, allocation, stage = _closed(path, 'numerical', checkpoint)
        if root in identities:
            raise ValueError('Repeated numerical operation')
        identities.add(root)
        number = allocation['frequency_hz']
        if (number not in FREQUENCIES or allocation['candidate_id'] != root_scene['candidate_id']
                or allocation['member'] != root_descriptor['member']
                or Path(allocation['expected_ac_operation']).resolve() != ac):
            raise ValueError('Exact geometry, descriptor, frozen AC and direct frequency required')
        assembly = Path(allocation['assembly_operation']).resolve()
        discretization = discretization_binding(assembly,checkpoint)
        gpu.exact(_json(assembly/'outputs/assembly-metadata.json',checkpoint),frequency_hz=number)
        if band_discretization is not None and discretization != band_discretization:
            raise ValueError('Every band sample must use the same original base assembly and discretization')
        band_discretization = discretization
        assembly_allocation = _json(assembly/'allocation.json', checkpoint)
        mesh = assembly/'inputs/mesh' if assembly_allocation['mode'] == 'assembly' else Path(assembly_allocation['mesh_directory'])
        packet = _json(mesh/'inputs/prepared-cad.json', checkpoint)
        if packet['scene'] != root_scene or packet['descriptor'] != root_descriptor:
            raise ValueError('Field producer belongs to another original geometry or descriptor')
        if pdk_root is not None and Path(packet['pdk_root']).resolve() != Path(pdk_root).resolve():
            raise ValueError('Original physical PDK root differs from composition')
        summary = _json(root/'outputs/numerical-summary.json', checkpoint)
        gpu.exact(summary, candidate_id=root_scene['candidate_id'], conditional_member=root_descriptor['member'],
                  frequency_hz=number, all17_sources_consumed=True, numerical_equation_gates_passed=True,
                  passive_numerical_gate_passed=True, physical_qualification=False)
        gpu.exact(summary,complete_matrix_power_integrals_consumed=True,power_field_integral_crosscheck_verified=False)
        if summary['source_ids'] != list(S1_SOURCE_IDS) or stage['result'] != summary:
            raise ValueError('Exact retained all-source numerical result required')
        equations = _json(root/'outputs/original-SI-equations.json', checkpoint)
        gpu.exact(equations, numerical_equation_gates_passed=True)
        coherence = _coherence(equations['original_state_coherence'])
        if (summary['original_state_coherence'] != coherence
                or _json(root/'outputs/original-state-coherence.json', checkpoint) != coherence):
            raise ValueError('Complete independent state coherence records differ')
        residual = _errors(equations.get('each_original_global_relative17'), 'original SI', 1e-10)
        _errors(equations.get('each_electric_relative17'), 'electric', 1e-10)
        _errors(equations.get('each_original_C_projection_relative17'), 'original C', 1e-10)
        lower = equations['lower']
        _errors(lower.get('each_lower_global_relative'), 'lower global', 1e-10)
        _errors(lower.get('each_maximum_cell_relative'), 'every physical cell', 1e-10)
        gpu.exact(lower, within_retained_1e10_residual_limit=True)
        binding = _json(root/'outputs/input-binding.json', checkpoint)
        native = _json(root/'owned-native-lineage.json', checkpoint)
        gpu.exact(native, owned_factor_and_download_receipts_verified=True)
        if (Path(native['native_operation']).resolve() != Path(allocation['native_operation']).resolve()
                or Path(native['assembly_operation']).resolve() != assembly
                or Path(native['native_ac_operation']).resolve() != ac
                or binding['candidate_binding'] != native['native_binding']
                or Path(binding['assembly_directory']).resolve() != assembly/'outputs'
                or Path(binding['native_directory']).resolve() != Path(native['native_directory']).resolve()):
            raise ValueError('Exact original field/native/frozen-AC lineage required')
        gpu.exact(native['native_binding'],candidate_id=root_scene['candidate_id'],conditional_member=root_descriptor['member'],frequency_hz=number)
        dims = discretization['dimensions']
        gpu.exact(native['native_binding'],n=dims['augmented_unknowns'],electric=dims['electric_after_caps'],
            auxiliary=dims['auxiliary'],cells=dims['tetrahedra'],source_columns=dims['source_columns'],
            cell_degree_counts={'3':dims['tetrahedra']-dims['marked_cells'],'12':dims['marked_cells']})
        dimensions = {k:v for k,v in native['native_binding'].items() if k not in ('frequency_hz','auxiliary_exponent')}
        if band_native_dimensions is not None and dimensions != band_native_dimensions:
            raise ValueError('Band sample native dimensions, sparsity or complete cell degree roster differ')
        band_native_dimensions = dimensions
        gpu.exact(lower,all_cells_consumed=native['native_binding']['cells'],
                  degree_aware_auxiliary_row_count=native['native_binding']['auxiliary'])
        if summary['candidate_binding']!=native['native_binding']:
            raise ValueError('Original numerical summary/native binding differs')
        _native_closure(allocation['native_operation'],binding=native['native_binding'],assembly=assembly,ac=ac,checkpoint=checkpoint)
        arrays = _npz(root/'outputs/conditional16port-original-SI-response.npz', byte_limit=2**20,
                      max_members=4, checkpoint=checkpoint)
        if (set(arrays) != {'voltage_all17','Z16','current_all17','frequency_hz'}
                or arrays['voltage_all17'].shape != (16,17)
                or not np.isfinite(arrays['voltage_all17']).all()
                or not np.array_equal(arrays['Z16'], arrays['voltage_all17'][:,:16])
                or not np.array_equal(arrays['current_all17'], expected_current)
                or not np.array_equal(arrays['frequency_hz'], [number])):
            raise ValueError('Exact original response and prescribed source-current columns required')
        power = _errors(summary['matrix_power_complex_relative17'], 'matrix power')
        current = observed.get(number)
        if current is not None:
            prior = current['allocation']
            if (Path(prior['numerical_operation']).resolve() != root
                    or any(prior[k] != allocation[k] for k in ('candidate_id','member','frequency_hz',
                        'assembly_operation','native_operation','expected_ac_operation'))):
                raise ValueError('Observed current does not belong to these same original fields')
        rows.append(dict(frequency_hz=number, voltage=arrays['voltage_all17'], current=expected_current,
                         residual=residual, power=power, observed=current, numerical_operation=str(root),
                         discretization=discretization, native_discretization=dimensions))
    rows.sort(key=lambda r:r['frequency_hz'])
    frequencies = [r['frequency_hz'] for r in rows]
    if len(set(frequencies)) != len(rows) or not set(observed).issubset(frequencies):
        raise ValueError('Unique directly solved frequencies and matching current observations required')
    return rows


def passive_for_trial(root_scene, root_descriptor, lineage, rows, *, pdk_root):
    """Only a validated bias identity changes; Maxwell geometry stays explicit."""
    trial = lineage['trial']; descriptor = lineage['descriptor']
    routing60.validate_routing_bias_source(trial, pdk_root=pdk_root)
    if (lineage['candidate_id'] != root_scene['candidate_id']
            or trial['bias_trial']['geometry_candidate_id'] != root_scene['candidate_id']
            or any(trial[k] != root_scene[k] for k in ('layout','partition','numerical_geometry','domain','technology'))
            or any(descriptor[k] != root_descriptor[k] for k in ('unique_caps','ports','external_conductors',
                                                               'numerical_electrodes','source_incidence'))):
        raise ValueError('Canonical bias trial must preserve the exact Maxwell geometry and contacts')
    return dict(binding=coupling60.conditional_binding(trial, descriptor, pdk_root=pdk_root), source_profile=S1_PROFILE,
        port_ids=list(S1_SOURCE_IDS), convention=CONVENTION, current_direction='into_passive',
        frequencies_hz=np.asarray([r['frequency_hz'] for r in rows]),
        voltage_basis_rms_V=np.stack([r['voltage'] for r in rows]),
        current_basis_into_rms_A=np.stack([r['current'] for r in rows]),
        original_equation_residual=np.stack([r['residual'] for r in rows]),
        source_current_relative_error=np.stack([r['observed']['errors'] for r in rows])
            if all(r['observed'] is not None for r in rows) else None,
        power_balance_relative_error=np.stack([r['power'] for r in rows]),
        power_evidence_scope=POWER_SCOPE,power_field_integral_crosscheck_verified=False)


def complex_export_arrays(result):
    arrays = dict(frequencies_hz=result['frequencies_hz'], S=result['S'],
                  node_voltage_basis_rms_V=result['composed']['node_voltage_basis_rms_V'])
    terminals = 0
    for device, observation in result['native_terminal_observations'].items():
        count = len(observation['terminal_order']); terminals += count
        for key in ('voltage_relative_rms_V','current_into_rms_A','original_current_into_rms_A','relative_residual'):
            value = observation[key]
            shape = (len(result['frequencies_hz']),2) if key == 'relative_residual' else (len(result['frequencies_hz']),count,2)
            if np.asarray(value).shape != shape:
                raise ValueError('Every original native terminal and both excitations required')
            arrays['native_'+device+'_'+key] = value
    if terminals != 18:
        raise ValueError('All eighteen original compact terminals required')
    for block, observations in result['composed']['interfaces'].items():
        for key, value in observations.items():
            arrays['interface_'+block+'_'+key] = value
    return arrays


def touchstone_text(frequencies, scattering):
    """Exact decimal round trip at each directly solved 50-ohm sample."""
    f = np.asarray(frequencies); s = np.asarray(scattering)
    if (f.ndim != 1 or not 1 <= len(f) <= 5 or not set(f).issubset(FREQUENCIES)
            or np.any(np.diff(f) <= 0) or s.shape != (len(f),2,2) or not np.isfinite(s).all()):
        raise ValueError('Ordered direct band samples and finite two-port required')
    order = ((0,0),(1,0),(0,1),(1,1))
    lines = ['! Conditional amplifier; physical qualification=false; eligible=false',
             '! Port1=RF_IN Port2=RF_OUT; exact direct samples; no interpolation', '# GHz S RI R 50']
    for number, matrix in zip(f,s):
        values = [number/1e9]+[part for i,j in order for part in (matrix[i,j].real,matrix[i,j].imag)]
        lines.append(' '.join(format(float(v),'.17g') for v in values))
    restored = np.array([[float(x) for x in line.split()] for line in lines[3:]])
    matrix = np.empty_like(s)
    for index,(i,j) in enumerate(order):
        matrix[:,i,j] = restored[:,1+2*index]+1j*restored[:,2+2*index]
    if not np.array_equal(restored[:,0]*1e9,f) or not np.array_equal(matrix,s):
        raise ValueError('Touchstone export changed original complex source coefficients')
    return '\n'.join(lines)+'\n'


def compose_candidate(*, root_scene, root_descriptor, ac_operation, numerical_operations,
                      current_operations, checkpoint, memory_budget_bytes, pdk_root):
    """Replay complete raw native lineage before forming any amplifier result."""
    if not callable(checkpoint):
        raise ValueError('Owned finite composition checkpoint required')
    lineage = read_completed_lineage(ac_operation, expected_scene=root_scene,
        expected_descriptor=root_descriptor, memory_budget_bytes=memory_budget_bytes, checkpoint=checkpoint)
    rows = load_fields(numerical_operations, current_operations, ac_operation=ac_operation,
        root_scene=root_scene, root_descriptor=root_descriptor, checkpoint=checkpoint, pdk_root=pdk_root)
    passive = passive_for_trial(root_scene, root_descriptor, lineage, rows, pdk_root=pdk_root)
    checkpoint()
    specification = frozen_specification(created_at=datetime.now(timezone.utc).isoformat(timespec='milliseconds'))
    selected = coupling60.select_native_samples(lineage['networks'], passive['frequencies_hz'])
    bracket = coupling60.evaluate_conditional_bracket(lineage['trial'], specification, lineage['descriptor'],
        passive, selected, lineage['reduction'], lineage['source_dc'], gate_policy='record', pdk_root=pdk_root)
    checkpoint()
    observations = [dict(frequency_hz=r['frequency_hz'], numerical_operation=r['numerical_operation'],
        current_operation=None if r['observed'] is None else str(r['observed']['root']),
        source_current_relative_error=None if r['observed'] is None else r['observed']['errors'].tolist(),
        matrix_power_complex_relative=r['power'].tolist(), direct_sample=True,
        power_evidence_scope=POWER_SCOPE,power_field_integral_crosscheck_verified=False,
        qualifies_RF60_PASSIVE_POWER=False,discretization=r['discretization'],
        independent_original_SI_residual_max=float(r['residual'].max())) for r in rows]
    return dict(schema=SCHEMA, geometry_candidate_id=root_scene['candidate_id'], trial_id=lineage['trial_id'],
        AC_operation=str(Path(ac_operation).resolve()), DC_operation=lineage['DC_operation'],
        pdk_root=str(Path(pdk_root).resolve()),
        independent_native_readback_passed=True, observations=observations, bracket=bracket,
        base_discretization=rows[0]['discretization'],native_discretization=rows[0]['native_discretization'],
        power_evidence_scope=POWER_SCOPE,power_field_integral_crosscheck_verified=False,qualifies_RF60_PASSIVE_POWER=False,
        local_voltage_gauges={m:r['local_voltage_gauges'] for m,r in bracket['members'].items()},
        original_source_voltage_gauges=bracket['members']['B']['original_source_voltage_gauges'],
        gauge_scope=bracket['members']['B']['gauge_scope'],
        all_five_band_samples_present=tuple(passive['frequencies_hz']) == FREQUENCIES,
        native_runs=0, interpolation=False, physical_qualification=False, eligible=False)


def retain_composition(result, output_directory, *, checkpoint, admit,
                       output_budget_bytes=32*2**20):
    """Create exact two-port and complete original-terminal exports, then reread."""
    if (result.get('schema') != SCHEMA or result.get('physical_qualification') is not False
            or result.get('eligible') is not False or result.get('native_runs') != 0
            or type(output_budget_bytes) is not int or not 0 < output_budget_bytes <= 64*2**20
            or not callable(checkpoint) or not callable(admit)):
        raise ValueError('Bounded conditional composition export required')
    root = Path(output_directory); root.mkdir(parents=True, exist_ok=False)
    written = 0
    def put(name, data):
        nonlocal written
        checkpoint()
        if written+len(data) > output_budget_bytes:
            raise MemoryError('Complete composition output reservation exceeded')
        admit(len(data))
        with (root/name).open('xb') as stream:
            stream.write(data)
        if (root/name).read_bytes() != data:
            raise ValueError('Original composition export bytes differ on reread')
        written += len(data)
    def encode(value):
        if isinstance(value, np.ndarray):return value.tolist()
        if isinstance(value, np.generic):return value.item()
        raise TypeError(type(value).__name__)
    def emit(name, value):
        put(name, json.dumps(value, indent=2, allow_nan=False, default=encode).encode('utf8'))
    bracket = result['bracket']
    if set(bracket['members']) != {'A','B','C'}:
        raise ValueError('Complete declared substrate convention bracket required')
    for member, item in bracket['members'].items():
        checkpoint()
        if item['specification']['reference_ohm'] != [50.,50.]:
            raise ValueError('Exact external 50-ohm references required')
        arrays = complex_export_arrays(item)
        if sum(v.nbytes for v in arrays.values()) > 4*2**20:
            raise MemoryError('Bounded complete original terminal export required')
        buffer = io.BytesIO(); np.savez(buffer, **arrays)
        name = 'member-'+member+'-complex-arrays.npz'
        put(name, buffer.getvalue())
        reread = _npz(root/name, byte_limit=5*2**20, max_members=128, checkpoint=checkpoint)
        if reread.keys() != arrays.keys() or any(not np.array_equal(reread[k],v) for k,v in arrays.items()):
            raise ValueError('Complete complex native/interface arrays changed on reread')
        put('member-'+member+'.s2p', touchstone_text(item['frequencies_hz'], item['S']).encode('ascii'))
        fields = ('frequency_Hz','transducer_gain_dB','s11_dB','s22_dB','s11_magnitude','s22_magnitude',
                  'mu','mu_prime','K','delta_magnitude','stability_defined','dc_power_W','physical_qualification','eligible')
        text = io.StringIO(newline=''); writer = csv.DictWriter(text, fieldnames=fields); writer.writeheader()
        for row in item['sampled_metrics']['frequencies']:
            record = {k:row[k] for k in fields if k in row}
            record.update(dc_power_W=item['dc_power_W'], physical_qualification=False, eligible=False)
            writer.writerow({k:('' if v is None else str(v).lower() if isinstance(v,bool)
                else format(v,'.17g') if isinstance(v,(float,np.floating)) else v) for k,v in record.items()})
        put('member-'+member+'-metrics.csv', text.getvalue().encode('utf8'))
        emit('member-'+member+'.json', dict(status=item['status'], gate_policy=item['gate_policy'],
            sampled_metrics=item['sampled_metrics'], metrics=item['metrics'], metrics_status=item['metrics_status'],
            qualification_diagnostics=item['qualification_diagnostics'], substrate_mapping=item['substrate_mapping'],
            missing_optimization_frequencies_hz=item['missing_optimization_frequencies_hz'],
            passive_sigma_max=item['passive_sigma_max'], node_order=item['composed']['node_order'],
            local_voltage_gauges=item['local_voltage_gauges'],
            original_source_voltage_gauges=item['original_source_voltage_gauges'],gauge_scope=item['gauge_scope'],
            power_evidence_scope=item['power_evidence_scope'],power_field_integral_crosscheck_verified=False,
            qualifies_RF60_PASSIVE_POWER=False,
            native_terminal_orders={k:v['terminal_order'] for k,v in item['native_terminal_observations'].items()},
            native_terminal_equation_max=max(v['relative_residual'].max() for v in item['native_terminal_observations'].values()),
            complete_original_terminal_count=18, complex_arrays=name, physical_qualification=False, eligible=False))
    emit('bracket.json', {k:v for k,v in bracket.items() if k != 'members'})
    summary = {k:v for k,v in result.items() if k != 'bracket'}
    summary.update(status='conditional_amplifier_composition_complete', members=['A','B','C'],
        exact_export_reread=True, complete_original_terminal_count=18,
        pending_qualification=['Spatial field/current convergence', 'Field-integral power at a converged level', 'Physical terminal/substrate calibration',
            'Independent same-layout full-wave comparison', 'Broadband stability coverage', 'Installed-runtime reproduction'])
    emit('composition-result.json', summary)
    return summary
