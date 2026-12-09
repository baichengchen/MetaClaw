"""Closed-producer and loss-preserving composition controls; no native runs."""
from copy import deepcopy
import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from metaclaw_solvers.rfic_inverse import candidate_composition60 as c
from metaclaw_solvers.rfic_inverse.tests.test_candidate_gpu_contract60 import binding as tiny_binding


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding='utf8')


def coherence():
    return dict(electric_relative=1e-14, auxiliary_relative=2e-14, mixed_relative=2e-14,
        original_state_coherence_passed=True, relative_limit=1e-10,
        both_original_state_parts_consumed=True, actual_column=16, independent_basis_columns=16)


def assembly_metadata(binding):
    summary=dict(candidate_id=binding['candidate_id'],conditional_member=binding['conditional_member'],
        frequency_hz=binding['frequency_hz'],enrichment='source_cap_complete_stars_v1',
        nodes=5,tetrahedra=binding['cells'],regions=2,conductor_cells=1,required_complete_cells=1,
        marked_cells=binding['cell_degree_counts']['12'],electric_before_caps=binding['electric'],
        electric_after_caps=binding['electric'],auxiliary=binding['auxiliary'],mixed_after_caps=binding['n']-17,
        augmented_unknowns=binding['n'],source_columns=17,exterior_triangles=4)
    return dict(bound=dict(candidate_id=binding['candidate_id'],frequency_hz=binding['frequency_hz']),
        candidate_summary=summary,plan={'electric_size':binding['electric']},matrix_shapes={'original_A':[binding['n']-17]*2},
        finite_face_array_map={'source':'manufactured'},geometry_array_names=['tetrahedra'],coefficient_array_names=['epsilon'],
        source_definitions=list(c.S1_SOURCE_IDS),numerical_source_profile=c.S1_PROFILE,frequency_hz=binding['frequency_hz'],
        native_execution=False,native_factorization=False,physical_qualification=False)


@pytest.fixture
def records(tmp_path):
    binding=tiny_binding()
    scene={'candidate_id':binding['candidate_id']}; descriptor={'member':binding['conditional_member']}
    assembly=tmp_path/'assembly'; ac=tmp_path/'ac'; ac.mkdir()
    num=tmp_path/'numerical'; cur=tmp_path/'current'; native=tmp_path/'gpu'
    save(assembly/'allocation.json',dict(mode='assembly',enrichment='source_cap_complete_stars_v1',mesh_directory=str(assembly/'inputs/mesh')))
    save(assembly/'completion.json',dict(mode='assembly',status='assembly_completed_clean',dispatched=True,returncode=0,
        failure=None,cleanup=dict(all_owned_processes_gone=True,remaining_owned_pids=[],cleanup_errors=[])))
    save(assembly/'outputs/assembly-metadata.json',assembly_metadata(binding))
    save(assembly/'inputs/mesh/inputs/prepared-cad.json',dict(scene=scene,descriptor=descriptor))
    base=dict(candidate_id=scene['candidate_id'],member=descriptor['member'],frequency_hz=60e9,
        assembly_operation=str(assembly),native_operation=str(native),expected_ac_operation=str(ac))
    original=dict(candidate_id=scene['candidate_id'],conditional_member=descriptor['member'],frequency_hz=60e9,
        source_ids=list(c.S1_SOURCE_IDS),all17_sources_consumed=True,numerical_equation_gates_passed=True,
        candidate_binding=binding,
        passive_numerical_gate_passed=True,physical_qualification=False,
        original_state_coherence=coherence(),matrix_power_complex_relative17=[1e-14]*17,
        complete_matrix_power_integrals_consumed=True,power_field_integral_crosscheck_verified=False)
    current=dict(candidate_id=scene['candidate_id'],conditional_member=descriptor['member'],frequency_hz=60e9,
        complete_source_columns=17,native_fields_consumed=True,impressed_current_fitted_or_substituted=False,
        original_state_coherence=coherence(),each_source_relative_current_error=[.2]*17,
        observed_current_coherence_relative=1e-14,both_state_parts_consumed=True,
        within_one_percent_current_gate=False,actual_coherent_current_within_1e10=True,strict_current_gate_passed=False)
    for root,mode,result in ((num,'numerical',original),(cur,'current',current)):
        allocation=dict(base,mode=mode)
        if mode=='current':allocation['numerical_operation']=str(num)
        save(root/'allocation.json',allocation)
        save(root/'completion.json',dict(mode=mode,status=mode+'_completed_clean',dispatched=True,returncode=0,
            failure=None,physical_qualification=False,cleanup=dict(all_owned_processes_gone=True,remaining_owned_pids=[])))
        save(root/'stage-result.json',dict(status=mode+'_completed',mode=mode,native_calls=0,gpu_calls=0,
            original_input_read_leases=True,physical_qualification=False,candidate_id=scene['candidate_id'],
            source_member=descriptor['member'],frequency_hz=60e9,result=result))
        save(root/('outputs/numerical-summary.json' if mode=='numerical' else 'outputs/current-result.json'),result)
    save(num/'outputs/original-SI-equations.json',dict(numerical_equation_gates_passed=True,
        original_state_coherence=coherence(),each_original_global_relative17=[1e-14]*17,
        each_electric_relative17=[1e-14]*17,each_original_C_projection_relative17=[1e-14]*17,
        lower=dict(each_lower_global_relative=[1e-14]*17,each_maximum_cell_relative=[1e-14]*17,
            all_cells_consumed=binding['cells'],degree_aware_auxiliary_row_count=binding['auxiliary'],
            within_retained_1e10_residual_limit=True)))
    save(num/'outputs/original-state-coherence.json',coherence())
    save(num/'outputs/input-binding.json',dict(candidate_binding=binding,
        assembly_directory=str(assembly/'outputs'),native_directory=str(native/'remote/native')))
    save(num/'owned-native-lineage.json',dict(owned_factor_and_download_receipts_verified=True,
        native_operation=str(native),assembly_operation=str(assembly),native_ac_operation=str(ac),
        native_binding=binding,native_directory=str(native/'remote/native')))
    allocation=dict(schema='metahz.rfic60-candidate-gpu-allocation/1',execute=True,
        native_lineage_readback_passed=True,physical_qualification=False,inputs=binding,
        assembly_operation=str(assembly),native_ac_operation=str(ac),native_lineage=dict(AC_operation=str(ac)),
        plan=c.gpu.resource_plan(binding,analysis_only=False))
    save(native/'allocation.json',allocation);save(native/'remote/allocation.json',allocation)
    save(native/'completion.json',dict(status='native_process_completed_download_complete',failure=None,analysis_only=False,
        dispatch_attempted=True,native_process_completed=True,download_complete=True,
        all_owned_processes_gone=True,physical_qualification=False))
    save(native/'remote/envelope-result.json',dict(status='native_process_completed',failure=None,
        native_process_dispatched=True,native_process_completed=True,native_process_returncode=0,
        analysis_only=False,physical_qualification=False,cleanup=dict(reaped=True,returncode=0)))
    save(native/'cleanup.json',dict(all_owned_processes_gone=True,remote_returncode=0,
        after=dict(all_owned_processes_gone=True,supervisor_alive=False,live_children=[])))
    states=native/'remote/native/states';states.mkdir(parents=True)
    for column in range(17):
        prefix='column-1-'+str(column)
        for suffix in ('.state-high.bin','.state-low.bin','.rhs.bin'):
            (states/(prefix+suffix)).write_bytes(bytes(binding['vector_bytes']))
        (states/(prefix+'.yaml')).write_text('manufactured: true\n')
    (states.parent/'events.yaml').write_text('manufactured: true\n')
    (states.parent/'response.bin').write_bytes(bytes(binding['response_bytes']))
    transfers=[dict(path=p.relative_to(native/'remote').as_posix(),bytes=p.stat().st_size)
               for p in (native/'remote').rglob('*') if p.is_file()]
    save(native/'download.json',dict(complete=True,transfers=transfers,download_bytes=sum(r['bytes'] for r in transfers)))
    currents=np.column_stack((np.eye(16,dtype=complex),c.coherent_weights(profile=c.S1_PROFILE)))
    voltage=currents*50
    np.savez(num/'outputs/conditional16port-original-SI-response.npz',voltage_all17=voltage,
        Z16=voltage[:,:16],current_all17=currents,frequency_hz=np.array([60e9]))
    return dict(numerical_operations=[num],current_operations=[cur],ac_operation=ac,
                root_scene=scene,root_descriptor=descriptor,checkpoint=lambda:None)


def test_failed_measured_current_is_retained_without_replacing_impressed_rhs(records):
    rows=c.load_fields(**records)
    assert rows[0]['observed']['errors'].tolist()==[.2]*17
    assert rows[0]['observed']['record']['strict_current_gate_passed'] is False
    assert np.array_equal(rows[0]['current'][:,:16],np.eye(16))


def test_missing_current_is_explicit_and_duplicate_frequency_is_refused(records):
    records['current_operations']=[]
    assert c.load_fields(**records)[0]['observed'] is None
    records['numerical_operations']*=2
    with pytest.raises(ValueError,match='Repeated'):c.load_fields(**records)


@pytest.mark.parametrize('file,path,value',[
    ('completion.json',('cleanup','all_owned_processes_gone'),False),
    ('allocation.json',('expected_ac_operation',),'different-AC'),
    ('outputs/original-SI-equations.json',('each_electric_relative17',),[2e-10]*17),
    ('outputs/original-SI-equations.json',('lower','each_maximum_cell_relative'),[2e-10]*17),
    ('outputs/original-SI-equations.json',('lower','all_cells_consumed'),1),
    ('outputs/original-SI-equations.json',('original_state_coherence','electric_relative'),2e-10),
    ('outputs/original-SI-equations.json',('original_state_coherence','auxiliary_relative'),2e-10),
    ('owned-native-lineage.json',('native_operation',),'different-native'),
])
def test_failed_gate_or_mixed_lineage_cannot_compose(records,file,path,value):
    filename=records['numerical_operations'][0]/file
    packet=json.loads(filename.read_text());target=packet
    for key in path[:-1]:target=target[key]
    target[path[-1]]=value;save(filename,packet)
    with pytest.raises(ValueError):c.load_fields(**records)


def test_observed_current_cannot_be_exported_as_the_prescribed_source(records):
    path=records['numerical_operations'][0]/'outputs/conditional16port-original-SI-response.npz'
    with np.load(path) as stored:arrays={key:stored[key] for key in stored.files}
    arrays['current_all17']*=.8
    np.savez(path,**arrays)
    with pytest.raises(ValueError,match='prescribed'):c.load_fields(**records)


def test_current_must_reference_the_same_numerical_fields(records):
    path=records['current_operations'][0]/'allocation.json'
    value=json.loads(path.read_text());value['numerical_operation']='other-fields';save(path,value)
    with pytest.raises(ValueError,match='same original fields'):c.load_fields(**records)


@pytest.mark.parametrize('file,path,value',[
    ('completion.json',('all_owned_processes_gone',),False),
    ('cleanup.json',('after','live_children'),[123]),
    ('cleanup.json',('after','supervisor_alive'),True),
    ('cleanup.json',('after','all_owned_processes_gone'),False),
    ('cleanup.json',('remote_returncode',),1),
    ('cleanup.json',('error',),'transport closed after earlier true flag'),
    ('cleanup.json',('status',),'cleanup-unverified'),
    ('cleanup.json',('after','error'),'owned observation incomplete'),
    ('remote/envelope-result.json',('native_process_returncode',),7),
    ('download.json',('download_bytes',),1),
    ('remote/allocation.json',('inputs','frequency_hz'),59e9),
])
def test_original_gpu_failure_cannot_be_hidden_by_passing_numerical_receipt(records,file,path,value):
    allocation=json.loads((records['numerical_operations'][0]/'allocation.json').read_text())
    from pathlib import Path
    targetfile=Path(allocation['native_operation'])/file
    packet=json.loads(targetfile.read_text());target=packet
    for key in path[:-1]:target=target[key]
    target[path[-1]]=value;save(targetfile,packet)
    with pytest.raises(ValueError):c.load_fields(**records)


def test_direct_touchstone_round_trip_keeps_asymmetric_port_order():
    frequencies=np.array([58e9,60e9,62e9])
    scattering=np.arange(12).reshape(3,2,2)*(1+2j)/123
    text=c.touchstone_text(frequencies,scattering)
    data=np.array([[float(x) for x in line.split()] for line in text.splitlines() if line[0] not in '!#'])
    assert np.array_equal(data[:,3]+1j*data[:,4],scattering[:,1,0])
    assert np.array_equal(data[:,5]+1j*data[:,6],scattering[:,0,1])
    with pytest.raises(ValueError):c.touchstone_text([60e9,60e9],scattering[:2])
    with pytest.raises(ValueError):c.touchstone_text([60.5e9],scattering[:1])


def test_all_original_native_terminal_columns_are_exported():
    observations={}
    for name,count in [('Q1',4),('CIN',3),('CBYP',3),('COUT',3),('RSTAB',3),('TAP',2)]:
        observations[name]=dict(terminal_order=list(range(count)),relative_residual=np.zeros((1,2)),
            **{key:np.ones((1,count,2),complex) for key in
               ('voltage_relative_rms_V','current_into_rms_A','original_current_into_rms_A')})
    result=dict(frequencies_hz=np.array([60e9]),S=np.zeros((1,2,2),complex),
        composed=dict(node_voltage_basis_rms_V=np.zeros((1,26,2)),interfaces={}),native_terminal_observations=observations)
    arrays=c.complex_export_arrays(result)
    assert arrays['native_Q1_original_current_into_rms_A'].shape==(1,4,2)
    changed=deepcopy(result);changed['native_terminal_observations'].pop('TAP')
    with pytest.raises(ValueError,match='eighteen'):c.complex_export_arrays(changed)


def second_frequency(records, tmp_path):
    """Two independently closed control rows with one real common base identity."""
    first=Path(json.loads((records['numerical_operations'][0]/'allocation.json').read_text())['assembly_operation'])
    root=tmp_path/'second';root.mkdir()
    other=globals()['records'].__wrapped__(root)
    old_ac=str(other['ac_operation'])
    def rewrite(value,key=None):
        if isinstance(value,dict):return {k:rewrite(v,k) for k,v in value.items()}
        if isinstance(value,list):return [rewrite(v) for v in value]
        if key=='frequency_hz':return 59e9
        if value==old_ac:return str(records['ac_operation'])
        return value
    for path in root.rglob('*.json'):save(path,rewrite(json.loads(path.read_text())))
    assembly=root/'assembly'
    allocation=json.loads((assembly/'allocation.json').read_text())
    allocation.update(mode='frequency',frequency_hz=59e9,assembly_operation=str(first),mesh_directory=str(first/'inputs/mesh'))
    save(assembly/'allocation.json',allocation)
    end=json.loads((assembly/'completion.json').read_text());end.update(mode='frequency',status='frequency_completed_clean')
    save(assembly/'completion.json',end)
    metadata=json.loads((assembly/'outputs/assembly-metadata.json').read_text())
    metadata['candidate_summary'].update(nondispersive_reference_frequency_hz=60e9,exact_frequency_sample=True,
        interpolated=False,original_coefficients_reused_without_changes=True)
    save(assembly/'outputs/assembly-metadata.json',metadata)
    bank=root/'numerical/outputs/conditional16port-original-SI-response.npz'
    with np.load(bank) as data:arrays={k:data[k] for k in data.files}
    arrays['frequency_hz']=np.array([59e9]);np.savez(bank,**arrays)
    native=root/'gpu';transfers=[dict(path=p.relative_to(native/'remote').as_posix(),bytes=p.stat().st_size)
        for p in (native/'remote').rglob('*') if p.is_file()]
    save(native/'download.json',dict(complete=True,transfers=transfers,download_bytes=sum(r['bytes'] for r in transfers)))
    combined=dict(records,numerical_operations=records['numerical_operations']+other['numerical_operations'],current_operations=[])
    return combined,assembly,first


def test_common_base_allows_direct_frequency_change(records,tmp_path):
    combined,_,_=second_frequency(records,tmp_path)
    rows=c.load_fields(**combined)
    assert [r['frequency_hz'] for r in rows]==[59e9,60e9]
    assert rows[0]['discretization']==rows[1]['discretization']


@pytest.mark.parametrize('change',['base_identity','enrichment','plan','degree_roster','nnz'])
def test_same_cad_cannot_mix_base_assemblies_or_discretizations(records,tmp_path,change):
    combined,assembly,base=second_frequency(records,tmp_path)
    if change=='base_identity':
        replacement=tmp_path/'separate-identical-base';shutil.copytree(base,replacement)
        declaration=json.loads((assembly/'allocation.json').read_text());declaration['assembly_operation']=str(replacement)
        save(assembly/'allocation.json',declaration)
    elif change in ('enrichment','plan','degree_roster'):
        path=assembly/'outputs/assembly-metadata.json';value=json.loads(path.read_text())
        if change=='enrichment':value['candidate_summary']['enrichment']='another_enrichment'
        elif change=='plan':value['plan']['electric_size']+=1
        else:value['candidate_summary']['marked_cells']+=1
        save(path,value)
    else:
        # Keep all field-reader claims internally consistent; the band guard
        # must still refuse changed sparsity before trusting native closure.
        for name in ('outputs/input-binding.json','owned-native-lineage.json'):
            path=assembly.parent/'numerical'/name;value=json.loads(path.read_text())
            value['candidate_binding' if name.startswith('outputs') else 'native_binding']['nnz']+=1
            save(path,value)
    with pytest.raises(ValueError,match='base assembly|base discretization|sparsity'):
        c.load_fields(**combined)


def test_matrix_power_cannot_be_promoted_to_field_integral_by_export_input(records):
    root=records['numerical_operations'][0]
    summary=json.loads((root/'outputs/numerical-summary.json').read_text())
    summary['power_field_integral_crosscheck_verified']=True
    save(root/'outputs/numerical-summary.json',summary)
    stage=json.loads((root/'stage-result.json').read_text());stage['result']=summary;save(root/'stage-result.json',stage)
    with pytest.raises(ValueError):c.load_fields(**records)


def test_field_frequency_must_equal_the_actual_coefficient_producer(records):
    allocation=json.loads((records['numerical_operations'][0]/'allocation.json').read_text())
    path=Path(allocation['assembly_operation'])/'outputs/assembly-metadata.json'
    value=json.loads(path.read_text());value['frequency_hz']=59e9
    value['bound']['frequency_hz']=59e9;value['candidate_summary']['frequency_hz']=59e9
    save(path,value)
    with pytest.raises(ValueError,match='frequency_hz'):c.load_fields(**records)
