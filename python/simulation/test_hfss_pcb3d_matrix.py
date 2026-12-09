"""All-row PCB matrix consumer orchestration; no native/solver imports or calls."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import json
import pytest
from simulation.adapters.hfss_construction import pcb_line_3d_exports as exports,pcb_line_canonical as canonical
from simulation.adapters.hfss_construction import quantities

@pytest.fixture
def scratch():
    import tempfile
    with tempfile.TemporaryDirectory(prefix='pcb-matrix-',dir=Path(__file__).parents[2]/'tmp')as p:yield Path(p)

def drive(role):
    return dict(role=role,incident_wave_sqrt_w=[dict(re=1.,im=0.),dict(re=0.,im=0.)],port_powers_w=[1.,0.],port_phases_deg=[0.,0.])
def integrals():
    return dict(local_observation_gates_accepted=True,levels=[dict(count=n,voltage_rms_v=[dict(re=1.,im=0.)]*2,
        copper_quadrature_w=.3,substrate_quadrature_w=.3,radiated_power_w=.01)for n in [64,128,256,512]])
def matrix(accepted=True):
    levels=[dict(count=n,partitions=[dict(partition=p,reference=dict(terminal_loss_admittance_s=[dict(re=1.,im=0.)]*4))
        for p in ['copper','substrate','radiation','total']])for n in[64,128,256,512]]
    pairs=[dict(coarse_count=a,fine_count=b,partitions=[dict(partition=p,accepted=accepted)for p in ['copper','substrate','radiation','total']])
        for a,b in[(64,128),(128,256),(256,512)]]
    return dict(schema='metaclaw.pcb3d-full-matrix-refinement/2',accepted=accepted,basis_families=[
        dict(family=family,levels=deepcopy(levels),adjacent_full_matrix_refinements=deepcopy(pairs))
        for family in['measured_V_cd','expected_S_V_cd']])

def test_matrix_request_retains_every_role_basis_level_partition_and_scalar_source():
    roles=['P1_only','P2_only',*exports.COHERENT_ROLES]
    row=dict(frequency_hz=2e9,scattering=[],measurements={role:dict(drive=drive(role),integrals=integrals(),
        loss=dict(copper_loss_w=.3,substrate_loss_w=.3))for role in roles})
    request=exports.matrix_request(row,300.15)['input']
    assert request['temperature_k']==300.15 and [v['role']for v in request['actual_drives']]==exports.COHERENT_ROLES
    assert [v['count']for v in request['levels']]==[64,128,256,512]
    assert set(request['native_copper'])=={role+'_w'for role in exports.COHERENT_ROLES}
    bad=deepcopy(row);bad['measurements']['real_plus']['integrals']['levels'].pop()
    with pytest.raises(ValueError):exports.matrix_request(bad,300.15)
    bad=deepcopy(row);bad['measurements'].pop('imaginary_minus')
    with pytest.raises(ValueError):exports.matrix_request(bad,300.15)

def test_selected_basis_or_missing_partition_cannot_supply_compatible_matrix_rows():
    assert len(exports.matrix_reference_rows(matrix(),300.15))==4
    bad=matrix();bad['basis_families'].pop()
    with pytest.raises(ValueError):exports.matrix_reference_rows(bad,300.15)
    bad=matrix();bad['basis_families'][1]['adjacent_full_matrix_refinements'][2]['partitions'].pop()
    with pytest.raises(ValueError):exports.matrix_reference_rows(bad,300.15)

def test_control_and_model_consumers_recompute_all_raw_gates_and_use_fresh_operators():
    from simulation.adapters.hfss_construction.pcb_line_3d_compare import compare_sensitivity,compare_model
    roles=['P1_only','P2_only',*exports.COHERENT_ROLES];references=[]
    for a,e in exports.source.PAIRS:
        s=canonical.bind_v2(exports.source.case_id(a,e))
        references.append(dict(schema='metaclaw.pcb3d-complete-raw-reference/2',source=s['metadata']['pcb_line'],
            canonical_binding=s['metadata']['canonical_design'],strict_network_admission=dict(production_parser_passed=True),
            rows=[dict(frequency_hz=f,scattering=[],measurements={role:dict(drive=drive(role),integrals=integrals(),
                loss=dict(copper_loss_w=.3,substrate_loss_w=.3))for role in roles},
                field_loss_references=[dict(count=n,reference=dict(temperature_k=300.15,
                    psd_convention='classical-two-sided-per-Hz',total_loss_admittance_s=['stale']))for n in[64,128,256,512]])
                for f in exports.source.DIRECT_HZ]))
    calls=[]
    def invoke(op):
        calls.append(op)
        if op['action']=='matrix_refinement':return matrix()
        assert op['field_g']!=['stale'] and op['model_g']!=['stale']
        return dict(accepted=True)
    result=compare_sensitivity(references,invoke)
    assert result['accepted'] and len(calls)==210 and sum(v['action']=='matrix_refinement'for v in calls)==50
    calls.clear();model=dict(source_artifact='independent-unfitted-source',native_reference_fitted=False,
        rows=[dict(frequency_hz=f,hermitian_admittance_s=[])for f in exports.source.DIRECT_HZ])
    assert compare_model(references[0],model,invoke,validate_model_source=lambda v:deepcopy(v))['accepted']
    assert len(calls)==50 and sum(v['action']=='matrix_refinement'for v in calls)==10
    with pytest.raises(ValueError,match='recomputed'):
        compare_sensitivity(references,lambda op:matrix(False))
    with pytest.raises(ValueError,match='actual bound'):
        compare_model(references[0],model,lambda op:dict(accepted=True),validate_model_source=lambda v:v)

def test_failed_matrix_gate_is_applied_after_all_ten_rows_and_restoration(monkeypatch,scratch):
    source=canonical.bind_v2('a2_e8_mesh0');case=scratch/'case';project=case/'project'/'CanonicalDesign.aedt'
    project.parent.mkdir(parents=True);project.write_text('synthetic no-native project')
    output=case/'exports'/'reference';network=scratch/'synthetic.s2p';network.write_text('source-only stub')
    helper=scratch/'stub.exe';helper.write_bytes(b'not executable; subprocess mocked')
    calls=[];saved=[];restored=[]
    def child(argv,**kwargs):
        operation=json.loads(Path(argv[1]).read_text())['operation'];action=operation['action'];calls.append(action)
        if action=='roster':value=dict(points_m=[[0.,0.,0.]],samples=[],groups=[])
        elif action=='raw_network':value=dict(provenance=operation['provenance'],samples=[dict(frequency_hz=f,scattering=[],raw_admittance={})for f in exports.source.DIRECT_HZ])
        elif action=='initial_sources':value=dict(drives=[drive(v)for v in ['P1_only','P2_only','common','differential']])
        elif action=='plan':value=dict(design=dict(drives=[drive(v)for v in exports.COHERENT_ROLES]))
        elif action=='validate_channels':value=dict(format_validated=True)
        elif action=='loss_total':value=dict(material_w=[.1,.2,.3],copper_loss_w=.3,substrate_loss_w=.3,total_loss_w=.6)
        elif action=='integrate':value=integrals()
        elif action=='matrix_refinement':value=matrix(accepted=operation['input']['frequency_hz']!=1e8)
        else:raise AssertionError(action)
        Path(argv[2]).write_text(json.dumps(dict(schema='metaclaw.pcb3d-observation-result/2',physical_qualified=False,native_authority_verified=False,result=value)))
        return SimpleNamespace(returncode=0)
    def acquire(proxy,records,objects,drive,solution,frequency,points,folder,q):
        folder.mkdir();channel=folder/'raw.fld';channel.write_text('synthetic raw')
        return dict(channels=[dict(path=str(channel))],material_losses=[dict(raw_scalar='0.1W')]*3,source=dict(verified=True))
    monkeypatch.setattr(exports.subprocess,'run',child);monkeypatch.setattr(exports,'acquire_pattern',acquire)
    monkeypatch.setattr(exports,'restore',lambda app:restored.append(True)or dict(verified=True))
    app=SimpleNamespace(save_project=lambda:saved.append(True)or True)
    backend=SimpleNamespace(native_quantities=quantities,retained_bound_member=lambda *a:(helper,b''))
    database=dict(schema='metaclaw.pcb3d-saved-field-database/2',fresh_source_binding=dict(run_id='new',project_path=str(project.resolve())),
        frequencies_hz=list(exports.source.DIRECT_HZ),fields=[dict(frequency_hz=f)for f in exports.source.DIRECT_HZ])
    with pytest.raises(ValueError,match='gates failed'):
        exports.export_reference(app,source,dict(port_excitations=[],node_object_map={}),project,output,
            bound_runtime={},backend=backend,run_id='new',database=database,native_network_path=network)
    result=json.loads((output/'reference.json').read_text())
    assert len(result['rows'])==10 and calls.count('matrix_refinement')==10 and calls.count('integrate')==80
    assert not result['both_basis_all_partition_final_two_matrix_gates_accepted']
    assert saved==[True] and restored==[True] and 'network_admission'not in calls
