"""Manufactured raw export controls only; never native execution evidence."""
from copy import deepcopy
import json
import math
from pathlib import Path
import shutil

import numpy as np
import pytest

from metaclaw_solvers.rfic_inverse import hfss60_current as current, hfss60_current_results as reader
from metaclaw_solvers.rfic_inverse import hfss60_native as native
from metaclaw_solvers.rfic_inverse.tests import test_hfss60_current as fake


class RawBackend(fake.Backend):
    def export_complex_vector_field_on_grid(self, *args):
        paths, semantics = super().export_complex_vector_field_on_grid(*args)
        grid=args[1]['grid']; origin=np.asarray(grid['origin']); spacing=np.asarray(grid['spacing']); maximum=origin+spacing*(np.asarray(grid['counts'])-1)
        header='Grid Output Min: ['+' '.join(f'{v:.17g}um' for v in origin)+'] Max: ['+' '.join(f'{v:.17g}um' for v in maximum)+'] Grid Size: ['+' '.join(f'{v:.17g}um' for v in spacing)+']'
        for row in semantics["files"]:
            path = Path(row["path"]); lines = path.read_text().splitlines()
            lines[:2] = [header, 'X, Y, Z, Scalar data "MCV1_synthetic_'+row['channel']+'"']
            path.write_text('\n'.join(lines)+'\n')
        return paths, semantics


def manufactured(tmp_path, monkeypatch):
    monkeypatch.setattr(native, "checkpoint", lambda *args: None)
    s = fake.native_request(); h = fake.Hfss()
    evidence = tmp_path/'evidence'; evidence.mkdir()
    exports = tmp_path/'exports'; exports.mkdir()
    project = tmp_path/'project'; project.mkdir()
    geometry = fake.geometry_hfss(project, s)
    boundary = current.verify_geometry(geometry, s, node_object_map={n['id']:[n['id']] for n in s['nodes']})
    # The older API fake uses (name,index) lookup tokens. This retained-file
    # fixture models actual native scalar ID grammar, explicitly synthetic.
    for index,row in enumerate(boundary['assignments']):
        row['raw_vertex_ids']=[str(1000+index*4+j) for j in range(4)]
    shutil.copyfile(project/'Synthetic.aedt', project/'CanonicalDesign.aedt')
    report = {'native_reopen':{'rfic60_port_geometry':boundary}, 'convergence_verified':True,
              'process_ownership':{'cleanup_authorized':True,'process':{'process_id':123}},
              'success':False, 'operational_completion_observed':False}
    fake.with_profile(report, tmp_path)
    profile = evidence/'resource-profiles/current60.prof'; profile.parent.mkdir()
    profile.write_text((tmp_path/'synthetic.prof').read_text()+'  Status: Normal Completion\n')
    report['setups'][0]['resource_solve']['profile']['path'] = str(profile)
    energy = (Path(__file__).parent/'fixtures/hfss_current_energy_v242.txt').read_bytes()
    (evidence/'current-energy-convergence.txt').write_bytes(energy)
    report['setups'][0]['convergence'] = current.parse_energy_convergence(energy, terminal_status='Normal Completion', adaptive_passes=3,
        policy={'MaximumPasses':12,'MinimumPasses':3,'MinimumConvergedPasses':2,'MaxDeltaE':.005})
    result = current.export_results(h, s, report=report, output_dir=exports, args=None, backend=RawBackend())
    report['rfic60_exports'] = result
    (evidence/'hfss-run-report.yaml').write_text(json.dumps(report))
    calls=[]
    monkeypatch.setattr(reader, 'require_finite_volume_material_readbacks', lambda a,b:calls.append((a,b)))
    return s, calls


def test_complete_manufactured_raw_replay_preserves_failed_wrapper(tmp_path, monkeypatch):
    s, calls = manufactured(tmp_path, monkeypatch)
    result = reader.replay(tmp_path, s)
    assert result['raw_replay_verified'] and result['native_power_balance_accepted']
    assert result['native_current_jump_accepted'] and len(calls)==1
    assert result['native_basis']['independent_native_basis_count']==2
    assert result['native_basis']['coherent_export_is_postprocessing_superposition']
    assert result['native_boundaries']['complete_sheet_count']==12
    assert result['original_native_report_success'] is False
    assert not result['wrapper_lifecycle_promoted'] and not result['scientific_validation_verified']


@pytest.mark.parametrize('fault', ['single_rhs','stopped','frequency','grid_unit','grid_channel','point_header','point_count',
                                  'source_phase','source_restore','area','loss_phase','negative_loss','cap','ground','direction'])
def test_corrupted_native_raw_evidence_is_refused(tmp_path, monkeypatch, fault):
    s,_ = manufactured(tmp_path, monkeypatch); out=tmp_path/'exports/rfic60-current'
    if fault in {'single_rhs','stopped','frequency'}:
        path=tmp_path/'evidence/resource-profiles/current60.prof'; text=path.read_text()
        if fault=='single_rhs':text=text.replace('Excitations: 2','Excitations: 1',1)
        elif fault=='frequency':text=text.replace('Frequency: 60GHz','Frequency: 61GHz',1)
        else:text=text.replace('Normal Completion','Stopped')
        path.write_text(text)
    elif fault in {'grid_unit','grid_channel'}:
        path=out/'basis_P1_Ex_real.fld'; lines=path.read_text().splitlines()
        if fault=='grid_channel':lines[1]=lines[1].replace('Ex_real','Ey_real')
        else:
            parts=lines[2].split();parts[0]=str(float(parts[0])*1e6);lines[2]=' '.join(parts)
        path.write_text('\n'.join(lines)+'\n')
    elif fault in {'point_header','point_count'}:
        path=out/'basis_P1_jump_points_Ex_real.fld'; lines=path.read_text().splitlines()
        if fault=='point_header':lines[0]=lines[0].replace('Ex_real','Ex_imag')
        else:lines.pop()
        path.write_text('\n'.join(lines)+'\n')
    elif fault in {'source_phase','source_restore'}:
        path=out/('baseline-sources.yaml' if fault=='source_phase' else 'restored-sources.yaml'); value=json.loads(path.read_text())
        value['raw_phases'][0]='180deg';path.write_text(json.dumps(value))
    elif fault in {'area','loss_phase','negative_loss'}:
        name={'area':'basis_P1_P1_sheet_unity.fld','loss_phase':'basis_P1_LOWER_loss_90deg.fld','negative_loss':'basis_P1_LOWER_loss_0deg.fld'}[fault]
        path=out/name;lines=path.read_text().splitlines();lines[-1]=str(float(lines[-1])*(-1 if fault=='negative_loss' else 2));path.write_text('\n'.join(lines)+'\n')
    else:
        path=tmp_path/'evidence/hfss-run-report.yaml'; report=json.loads(path.read_text()); boundary=report['native_reopen']['rfic60_port_geometry']
        if fault=='cap':boundary['assignments'][6]['raw_vertices_um'][0][0]+=.01
        else:
            body=boundary['saved_boundaries'][6 if fault=='ground' else 10]
            body['raw_saved_boundary']=body['raw_saved_boundary'].replace('InfGroundPlane=false','InfGroundPlane=true') if fault=='ground' else body['raw_saved_boundary'].replace("ZPosition='-0.5'","ZPosition='-0.6'")
        path.write_text(json.dumps(report))
    with pytest.raises(ValueError):reader.replay(tmp_path,s)


@pytest.mark.parametrize('fault', ['scale','reflected','voltage','source','nonfinite'])
def test_npz_cannot_disagree_with_original_native_files(tmp_path, monkeypatch, fault):
    s,_=manufactured(tmp_path,monkeypatch);path=tmp_path/'exports/rfic60-current/current-basis.npz'
    with np.load(path) as z:arrays={k:z[k] for k in z.files}
    key={'scale':'e_documented_rms','reflected':'reflected_native_ratio','voltage':'voltage_native','source':'current_native_A','nonfinite':'h_native'}[fault]
    arrays[key]=arrays[key].copy();arrays[key].flat[0]=np.nan if fault=='nonfinite' else arrays[key].flat[0]+1
    np.savez_compressed(path,**arrays)
    with pytest.raises(ValueError):reader.replay(tmp_path,s)


def test_raw_scalar_refuses_nan_and_complex_values():
    assert reader.scalar(b'Native scalar\n-1.25e-4\n') == -1.25e-4
    for raw in (b'NaN\n', b'1e999\n', b'1 2\n', b'1+2j\n', b''):
        with pytest.raises(ValueError):reader.scalar(raw)


def test_material_gate_failure_cannot_be_hidden_by_raw_arrays(tmp_path,monkeypatch):
    s,_=manufactured(tmp_path,monkeypatch)
    def reject(*args):raise ValueError('false SolveInside')
    monkeypatch.setattr(reader,'require_finite_volume_material_readbacks',reject)
    with pytest.raises(ValueError,match='SolveInside'):reader.replay(tmp_path,s)


def test_original_gauss_weights_are_retained_with_independent_polynomial_controls():
    plan=current.current_jump_plan();before=deepcopy(plan)
    for row in plan['rows']:
        row['area_weights_m2']=[float(np.nextafter(v,math.inf)) for v in row['area_weights_m2']]
    copied=deepcopy(plan);controls=reader.validate_retained_jump_plan(plan)
    assert plan==copied and plan!=before and len(controls)==12
    assert all(len(row['moments'])==6 and all(m['absolute_error']<=m['gamma_n_bound'] for m in row['moments']) for row in controls)


@pytest.mark.parametrize('fault',['weight','point','order','indices','negative','nan'])
def test_quadrature_roundoff_does_not_admit_changed_physics(fault):
    plan=current.current_jump_plan()
    if fault=='weight':plan['rows'][0]['area_weights_m2'][0]*=1.00001
    elif fault=='point':plan['points_m'][0][0]+=1e-15
    elif fault=='order':plan['rows'][0]['order']=9
    elif fault=='indices':plan['rows'][0]['minus_plus_indices'][0].reverse()
    elif fault=='negative':plan['rows'][0]['area_weights_m2'][0]*=-1
    else:plan['rows'][0]['area_weights_m2'][0]=float('nan')
    with pytest.raises(ValueError):reader.validate_retained_jump_plan(plan)


def operation_sample(name="cur02"):
    folder=Path(__file__).parent/"fixtures"
    record=json.loads((folder/"hfss_current_operation_binding_samples.json").read_text())[name]
    raw=(folder/("hfss_current_"+name+"_mesh.aedt-fragment")).read_bytes()
    return fake.native_request(),record["native_report"],record["host_result"],raw


@pytest.mark.parametrize("name",["cur02","cur02x"])
def test_actual_saved_native_operation_and_recovery_binding(name):
    s,r,h,raw=operation_sample(name)
    result=reader.validate_operation_binding(s,r,h,raw,controller_result=deepcopy(h["result"]))
    assert result["operation_identity_verified"] and result["saved_mesh_policy_verified"]
    assert len(result["mesh_operations"])==10 and result["original_native_success"] is False
    assert not result["mesh_accuracy_verified"] and not result["lifecycle_success_promoted"]


def test_operation_binding_never_imports_adapter_or_native_runtime(monkeypatch):
    import builtins
    s,r,h,raw=operation_sample(); original=builtins.__import__
    def restricted(name,*args,**kwargs):
        if name.startswith(("simulation", "ansys", "pyaedt", "metamaxwell")):
            raise AssertionError("Offline binding imported native/runtime integration")
        return original(name,*args,**kwargs)
    monkeypatch.setattr(builtins,"__import__",restricted)
    assert reader.validate_operation_binding(s,r,h,raw)["saved_mesh_policy_verified"]


@pytest.mark.parametrize("before,after",[
    (b"MaxLength='0.125um'",b"MaxLength='125nm'"),
    (b"MaxLength='0.125um'",b"MaxLength='1.25e-7m'"),
])
def test_mesh_binding_parses_equivalent_explicit_length_units(before,after):
    s,r,h,raw=operation_sample()
    assert reader.validate_operation_binding(s,r,h,raw.replace(before,after))["saved_mesh_policy_verified"]


@pytest.mark.parametrize("fault",["host_id","host_execution_id","plan_id","owner_id","project_path",
    "controller_result","fresh_assignment","fresh_target","duplicate_fresh","canonical_target","lowering"])
def test_operation_binding_rejects_cross_run_and_target_substitution(fault):
    s,r,h,raw=operation_sample(); controller=deepcopy(h["result"])
    if fault=="host_id":h["result"]["execution_id"]="another-run"
    elif fault=="host_execution_id":h["result"]["host_execution"]["run_id"]="another-run"
    elif fault=="plan_id":r["plan"]["run_id"]="another-run"
    elif fault=="owner_id":r["process_ownership"]["run_id"]="another-run"
    elif fault=="project_path":r["plan"]["paths"]["project"]="C:/unrelated/CanonicalDesign.aedt"
    elif fault=="controller_result":controller["success"]=True
    elif fault=="fresh_assignment":r["native_reopen"]["mesh"]["operations"][0]["fresh_target_id_tokens"]=["35"]
    elif fault=="fresh_target":r["native_reopen"]["mesh"]["operations"][0]["target_names"]=["body_1_0"]
    elif fault=="duplicate_fresh":r["native_reopen"]["mesh"]["operations"][1]=deepcopy(r["native_reopen"]["mesh"]["operations"][0])
    elif fault=="canonical_target":r["construction"]["node_object_map"]["body_0_0"]=["body_1_0"]
    else:s["studies"][0]["mesh"]["local_refinements"][0]["max_cell_size"]["value"]=1/12
    with pytest.raises(ValueError):reader.validate_operation_binding(s,r,h,raw,controller_result=controller)


@pytest.mark.parametrize("before,after",[
    (b"0.125um",b"0.125mm"),(b"0.125um",b"nanum"),(b"0.125um",b"0.125"),
    (b"0.125um",b"0um"),(b"0.125um",b"1e999um"),(b"0.125um",b"0.125furlong"),
    (b"Objects(6)",b"Objects(35)"),(b"Objects(6)",b"Objects(6,35)"),
    (b"RestrictElem=false",b"RestrictElem=true"),(b"Enabled=true",b"Enabled=false"),
    (b"RefineInside=false",b"RefineInside=true"),(b"NumMaxElem='1000'",b"NumMaxElem='100000'"),
    (b"ID=1",b"ID=0"),(b"Type='LengthBased'",b"Type='SurfaceApproximation'"),
    (b"MoveBackwards=false",b"MoveBackwards=true"),
    (b"MaxLength='0.125um'",b"MaxLength='0.125um'\nMaxLength='0.125um'"),
    (b"MaxLength='0.125um'",b"MaxLength='0.125um'\nUnknown=true"),
])
def test_saved_native_mesh_rejects_changed_disabled_ambiguous_or_unbounded_policy(before,after):
    s,r,h,raw=operation_sample(); assert before in raw
    with pytest.raises(ValueError):reader.validate_operation_binding(s,r,h,raw.replace(before,after,1))


def test_saved_mesh_binding_refuses_another_mesh_block_or_missing_operation():
    import re
    s,r,h,raw=operation_sample()
    missing=re.sub(rb"\$begin 'mesh_body_0_0'[\s\S]*?\$end 'mesh_body_0_0'",b"",raw)
    for changed in (raw+raw,missing):
        with pytest.raises(ValueError):reader.validate_operation_binding(s,r,h,changed)
