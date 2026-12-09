"""Actual canonical dispatch, with every process/native boundary inert."""
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace
import json

import pytest

from simulation.adapters.hfss_construction import canonical_design as design
from simulation.adapters.hfss_construction import pcb_line_canonical as pcb
from simulation.adapters.hfss_construction import pcb_line_gamma,coax_ports_only,coax_coupling
from simulation.adapters.hfss_construction import material_assignment,mesh_operations
from metaclaw_solvers.hfss import selection
from metaclaw_solvers.hfss.errors import HfssApiError


def fixture(monkeypatch,tmp_path,family):
    import ansys.aedt.core as aedt
    from simulation.test_hfss_coax_ports_curved import source as coax_source
    from simulation.test_hfss_coax_curvature import native_text
    value=pcb.bind('ports_coarse')if family=='pcb_v1'else pcb.bind_v2('a2_e8_ports_coarse')if family=='pcb_v2'else coax_source(1000)
    calls=[];project=tmp_path/'CanonicalDesign.aedt';project.write_text(native_text())
    outputs=tmp_path/'exports';outputs.mkdir();evidence=tmp_path/'evidence';evidence.mkdir()
    modes=[v for port in ['P1','P2']for mode in[1,2,3]for v in[f'{port}:{mode}','Wave Port']]
    boundary=SimpleNamespace(GetBoundaries=lambda:[],GetExcitations=lambda:modes)
    pobj=SimpleNamespace(GetName=lambda:'CanonicalDesign')
    desktop=SimpleNamespace(odesktop=SimpleNamespace(GetProjectList=lambda:[],CloseProject=lambda _:calls.append('close-project'),OpenProject=lambda _:pobj),aedt_process_id=123)
    setup=SimpleNamespace(name=value['studies'][0]['id'])
    def save():calls.append('save');return True
    hfss=SimpleNamespace(desktop_class=SimpleNamespace(aedt_process_id=123,port=0),modeler=SimpleNamespace(object_names=[]),
        oproject=pobj,odesign=SimpleNamespace(GetModule=lambda _:boundary),get_setup=lambda _:setup,save_project=save)
    def launch(**_):calls.append('launch');return desktop
    monkeypatch.setattr(aedt,'Desktop',launch);monkeypatch.setattr(aedt,'Hfss',lambda **_:hfss)
    def prepare(*_):
        design.validate_design(value)  # Real closed source/family validation.
        return value,{'purpose':'inert-native-dispatch-regression'},{}
    monkeypatch.setattr(design,'prepare',prepare);monkeypatch.setattr(design,'admission',lambda *_:({},{}))
    monkeypatch.setattr(design,'terminal_bound',lambda *_:None)
    monkeypatch.setattr(design,'file_record',lambda path:{'path':str(path),'size':Path(path).stat().st_size})
    built=dict(accepted=True,output_sha256='inert-bound-identity',node_object_map={},setups=[],
        measured_geometry={'boolean_consumed_node_ids':[v['id']for v in value['nodes']]},port_excitations=[{'readback_verified':True}]*2)
    monkeypatch.setattr(design,'build_one',lambda *a,**kw:built)
    monkeypatch.setattr(pcb,'verify_reopened',lambda *a,**kw:{'verified':True})
    monkeypatch.setattr(design,'reopen_mesh_record',lambda *_:{})
    monkeypatch.setattr(mesh_operations,'verify_reopened_mesh',lambda *_:{})
    monkeypatch.setattr(material_assignment,'verify_reopened_assignments',lambda *_:{})
    for name in ['require_pinned_runtime','require_installed_aedt','require_launch_environment','apply_settings','restore_settings','bind_project_lock']:
        monkeypatch.setattr(design.owned_transport,name,lambda *a,**kw:None)
    monkeypatch.setattr(design.owned_transport,'reserve_loopback_port',lambda:0)
    monkeypatch.setattr(design.owned_transport,'desktop_launch_options',lambda _: {})
    monkeypatch.setattr(design.owned_transport,'capture_owned_session',lambda *a,**kw:{'process':{'process_id':123},'cleanup_authorized':True})
    def release(*_):
        calls.append('normal-release')
        return {'success':True,'owned_processes_exit_verified':True,'transport_listener_close_verified':True},{'source_test_boundary':True}
    monkeypatch.setattr(design.owned_transport,'release_owned_session',release)
    for name in['aperture_geometry','material_and_geometry','verify_reopened_sweeps']:
        monkeypatch.setattr(coax_coupling,name,lambda *a,**kw:{'accepted':True})
    def exported(*args,**kwargs):
        path=Path(args[3]);path.write_text(json.dumps({'source_test_boundary':True}))
        calls.append('export-port-spectrum')
        return {'accepted':True,'native_files':[str(path)],'physical_qualified':False}
    monkeypatch.setattr(pcb_line_gamma,'export_gamma',exported);monkeypatch.setattr(coax_ports_only,'export_gamma',exported)
    def forbidden(*a,**kw):pytest.fail('Generic output selector touched separately typed PCB/coax path')
    monkeypatch.setattr(design.production_selection,'expected_output_contract',forbidden)
    def solve(*a,**kwargs):
        assert len(kwargs['discrete_profile_contract']['mode_roster'])==6
        assert kwargs['evidence_policy']['props']['SolveType']=='PortsOnly'
        calls.append('native-solve-boundary')
        return {'accepted':True,'analyze_setup_returned_true':True}
    def close(*_):calls.append('P0-close');return {'terminal_verified':True}
    def write(path,record):
        with Path(path).open('x')as stream:json.dump(record,stream)
    backend=SimpleNamespace(inventory_aedt_family_processes=lambda:[],safe_name=lambda value:value,
        sha256_file=lambda *_:'inert-bound-identity',native_quantities=SimpleNamespace(),json_safe=lambda value:value,
        write_json_create_once=write,create_pre_solve_project_checkpoint=lambda *a,**kw:{},
        solver_error_message_snapshot=lambda *_:[],solver_message_delta=lambda *_:[],
        solve_setup_with_resource_contract=solve,export_sparameter_touchstone_outputs=lambda *a:pytest.fail('PortsOnly exported a3D network'),
        close_p0_host_dso_transaction_after_release=close)
    args=SimpleNamespace(run_id='inert-native-output-contract',solve=True,preflight=False,checkpoint_dir=tmp_path/'checkpoint')
    bound={'manifest_sha256':'inert-bound-identity','manifest':{'files':{'hfss/runner.py':'inert-bound-identity'}}}
    def run():return design.dispatch(args,bound_runtime=bound,input_path=tmp_path/'input.yaml',project_path=project,export_dir=outputs,evidence_dir=evidence,backend=backend)
    return value,calls,run


@pytest.mark.parametrize('family',['pcb_v1','pcb_v2','coax'])
def test_actual_dispatch_completes_exports_postsave_and_normal_cleanup(monkeypatch,tmp_path,family):
    value,calls,run=fixture(monkeypatch,tmp_path,family)
    code,report=run()
    assert code==0 and report['success']is True,report.get('error')
    assert calls==['launch','close-project','native-solve-boundary','save','export-port-spectrum','save','normal-release','P0-close']
    assert report['operational_completion_observed']is True and report['host_p0_closure']['terminal_verified']is True
    assert len(report['exported_files'])==1 and not report.get('production_exports')
    assert report['scientific_validation_verified']is False and report['convergence_verified']is False
    assert report['pcb_line_port_spectrum'if family.startswith('pcb')else'coax_port_spectrum']['physical_qualified']is False
    assert (tmp_path/'evidence/hfss-run-report.yaml').is_file()and(tmp_path/'evidence/hfss-output-manifest.yaml').is_file()


@pytest.mark.parametrize('fault',['unknown_family','unadmitted_pcb'])
def test_actual_dispatch_bad_source_refuses_before_native_launch(monkeypatch,tmp_path,fault):
    value,calls,run=fixture(monkeypatch,tmp_path,'pcb_v2')
    if fault=='unknown_family':value['metadata']['canonical_design']['kind']='unadmitted_pcb_family'
    else:value['nodes'][0]['label']='changed-source'
    code,report=run()
    assert code==2 and report['success']is False
    assert calls==[] and 'error'in report and not report['solver_execution_verified']


def test_shared_generic_selector_keeps_closed_family_roster():
    assert selection.FAMILIES==frozenset({'planar_filter','hollow_cube_unit_cell','antenna_scene','rfic60','rfic_array'})
    for kind in[pcb.KIND,pcb.V2_KIND,'unadmitted_pcb_family']:
        with pytest.raises(HfssApiError,match='explicit canonical design binding'):
            selection.expected_output_contract({'metadata':{'canonical_design':{'kind':kind,'request':{}}}})
