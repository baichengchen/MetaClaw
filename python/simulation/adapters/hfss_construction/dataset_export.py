"""Bound, owned native readback and field export after a retained dataset solve.

The adapter renders a distinct export-only entrypoint. It cannot build or solve.
Raw exports never constitute scientific or training admission.
"""
from __future__ import annotations
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import socket
import sys
import time

PURPOSE='retained_dataset_export'
SCHEMA='metaclaw.dataset-field-export/2'
AEDT_EXE=Path('C:/Program Files/AnsysEM/v242/Win64/ansysedt.exe')
AEDT_SHA='f00687e00a7e6b7518bba2a23af542d509709839f1dbb1d80cbec95dd6731199'


def render_export_runner(source):
    tail='if __name__ == "__main__":\n    raise SystemExit(main())\n'
    if source.count(tail)!=1 or not source.endswith(tail): raise ValueError('Generated runner entrypoint shape changed')
    replacement='''def dataset_export_main():
    import argparse
    import importlib
    from types import SimpleNamespace
    parser = argparse.ArgumentParser(description="Bound retained dataset result export; no solve")
    parser.add_argument("--runtime-root", required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--bootstrap-evidence", required=True)
    parser.add_argument("--license-report")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()
    root = Path(args.runtime_root)
    bound = verify_bound_runtime_context(runtime_root=root, manifest_sha256=args.manifest_sha256,
        bootstrap_evidence_path=args.bootstrap_evidence, input_path=root/"hfss/simir_input.yaml",
        schema_path=root/"hfss/simir.schema.yaml")
    # The canonical bootstrap verifies this module and every dependency before
    # import. No search path is modified and no mutable repository is consulted.
    member, _ = retained_bound_member(bound, "hfss/dataset_export.py")
    module = importlib.import_module("hfss.dataset_export")
    if Path(module.__file__).resolve() != member.resolve():
        raise RuntimeError("Export module escaped the bound runtime")
    return module.run(args, backend=SimpleNamespace(**globals()), bound=bound)


if __name__ == "__main__":
    raise SystemExit(dataset_export_main())
'''
    return source[:-len(tail)]+replacement


def _require(ok,message):
    if not ok: raise RuntimeError(message)


def _hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as s:
        for b in iter(lambda:s.read(1024*1024),b''):h.update(b)
    return h.hexdigest()


def _write(path,value,*,codec):
    path=codec.require_yaml_path(path)
    with path.open('xb') as stream:
        stream.write(codec.document_bytes(value));stream.flush();os.fsync(stream.fileno())


def _record(path):
    p=Path(path)
    return {'path':str(p),'sha256':_hash(p),'size':p.stat().st_size}


def validate_license(report, *, run_id, manifest_sha256, runner_sha256, now=None):
    _require(report.get('schema')=='metaclaw.hfss_v242_powershell_license_gate/2.0' and report.get('encoding')=='metaclaw.hfss-native-yaml/3' and report.get('success') is True,
             'Fresh positive v242 export license gate is missing')
    _require(report.get('run_binding')=={'run_id':run_id,'input_sha256':manifest_sha256,'runner_sha256':runner_sha256},'Export license binding differs')
    required={'electronics_desktop','elec_solve_hfss'}
    rows=report.get('checkouts',[])
    _require(len(rows)==2 and {x.get('feature') for x in rows}==required,'Export checkout feature roster differs')
    _require(all(x.get('ready') is True and x.get('exit_code')==0 and x.get('out_record_present') is True
        and x.get('feature_record_present') is True and x.get('error_text_present') is False for x in rows),'Export feature checkout failed')
    _require(report.get('client_release_verified') is True and not report.get('post_probe_client_processes'),'License client release is unverified')
    deadline=datetime.fromisoformat(report['launch_before_utc'].replace('Z','+00:00'))
    _require(deadline.tzinfo is not None and (now or datetime.now(timezone.utc))<deadline,'Export license expired')


def validate_config(config,bound,*,backend):
    _require(config.get('schema')==SCHEMA and config.get('encoding')==backend.native_data.ENCODING and config.get('purpose')==PURPOSE,'Export purpose differs')
    root=Path(bound['root']).parent.resolve(strict=True)
    project=Path(config['project']).resolve(strict=True)
    _require(project.is_relative_to(root/'project') and project.suffix.lower()=='.aedt','Export project is not the protected case copy')
    workspace=root/'project'
    files=config['workspace_files']
    expected={r['relative_path']:r for r in files}
    _require(len(expected)==len(files) and expected,'Export workspace roster is empty or duplicated')
    actual={p.relative_to(workspace).as_posix() for p in workspace.rglob('*') if p.is_file()}
    _require(actual==set(expected),'Export workspace is not the bound closed tree')
    for rel,row in expected.items():
        path=workspace/backend.safe_bound_relative_path(rel)
        _require(not backend.is_reparse_point(path) and path.resolve().is_relative_to(workspace),'Unsafe export workspace member')
        _require(path.stat().st_size==row['size'] and _hash(path)==row['sha256'],'Export workspace source changed')
    source=backend.native_data.loads((Path(bound['root'])/'hfss/simir_input.yaml').read_bytes())
    proofs={}
    for record in config['native_proofs']:
        member,payload=backend.retained_bound_member(bound,record['member'])
        _require(len(payload)==record['size'] and _hash(member)==record['sha256'],'Native solve proof changed')
        proofs[record['member']]=payload
    proof_root='hfss/solve-proof/'
    from hfss.field_validators.native_proof import CORE, validate_family_values, verify_manifest_identity
    from hfss.field_validators.data_protocol import canonical_sha256 as batch_identity
    current = config.get('native_storage_generation') == 'yaml-v2'
    _require(config.get('native_storage_generation', 'original-json-v1') in
             {'yaml-v2', 'original-json-v1'}, 'Unknown native proof storage generation')
    suffix = '.yaml' if current else '.json'
    other = '.json' if current else '.yaml'
    _require(not any(proof_root+name+other in proofs for name in CORE), 'Mixed native proof family')
    family = {name.rsplit('/', 1)[-1]: backend.native_data.loads(proofs[proof_root+name+suffix]) for name in CORE}
    validate_family_values(family, current=current)
    attempt, process, binding, native = (family[name] for name in
        ('dataset-attempt', 'process-outcome', 'dataset-binding', 'input-manifest'))
    manifest_identity = verify_manifest_identity(native,current=current,current_identity=batch_identity)
    _require(attempt==config['native_attempt'] and attempt['process']==process,'Native attempt/process proof differs')
    _require(attempt['item_key']==binding['item_key']==config['item_key'],'Native case identity differs')
    _require(binding['queue_sha256']==config['queue_sha256'],'Native queue binding differs')
    original=[x for x in native['assets'] if x['role']=='aedt_project']
    _require(len(original)==1 and original[0]['input']['sha256']==binding['preparation']['project_sha256'],'Native source project binding differs')
    policy=config.get('native_ownership_policy')
    if policy is None:
        _require(not process['remaining_owned_processes'] and not process['preexisting_aedt_family'],'Native process ownership was not closed')
    else:
        _require(policy=='private_windows_job_peers/1','Unknown native ownership policy')
        from hfss.field_validators.native_proof import validate_peer_native_proof, validate_original_peer_native_proof
        prelaunch=backend.native_data.loads(proofs[proof_root+'evidence/prelaunch-bindings'+suffix])
        checker = validate_peer_native_proof if current else validate_original_peer_native_proof
        checker(process,binding,
            input_manifest_sha256=manifest_identity,
            prelaunch=prelaunch)
    from hfss.field_helpers.field_exports import plan_exports
    plan=plan_exports(source,config['field_request'],backend=backend)
    _require(config['native_attempt']['process']['exit_code']==0 and config['native_attempt']['process']['process_release_verified'] is True
             and config['native_attempt']['process']['timed_out'] is False,'Retained native attempt did not complete and release')
    _require(config['field_request']['project_name']==project.stem,'Export project name differs')
    backend.require_windows_result_path_budget(project,config['field_request']['design_name'])
    return source,plan,project


def _native_scene(hfss):
    def plain(value):
        # Preserve native expressions and tensor/property dictionaries. Do not
        # evaluate an expression or silently replace an unreadable property.
        if value is None or isinstance(value,(str,bool,int)):return value
        if isinstance(value,float):
            import math
            return value if math.isfinite(value) else {'unavailable_nonfinite':str(value)}
        if isinstance(value,dict):return {str(k):plain(v) for k,v in value.items()}
        if isinstance(value,(list,tuple)):return [plain(v) for v in value]
        return {'unavailable_python_type':type(value).__name__}
    records=[]
    for obj in hfss.modeler.object_list:
        records.append({'name':obj.name,'id':obj.id,'material':obj.material_name,
            'solve_inside':obj.solve_inside,'bounding_box':[float(x) for x in obj.bounding_box],
            'object_type':obj.object_type})
    materials={}
    keys=hfss.materials.material_keys
    for name in sorted({obj['material'] for obj in records}):
        material=keys.get(name.lower())
        materials[name]=({'native_definition_arguments':plain(list(hfss.materials.omaterial_manager.GetData(material.name))),
            'properties':plain(material._props),'readback_available':True} if material is not None else {'readback_available':False})
    return {'design_type':str(hfss.odesign.GetDesignType()),'solution_type':str(hfss.odesign.GetSolutionType()),
        'model_units':str(hfss.modeler.model_units),'objects':records,
        'material_properties':materials,
        'boundary_properties':[{'name':b.name,'type':b.type,'props':plain(b.props)} for b in hfss.boundaries],
        'setup_properties':[{'name':s.name,'props':plain(s.props),
            'sweeps':[{'name':w.name,'props':plain(w.props)} for w in s.sweeps]} for s in hfss.setups],
        'variables':{str(name):{'expression':str(variable.expression)} for name,variable in hfss.variable_manager.variables.items()},
        'boundary_names':list(hfss.odesign.GetModule('BoundarySetup').GetBoundaries()),
        'excitations':list(hfss.odesign.GetModule('BoundarySetup').GetExcitations()),
        'setup_names':list(hfss.odesign.GetModule('AnalysisSetup').GetSetups()),
        'scope':'Native scene readback; geometric topology remains in the retained AEDT/solution and source SimIR.'}


def _release_owned(desktop, project, lease, report, psutil):
    """Attempt release even if the optional explicit project close fails."""
    try:
        observed=psutil.Process(lease['pid'])
        _require(observed.create_time()==lease['creation_time'] and Path(observed.exe()).resolve()==AEDT_EXE.resolve(),
                 'Owned release identity changed')
        try:
            if project.stem in list(desktop.odesktop.GetProjectList()):
                desktop.odesktop.CloseProject(project.stem)
        except Exception as error:
            report['project_close_error']=str(error)
        try:
            report['release_return']=desktop.release_desktop(close_projects=True,close_on_exit=True)
        except Exception as error:
            report['release_error']=str(error)
        gone,_=psutil.wait_procs([observed],timeout=30)
        report['release_verified']=bool(gone)
    except Exception as error:
        report['release_verified']=False;report['release_error']=str(error)


def run(args,*,backend,bound):
    config_path,_=backend.retained_bound_member(bound,'hfss/dataset-export.yaml')
    config=backend.native_data.loads(config_path.read_bytes())
    source,plan,project=validate_config(config,bound,backend=backend)
    root=Path(bound['root']).parent
    if args.preflight:
        print(backend.native_data.dumps({'passed':True,'purpose':PURPOSE,'snapshot_count':plan['snapshot_count'],'native_launched':False,'solve_performed':False}))
        return 0
    _require(os.name=='nt' and sys.version_info[:3]==(3,11,7),'Pinned Windows CPython 3.11.7 required')
    _require(importlib.metadata.version('pyaedt')=='1.0.1','Pinned PyAEDT 1.0.1 required')
    _require(_hash(AEDT_EXE)==AEDT_SHA,'AEDT executable identity changed')
    for name in ('PYAEDT_PROCESS_ID','PYAEDT_DESKTOP_PORT','PYAEDT_SCRIPT_OBJECT','PYAEDT_DOC_GENERATION'):
        _require(not os.environ.get(name),'Session redirection present: '+name)
    import psutil
    execution_policy=config.get('export_execution_policy')
    if execution_policy is None:
        _require(not [p for p in psutil.process_iter(['name']) if (p.info['name'] or '').lower()=='ansysedt.exe'],'Another native Desktop is active')
    else:
        _require(execution_policy=='private_job_handle_grants/1','Unknown export execution policy')
        from hfss.field_validators.peer_grants import verify_and_close_grants
        observation=verify_and_close_grants(root / 'evidence/native-peer-grant.yaml', campaign_id=config['export_campaign_id'], manifest_sha256=bound['manifest_sha256'], data_protocol=backend.native_data)
        _write(root / 'evidence/native-peer-grant-readback.yaml', observation, codec=backend.native_data)
    license_report=backend.native_data.loads(Path(args.license_report).read_bytes())
    validate_license(license_report,run_id=root.name,manifest_sha256=bound['manifest_sha256'],runner_sha256=bound['files']['hfss/runner.py']['sha256'])
    os.environ['PYAEDT_USE_PRE_GRPC_ARGS']='True'
    from ansys.aedt.core import Desktop,Hfss
    from ansys.aedt.core.generic.settings import settings
    from hfss.field_validators.result_validation import validate_convergence_export,validate_profile_export
    from hfss.field_helpers import field_exports
    settings.use_grpc_api=True
    settings.grpc_secure_mode=settings.grpc_local=settings.grpc_listen_all=False
    settings.enable_screen_logs=settings.enable_error_handler=settings.release_on_exception=False
    settings.desktop_launch_timeout=60
    settings.aedt_log_file=str(root/'evidence/export-native.log')
    report={'schema':SCHEMA,'encoding':backend.native_data.ENCODING,'purpose':PURPOSE,'status':'starting','solve_performed':False,'training_admitted':False,
            'source_project_sha256':_hash(project),'started_utc':datetime.now(timezone.utc).isoformat()}
    desktop=process=None; failure=None
    try:
        with socket.socket(socket.AF_INET,socket.SOCK_STREAM) as s:
            s.bind(('127.0.0.1',0));port=s.getsockname()[1]
        started=time.time()
        # Repeat freshness immediately before the owned launch.
        validate_license(license_report,run_id=root.name,manifest_sha256=bound['manifest_sha256'],runner_sha256=bound['files']['hfss/runner.py']['sha256'])
        desktop=Desktop(version='2024.2',new_desktop=True,non_graphical=True,close_on_exit=True,machine='127.0.0.1',port=port)
        process=psutil.Process(desktop.aedt_process_id)
        _require(Path(process.exe()).resolve()==AEDT_EXE.resolve() and process.ppid()==os.getpid() and process.create_time()>=started-2,'Native export ownership differs')
        _require(desktop.port==port and str(desktop.aedt_version_id)=='2024.2' and desktop.is_grpc_api,'Native transport/version differs')
        lease={'pid':process.pid,'creation_time':process.create_time(),'executable':process.exe(),'runner_pid':os.getpid(),'port':port}
        report['lease']=lease;_write(root / 'evidence/export-lease.yaml', lease, codec=backend.native_data)
        opened=desktop.odesktop.OpenProject(str(project))
        _require(opened is not None and str(opened.GetName())==project.stem,'Native solved project open failed')
        hfss=Hfss(project=project.stem,design=config['field_request']['design_name'],version='2024.2',new_desktop=False,
            close_on_exit=False,non_graphical=True,aedt_process_id=process.pid,machine='127.0.0.1',port=port)
        _require(hfss.desktop_class.aedt_process_id==process.pid,'Field wrapper attached to another Desktop')
        _write(root / 'exports/scene-native.yaml', _native_scene(hfss), codec=backend.native_data)
        setup=config['field_request']['study_id'];sweep=config['field_request']['solution'].split(' : ')[1]
        conv=root/'exports'/('convergence.conv');prof=root/'exports'/('profile.prof')
        _require(bool(hfss.export_convergence(setup,output_file=str(conv))) and bool(hfss.export_profile(setup,output_file=str(prof))),'Native convergence/profile export failed')
        convergence=validate_convergence_export(conv,artifact_root=root/'exports',expected_setup=setup)
        profile=validate_profile_export(prof,artifact_root=root/'exports',expected_project=project.stem,
            expected_design=config['field_request']['design_name'],expected_setup=setup,expected_sweep=sweep,
            expected_port_count=len(source['excitations']),expected_core_count=None,
            expected_sweep_type='Discrete',expected_frequencies_hz=plan['source_declared_frequencies_hz'],
            allow_discrete_continuation=True)
        _require(profile['adaptive_pass_numbers']==[r['pass_number'] for r in convergence['adaptive_passes']],
                 'Convergence and profile adaptive pass inventories differ')
        for actual,rounded in zip(convergence['adaptive_passes'][1:],profile['adaptive_delta_s']):
            _require(math.isclose(actual['max_mag_delta_s'],rounded['max_mag_delta_s'],rel_tol=0,
                     abs_tol=max(rounded['display_resolution']/2,1e-15)),
                     'Convergence and profile adaptive delta-S values differ')
        summary={'convergence':convergence,'profile':profile,'native_attempt':config['native_attempt'],
                 'scientific_validation_passed':False,'training_admitted':False}
        summary_path=root/'exports/solve-readback.yaml';_write(summary_path, summary, codec=backend.native_data)
        touchstone=root/'exports'/('network.s'+str(len(source['excitations']))+'p')
        _require(bool(hfss.export_touchstone(setup=setup,sweep=sweep,output_file=str(touchstone),renormalization=False,
            gamma_impedance_comments=True)),'Native Touchstone export failed')
        evidence={'source_simir_sha256':plan['source_simir_sha256'],'solution':plan['solution'],
            'project_file':_record(project),'native_solve_record':_record(summary_path),'convergence_json_pointer':'/convergence',
            'result_artifacts':[_record(root/'project'/p['relative_path']) for p in config['result_artifacts']]}
        exported=field_exports.export_unit_basis_fields(hfss,source,config['field_request'],output_root=root/'exports/overview',solve_evidence=evidence,backend=backend)
        report.update(status='overview_fields_exported',completed_snapshots=exported['completed_snapshots'],
            touchstone=_record(touchstone),convergence=convergence,profile=profile,
            remaining_label_requirements=['Feature/interface refinement samples','Material/domain masks','Phasor/power normalization validation','Mesh and boundary independence','Scientific training admission'])
    except BaseException as error:
        failure=error;report.update(status='failed',error=type(error).__name__+': '+str(error))
    finally:
        if desktop is not None and 'lease' in report:
            _release_owned(desktop,project,report['lease'],report,psutil)
        else:report['release_verified']=desktop is None
        report['finished_utc']=datetime.now(timezone.utc).isoformat()
        _write(root / 'evidence/export-report.yaml', report, codec=backend.native_data)
    if failure is not None:raise failure
    _require(report['release_verified'] is True,'Export Desktop release is unverified')
    print(backend.native_data.dumps({'status':report['status'],'completed_snapshots':report.get('completed_snapshots',0),'training_admitted':False}))
    return 0
