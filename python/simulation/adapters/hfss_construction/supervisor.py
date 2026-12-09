"""Bound a staged construction worker and only its exact owned native processes.

Importing is inert. ``run(run_root)`` is the explicit process-launch entrypoint.
The per-phase deadline is 120 seconds; the whole-batch bound scales with jobs.
"""
from __future__ import annotations

from datetime import datetime, timezone
import ctypes
import os
from pathlib import Path
import subprocess
import sys
import time

from .batch_worker import AEDT_EXE, atomic_yaml, contained, no_reparse, read_data, sha, validate_inputs, validate_license


def safe_read(path):
    try:
        return read_data(path)
    except (OSError, ValueError):
        return None


def supervision_limits(job_count, requested=None):
    if isinstance(job_count, bool) or not isinstance(job_count, int) or job_count <= 0:
        raise ValueError("Supervisor requires a positive job count")
    default = 360 + job_count * 180
    if requested is None:
        overall = default
    elif isinstance(requested, bool) or not isinstance(requested, int) or not 120 <= requested <= max(default * 4, 3600):
        raise ValueError("Requested overall timeout is outside the bounded batch range")
    else:
        overall = requested
    return {"phase_timeout_seconds": 120, "overall_timeout_seconds": overall, "poll_seconds": 0.5}


def visible_owned_windows(pid):
    if os.name != "nt":
        raise RuntimeError("The owned v242 supervisor requires Windows")
    handles = []
    callback = ctypes.WINFUNCTYPE(ctypes.c_bool, ctypes.c_void_p, ctypes.c_void_p)
    def visit(hwnd, _):
        owner = ctypes.c_ulong()
        ctypes.windll.user32.GetWindowThreadProcessId(ctypes.c_void_p(hwnd), ctypes.byref(owner))
        if owner.value == pid and ctypes.windll.user32.IsWindowVisible(ctypes.c_void_p(hwnd)):
            handles.append(int(hwnd))
        return True
    fn = callback(visit)
    ctypes.windll.user32.EnumWindows(fn, 0)
    return handles


def process_identity(process):
    return {"pid": process.pid, "created": process.create_time(), "exe": process.exe()}


def matching_process(psutil, identity):
    process = psutil.Process(identity["pid"])
    if process.create_time() != identity["created"] or Path(process.exe()).resolve() != Path(identity["exe"]).resolve():
        raise RuntimeError("Process identity changed or PID was reused")
    return process


def client_children_or_exited(psutil, client, identity):
    """Reconcile a client lookup race through its owned Popen handle.

    None means the exact launched child has exited. It is not evidence of a
    successful worker; terminal-report, return-code and surviving-native gates
    still run. Identity mismatch and a missing-but-live client remain errors.
    """
    try:
        return matching_process(psutil, identity).children(recursive=True)
    except psutil.NoSuchProcess:
        if client.poll() is not None:
            return None
        raise


def cleanup_owned(psutil, client_identity, native_identities):
    """Suspend the exact client, then terminate only retained exact identities."""
    cleanup, seen = [], set()
    try:
        matching_process(psutil, client_identity).suspend()
    except psutil.NoSuchProcess:
        pass
    except Exception as error:
        cleanup.append({**client_identity, "action": "client_suspend_refused", "error": str(error)})
    for identity in [*native_identities, client_identity]:
        if identity["pid"] in seen:
            continue
        seen.add(identity["pid"])
        action = dict(identity)
        try:
            process = matching_process(psutil, identity)
            process.terminate()
            try:
                process.wait(timeout=10)
            except psutil.TimeoutExpired:
                matching_process(psutil, identity).kill()
                process.wait(timeout=10)
            action["action"] = "terminated_owned_run_process"
        except psutil.NoSuchProcess:
            action["action"] = "already_exited"
        except Exception as error:
            action["error"] = str(error)
        cleanup.append(action)
    return cleanup


def worker_arguments(config, *, expected_manifest_sha256=None, nonce=None):
    """Bind a generation 3 child to this process's completed supervisor bootstrap.

    Retained snapshots are read-only; they never inherit new launch authority.
    This builds arguments only and does not provide license or launch authority.
    """
    root, manifest = config["root"], config["manifest"]
    args = [sys.executable, str(config["entrypoint"]), str(root)]
    schema = manifest.get("schema")
    if (schema != "metaclaw.hfss_bound_input_manifest/3.0" or
            manifest.get("entrypoint") != "hfss/runner.py" or manifest.get("import_root") != "hfss"):
        raise ValueError("Unsupported native construction bootstrap manifest")
    from . import batch_bootstrap as bootstrap
    expected = bootstrap._hash(expected_manifest_sha256)
    nonce = bootstrap._hash(nonce)
    if sha(config["manifest_path"]) != expected:
        raise ValueError("Native supervisor manifest differs from its dispatch binding")
    receipt = read_data(contained(root, "supervisor-bootstrap.yaml"))
    required = {"schema": "metaclaw.hfss_bound_runtime_bootstrap/3.0", "accepted": True,
        "run_id": root.name, "role": "supervisor", "nonce": nonce,
        "identity": bootstrap.current_identity(), "input_manifest_sha256": expected,
        "manifest": manifest, "verified_files": manifest["files"],
        "files_verified": len(manifest["files"]), "verified_before_local_import": True,
        "native_launched": False}
    boolean_keys = ("accepted", "verified_before_local_import", "native_launched")
    if (any(type(receipt.get(key)) is not bool for key in boolean_keys) or
            any(receipt.get(key) != value for key, value in required.items()) or
            Path(receipt.get("snapshot_root", "")).resolve() != config["runtime"] or
            Path(receipt.get("manifest_path", "")).resolve() != config["manifest_path"]):
        raise ValueError("Native supervisor lacks its exact completed pre-import bootstrap")
    for module_path in (Path(__file__).resolve(), Path(bootstrap.__file__).resolve()):
        if not module_path.is_relative_to(config["runtime"]):
            raise ValueError("Native supervisor module is outside its bound runtime")
        relative = module_path.relative_to(config["runtime"]).as_posix()
        if manifest["files"].get(relative) != sha(module_path):
            raise ValueError("Native supervisor module differs from its bound runtime")
    return args + ["--manifest-sha256", expected, "--nonce", nonce]


def run(run_root, *, expected_manifest_sha256=None, nonce=None):
    """Supervise one explicitly staged worker; never retry or re-run finished jobs."""
    # Verify staged modules before the shim imports them; the worker repeats
    # admission so a direct explicit run cannot bypass its own input binding.
    config = validate_inputs(run_root)
    reference_mode = config['manifest'].get('finite_reference') is not None
    if reference_mode:
        from .finite_dielectric_solve import validate_mode
        validate_mode(config, True)
        from .finite_dielectric_resources import limits as reference_limits
        reference_budget=reference_limits(config)
        from .finite_dielectric_resources import require_job_proof
        native_job_proof=require_job_proof(config)
        if native_job_proof is not None:
            atomic_yaml(config['root']/'supervisor-job-proof.yaml',native_job_proof)
    argv = worker_arguments(config, expected_manifest_sha256=expected_manifest_sha256, nonce=nonce)
    validate_license(config)
    root, entrypoint = config["root"], config["entrypoint"]
    if sha(entrypoint) != config["entrypoint_sha256"] or sha(config["paths"]["jobs.yaml"]) != config["manifest"]["files"]["jobs.yaml"]:
        raise RuntimeError("Entrypoint or job roster changed before client launch")
    if os.name != "nt":
        raise RuntimeError("The owned v242 supervisor requires Windows")
    if (root / "STOP").exists() or (root / "supervisor-report.yaml").exists():
        raise FileExistsError("Run is stopped or already supervised")
    import psutil
    limits = supervision_limits(len(config['jobs']), None if reference_mode else config['manifest'].get('overall_timeout_seconds'))
    if reference_mode: limits['overall_timeout_seconds']=reference_budget['overall_seconds']
    environment = dict(os.environ)
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    stdout_path, stderr_path = contained(root, "worker.stdout.log", must_exist=False), contained(root, "worker.stderr.log", must_exist=False)
    began, reason, last_phase = time.monotonic(), None, None
    phase_start, native_identities, cleanup = began, {}, []
    client = None
    identity = None
    with stdout_path.open("x", encoding="utf-8") as stdout, stderr_path.open("x", encoding="utf-8") as stderr:
        try:
            client = subprocess.Popen(argv, cwd=root, env=environment,
                                      stdout=stdout, stderr=stderr, creationflags=subprocess.CREATE_NO_WINDOW)
            identity = process_identity(psutil.Process(client.pid))
            atomic_yaml(root / "supervisor-report.yaml", {"schema": "metaclaw.construction-supervisor/2.0", "status": "running",
                        "client_pid": identity["pid"], "client_creation_time": identity["created"], "limits": limits})
            while client.poll() is None:
                children = client_children_or_exited(psutil, client, identity)
                if children is None:
                    break
                # Capture startup ownership even while CreateAedtApplication is
                # blocked and the worker has not yet written its complete lease.
                for child in children:
                    try:
                        if child.name().casefold() == "ansysedt.exe" and Path(child.exe()).resolve() == AEDT_EXE.resolve():
                            native_identities.setdefault(child.pid, process_identity(child))
                    except psutil.NoSuchProcess:
                        continue
                report = safe_read(root / "native-report.yaml")
                if report:
                    phase = (report.get("phase_sequence"), report.get("phase"), (report.get("current_job") or {}).get("index"))
                    if phase != last_phase:
                        last_phase, phase_start = phase, time.monotonic()
                    lease = report.get("lease") or safe_read(root / "lease.yaml")
                    if lease:
                        candidate = {"pid": lease["pid"], "created": lease["creation_time"], "exe": lease["executable"]}
                        if lease.get("runner_pid") != client.pid or lease.get("runner_creation_time") != identity["created"]:
                            raise RuntimeError("Native lease is not bound to this exact client")
                        if candidate["pid"] not in native_identities or native_identities[candidate["pid"]] != candidate:
                            raise RuntimeError("Native lease is outside captured client ancestry")
                    if report.get("phase") not in {"owned_desktop_release", "finished"}:
                        for native in native_identities.values():
                            matching_process(psutil, native)
                            if visible_owned_windows(native["pid"]):
                                reason = "unexpected_visible_native_window"
                                break
                if reason:
                    break
                if (root / "STOP").exists():
                    reason = "coordinator_stop_requested"
                    break
                phase_limit = (reference_budget['analyze_seconds'] if reference_mode and report and report.get('phase') == 'finite_reference_analyze_bounded'
                               else limits['phase_timeout_seconds'])
                if time.monotonic() - phase_start > phase_limit:
                    reason = "finite_reference_analyze_timeout_"+str(phase_limit)+"_seconds" if reference_mode and phase_limit != 120 else "phase_timeout_120_seconds"
                    break
                if time.monotonic() - began > limits["overall_timeout_seconds"]:
                    reason = "batch_overall_timeout"
                    break
                time.sleep(limits["poll_seconds"])
        except BaseException as error:
            reason = "supervisor_error:" + type(error).__name__ + ":" + str(error)
        finally:
            if client is not None and identity is not None:
                final_report = safe_read(root / "native-report.yaml")
                if reason is None and client.poll() != 0:
                    reason = "client_exited_with_nonzero_status"
                if reason is None and (not final_report or final_report.get("phase") != "finished"):
                    reason = "client_exited_without_terminal_report"
                if reason is None:
                    for native in native_identities.values():
                        try:
                            matching_process(psutil, native)
                        except psutil.NoSuchProcess:
                            continue
                        reason = "owned_native_survived_client_exit"
                        break
                if reason:
                    stop = contained(root, "STOP", must_exist=False)
                    if not stop.exists():
                        stop.write_text(reason, encoding="utf-8")
                    cleanup = cleanup_owned(psutil, identity, list(native_identities.values()))
                    stopped = safe_read(root / "native-report.yaml")
                    if stopped:
                        stopped.update(status="supervisor_stopped", interrupted_phase=stopped.get("phase"), phase="finished",
                                       supervisor_stop_reason=reason, cleanup=cleanup, updated_utc=datetime.now(timezone.utc).isoformat())
                        if stopped.get("jobs") and stopped["jobs"][-1].get("status") == "building":
                            stopped["jobs"][-1]["status"] = "interrupted_not_verified"
                        atomic_yaml(root / "native-report.yaml", stopped)
                client.wait(timeout=10)
    evidence = {"schema": "metaclaw.construction-supervisor/2.0", "status": "finished", "client_pid": client.pid if client else None,
                "client_creation_time": identity["created"] if identity else None, "reason": reason,
                "returncode": client.returncode if client else None, "elapsed_seconds": time.monotonic() - began,
                "finished_utc": datetime.now(timezone.utc).isoformat(), "limits": limits, "cleanup": cleanup,
                "native_identities": list(native_identities.values())}
    atomic_yaml(root / "supervisor-report.yaml", evidence)
    return evidence


def run_preflight(run_root, *, expected_manifest_sha256, nonce):
    """Supervise an explicitly frozen filesystem-only Floquet rehearsal.

    No license gate or native launcher is used. This separate entrypoint keeps
    the existing licensed native supervisor's admission behavior unchanged.
    """
    from . import batch_bootstrap as bootstrap, floquet_batch
    from .batch_worker import verify_module_bindings
    config=validate_inputs(run_root);verify_module_bindings(config)
    root=config['root'];manifest=config['manifest']
    bootstrap._hash(nonce)
    if (manifest.get('preflight_only_snapshot') is not True or manifest.get('purpose')!=floquet_batch.PURPOSE or
        sha(config['manifest_path'])!=bootstrap._hash(expected_manifest_sha256)):
        raise ValueError('Explicit hash-bound preflight-only snapshot required')
    if os.name!='nt':raise RuntimeError('The contained preflight supervisor requires Windows')
    if any((root/name).exists() for name in ('supervisor-report.yaml','preflight-report.yaml','STOP')):
        raise FileExistsError('Preflight rehearsal already attempted or stopped')
    import psutil
    limits=supervision_limits(len(config['jobs']),manifest.get('overall_timeout_seconds'))
    work_members=floquet_batch.progress_members(config)
    environment={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','PYTHONNOUSERSITE':'1'}
    environment.pop('PYTHONPATH',None)
    argv=[sys.executable,'-B',str(config['entrypoint']),str(root),'--manifest-sha256',expected_manifest_sha256,
          '--nonce',nonce,'--preflight-only']
    began=time.monotonic();phase_start=began;reason=None;client=None;identity=None;cleanup=[]
    observed={};previous={'worker-bootstrap-progress.yaml':None,'worker-preflight-progress.yaml':None}
    with (root/'worker.stdout.log').open('x',encoding='utf-8') as out,(root/'worker.stderr.log').open('x',encoding='utf-8') as err:
        try:
            # CREATE_NO_WINDOW still creates a conhost descendant on this host.
            # A detached, redirected Python worker needs no console at all; keep
            # the strict rejection of every descendant in this no-native route.
            client=subprocess.Popen(argv,cwd=root,env=environment,stdout=out,stderr=err,
                                    creationflags=subprocess.DETACHED_PROCESS)
            identity=process_identity(psutil.Process(client.pid))
            binding={'run_id':root.name,'role':'worker','manifest_sha256':expected_manifest_sha256,
                     'nonce':nonce,'pid':client.pid}
            def assert_child(raw):
                process=matching_process(psutil,identity)
                return (raw['pid']==process.pid and
                        abs(raw['creation_time_ns']-process.create_time()*1e9)<1e5 and
                        Path(raw['executable']).resolve()==Path(process.exe()).resolve())
            atomic_yaml(root/'supervisor-report.yaml',{'schema':'metaclaw.floquet-preflight-supervisor/1',
                'status':'running','client':identity,'manifest_sha256':expected_manifest_sha256,'nonce':nonce,
                'native_launched':False,'license_probed':False,'limits':limits})
            while client.poll() is None:
                children=client_children_or_exited(psutil,client,identity)
                if children is None:break
                for child in children:
                    try:observed[child.pid]=process_identity(child)
                    except psutil.NoSuchProcess:continue
                if observed:
                    reason='unexpected_descendant_during_filesystem_preflight';break
                try:
                    for name,members in (('worker-bootstrap-progress.yaml',tuple(manifest['files'])),
                                         ('worker-preflight-progress.yaml',work_members)):
                        record=safe_read(root/name)
                        if record is not None and bootstrap.progress_advanced(record,binding=binding,members=members,
                                assert_process=assert_child,previous=previous[name]):
                            previous[name]=record;phase_start=time.monotonic()
                except psutil.NoSuchProcess:
                    if client.poll() is not None:break
                    raise
                if (root/'STOP').exists():reason='coordinator_stop_requested';break
                if time.monotonic()-phase_start>limits['phase_timeout_seconds']:
                    reason='preflight_progress_stalled_120_seconds';break
                if time.monotonic()-began>limits['overall_timeout_seconds']:
                    reason='preflight_overall_timeout';break
                time.sleep(limits['poll_seconds'])
            final=safe_read(root/'preflight-report.yaml')
            boot=safe_read(root/'worker-bootstrap.yaml')
            if reason is None and client.poll()!=0:reason='preflight_client_nonzero_exit'
            if reason is None and (not boot or boot.get('accepted') is not True or
                boot.get('schema')!='metaclaw.hfss_bound_runtime_bootstrap/3.0' or
                boot.get('input_manifest_sha256')!=expected_manifest_sha256 or boot.get('nonce')!=nonce or
                boot.get('role')!='worker' or boot.get('manifest')!=manifest or
                boot.get('verified_files')!=manifest['files'] or boot.get('native_launched') is not False or
                boot.get('verified_before_local_import') is not True):
                reason='preflight_bootstrap_terminal_binding_failed'
            if reason is None:
                who=bootstrap._identity(boot['identity'])
                if (who['pid']!=identity['pid'] or abs(who['creation_time_ns']-identity['created']*1e9)>=1e5 or
                    Path(who['executable']).resolve()!=Path(identity['exe']).resolve()):
                    reason='preflight_bootstrap_child_identity_failed'
            if reason is None and (not final or final.get('status')!='preflight_verified' or
                final.get('input_manifest_sha256')!=expected_manifest_sha256 or
                final.get('runner_sha256')!=config['entrypoint_sha256'] or
                final.get('project_count')!=len(config['jobs']) or
                final.get('native_launched') is not False or final.get('license_probed') is not False or
                final.get('release') is not None or final.get('native_ports_observed') is not False or
                final.get('training_admitted') is not False):
                reason='preflight_terminal_binding_failed'
        except BaseException as error:
            reason='preflight_supervisor_error:'+type(error).__name__+': '+str(error)
        finally:
            if reason and client is not None and identity is not None:
                stop=root/'STOP'
                if not stop.exists():stop.write_text(reason,encoding='utf-8')
                cleanup=cleanup_owned(psutil,identity,list(observed.values()))
            if client is not None:client.wait(timeout=10)
    result={'schema':'metaclaw.floquet-preflight-supervisor/1','status':'finished',
        'reason':reason,'returncode':client.returncode if client else None,'client':identity,
        'manifest_sha256':expected_manifest_sha256,'nonce':nonce,'elapsed_seconds':time.monotonic()-began,
        'last_progress':previous,'limits':limits,'observed_descendants':list(observed.values()),'cleanup':cleanup,
        'native_launched':None if observed else False,'license_probed':None if observed else False,
        'native_execution_authorized':False,'training_admitted':False}
    atomic_yaml(root/'supervisor-report.yaml',result)
    return result
