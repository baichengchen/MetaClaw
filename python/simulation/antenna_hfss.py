"""Antenna Studio facade over the existing managed canonical HFSS runtime.

No preset routing, remote process, live-session attachment or analytical fallback.
The caller owns its controller thread; the managed host owns its private Job.
"""
from __future__ import annotations

from datetime import datetime, timezone
import json
from metaclaw_core import yaml_io
import os
from pathlib import Path
import sys
import threading
import time

from metaclaw_core.antenna_scene import (
    validate_scene, validate_candidate, validate_result, validate_hfss_setup, default_hfss_setup,
)
from .simir.antenna_scene import build_antenna_scene, unsupported_antenna_physics, validate_hfss_numerics


def _cancelled(cancellation):
    if cancellation is not None and cancellation.is_set():
        raise InterruptedError("Antenna HFSS evaluation cancelled")


def _write(path, value):
    if Path(path).suffix != '.yaml':
        raise ValueError('New antenna records require YAML')
    yaml_io.write_yaml(path, value)


def _timeout(settings):
    seconds = settings.get("native_timeout_seconds", 3600)
    if type(seconds) not in (int, float) or not 60 <= seconds <= 7200:
        raise ValueError("HFSS native_timeout_seconds must be60..7200")
    return seconds


def _api_provenance(native, report, recovering):
    """Compact, validated canonical HFSS API provenance for the shared result.

    The full reply stays in ``hfss-execution.yaml``. Only a completed reply that
    names this native run, the request's operation and owner, and the antenna
    production role is published; nothing here adds timing or qualification.
    """
    from metaclaw_solvers.hfss.protocol import ExecutionKind, NativeStatus, Operation, Reply
    from metaclaw_solvers.hfss.selection import ROLES
    raw = native.get("hfss_api_reply")
    if not isinstance(raw, dict):
        raise ValueError("Managed antenna result has no canonical HFSS API reply")
    reply = Reply.from_mapping(raw)
    if reply.native_status is not NativeStatus.COMPLETED or reply.error is not None:
        raise RuntimeError("Canonical HFSS API reports " + reply.native_status.value + "; the result is not published")
    expected = ((Operation.EXTRACT, ExecutionKind.EXTRACTION_ONLY) if recovering
                else (Operation.SOLVE_FRESH, ExecutionKind.FRESH_SOLVE))
    if (reply.operation, reply.execution_kind) != expected:
        raise ValueError("Canonical HFSS API operation or execution kind differs from this antenna request")
    if reply.run_id != native["execution_id"]:
        raise ValueError("Canonical HFSS API run differs from the native execution")
    if recovering:
        if reply.solve_id is not None or reply.original_solve_id != report["construction"].get("original_native_run_id"):
            raise ValueError("Canonical HFSS API original solve differs from the retained analysis owner")
    elif reply.solve_id != native["execution_id"] or reply.original_solve_id is not None:
        raise ValueError("Canonical HFSS API fresh solve owner differs from the native execution")
    role = "production_complex_rf"
    if reply.production_export_role != role or "antenna_scene" not in ROLES[role].families:
        raise ValueError("Canonical HFSS API reply does not designate the antenna production RF")
    summary = {"schema": reply.schema, "request_id": reply.request_id, "operation": reply.operation.value,
               "execution_kind": reply.execution_kind.value, "native_status": reply.native_status.value,
               "run_id": reply.run_id, "solve_id": reply.solve_id, "original_solve_id": reply.original_solve_id,
               "production_export_role": reply.production_export_role}
    if recovering:
        # A retained export may also own declared auxiliary Analyze calls; they
        # are counted here so the extraction-only label never hides them.
        ownership = (reply.payload or {}).get("execution_ownership")
        calls = ownership.get("fresh_auxiliary_analyze_calls") if isinstance(ownership, dict) else None
        if type(calls) is not int or calls < 0:
            raise ValueError("Canonical HFSS API extraction lacks its auxiliary ownership classification")
        summary["auxiliary_fresh_analyze_calls"] = calls
    return summary


class HfssAntennaAdapter:
    solver = "ansys_pyaedt"

    def capabilities(self, scene, settings):
        scene = validate_scene(scene)
        timeout = _timeout(settings)
        setup = (validate_hfss_setup(settings['hfss_setup'], frequencies_hz=scene['frequencies_hz'])
                 if 'hfss_setup' in settings else default_hfss_setup(scene['frequencies_hz']))
        numerics = validate_hfss_numerics(settings.get('hfss_numerics', {}))
        isolated = numerics.get('execution_policy') == 'isolated_readonly_dso_v1'
        from metaclaw_hfss.runtime import design_host, managed_runtime
        from .hfss_license_gate import CANONICAL_AEDT_EXECUTABLE
        requirements = unsupported_antenna_physics(scene)
        if os.name != "nt":
            requirements.append("Managed HFSS requires Windows")
        if not CANONICAL_AEDT_EXECUTABLE.is_file():
            requirements.append("Configured AEDT2024.2 executable is absent")
        if not managed_runtime.registration_path(design_host.REPO).is_file():
            requirements.append("Managed HFSS Python registration is absent; install or repair the runtime")
        return {"solver": self.solver, "ready": not requirements, "requirements": requirements,
            "analysis": {"solution_type": "Driven Modal", "hfss_setup": setup, "sweep_type": "Discrete"},
            "limits": ["One finite open antenna, explicit finite-conductivity solids with declared volume or material-derived surface-impedance treatment, or historical ideal PEC; scalar dielectric and magnetic boxes and one 50-ohm lumped port; finite conductors support one explicit Thevenin voltage source with retained incident-power conversion; other independent sources and explicit exterior faces are unsupported",
                       "Adaptive tetrahedral FEM; local length at most one tenth of shortest dielectric wavelength and half the smaller in-plane object extent; no global copper-thickness mesh",
                       "Common Yee mesh and PML cell count are retained in the input but are not claimed as HFSS discretization",
                       "Fresh executable/profile, license, source, owned native session and resource admission run before every candidate",
                       "Sampled complex matching does not establish radiation efficiency, realized gain or fabrication performance"],
            "resource": {"tasks": None if isolated else 1, "cpu_cores": None if isolated else 4, "gpu_count": None if isolated else 0,
                         "allocation_policy": "unchanged native configuration; actual profile required" if isolated else "exclusive P0 four-core configuration",
                         "native_timeout_seconds": timeout,
                         "timeout_scope": "native execution; managed preparation has its separately retained phase budget"}}

    def prepare(self, scene, settings, output_dir, emit, cancellation):
        _cancelled(cancellation)
        scene = validate_scene(scene)
        readiness = self.capabilities(scene, settings)
        if not readiness["ready"]:
            raise RuntimeError("; ".join(readiness["requirements"]))
        root = Path(output_dir).resolve()
        root.mkdir(parents=True, exist_ok=True)
        _write(root/"hfss-preparation.yaml", {"scene": scene, "solver": self.solver, "capabilities": readiness,
            "native_execution_started": False, "matrix_reuse": False,
            "meaning": "Source validated; each candidate is compiled and admitted as a fresh managed native solve"})
        emit({"phase": "prepared", "solver": self.solver, "message": "HFSS scene validated; native gates are checked for each candidate"})
        return readiness

    def evaluate(self, scene, candidate, settings, output_dir, emit, cancellation):
        _cancelled(cancellation)
        scene = validate_scene(scene)
        candidate = validate_candidate(scene, candidate)
        timeout = _timeout(settings)
        root = Path(output_dir).resolve()
        root.mkdir(parents=True, exist_ok=True)
        request = {"scene": scene, "candidate": candidate}
        if 'hfss_setup' in settings:
            request['hfss_setup'] = validate_hfss_setup(settings['hfss_setup'], frequencies_hz=scene['frequencies_hz'])
        if 'hfss_numerics' in settings:
            request['hfss_numerics'] = validate_hfss_numerics(settings['hfss_numerics'])
        if 'hfss_transitions' in settings:
            request['hfss_transitions'] = settings['hfss_transitions']
        compiled = build_antenna_scene(request,
            created_at=datetime.now(timezone.utc).isoformat(timespec="milliseconds"))
        _write(root/"hfss-input.yaml", compiled["simir"])
        _write(root/"hfss-object-mapping.yaml", compiled["object_mapping"])
        if any(row.get('constitutive_model') == 'finite_conductivity' for row in scene['conductors']):
            from .adapters.hfss_construction.antenna_isolation import environment_receipt
            _write(root/'hfss-environment.yaml', environment_receipt(root/'native'))
        _cancelled(cancellation)
        from metaclaw_hfss.runtime import design_host
        began = time.monotonic()
        native = design_host.run_registered_or_pinned(compiled["simir"], root/"native", allow_launch=True,
            timeout_seconds=timeout, cancellation=cancellation,
            log=lambda message: emit({"phase": "native_log", "solver": self.solver, "message": message}),
            progress=lambda value: emit({"solver": self.solver, **value}))
        from metaclaw_solvers.hfss.result_transport import execution_record
        _write(root/"hfss-execution.yaml", execution_record(native))
        _cancelled(cancellation)
        recovering = 'retained_export' in request.get('hfss_numerics', {})
        native_operation_verified = native.get('retained_solution_export_verified' if recovering else 'solver_execution_verified') is True
        if not (native.get("success") is True and native_operation_verified
                and native.get("artifact_integrity_observed") is True):
            raise RuntimeError("Managed antenna HFSS failed: " + str(native.get("message", "unverified native result")))
        rf = native.get("antenna_rf")
        if not isinstance(rf, dict) or rf.get("schema") != "metaclaw.hfss-antenna-complex-rf/1":
            raise ValueError("Managed antenna result has no sealed native complex RF")
        if rf.get("scene") != scene or rf.get("candidate") != candidate:
            raise ValueError("Managed native RF scene/candidate binding differs")
        report = native["native_report"]
        api = _api_provenance(native, report, recovering)
        result = {"scene": scene, "candidate": candidate, "solver": self.solver,
            "frequencies_hz": rf["frequencies_hz"], "s11": rf["s11"], "impedance_ohm": rf["impedance_ohm"],
            "reference_ohm": rf["reference_ohm"],
            "evidence": {"native_run_id": native["execution_id"], "execution": "completed",
                'operation': 'retained_solution_export_only' if recovering else 'fresh_native_solve',
                'fresh_solve_performed': not recovering,
                'original_native_run_id': report['construction'].get('original_native_run_id') if recovering else None,
                "convergence": native.get("convergence_verified") is True,
                "convergence_details": [row.get("convergence") for row in report.get("setups", [])],
                "scientific_validation_verified": False, "native_report": native["paths"]["native_report"],
                "native_solution": rf["solution"], "native_expressions": rf["native_expressions"],
                "artifact_integrity_verified": True, "owned_process_release_verified": native["host_execution"].get("process_release_verified") is True,
                "host_resource_closure": report.get("readonly_resource_closure", report.get("host_p0_closure"))},
            "resources": {"elapsed_seconds": time.monotonic()-began, "native_elapsed_seconds": report.get("elapsed_seconds"),
                "timing_scope": {"schema": "metaclaw.antenna-hfss-timing-scope/1",
                    "elapsed_seconds": {"metric": "adapter_dispatch_interval", "unit": "seconds", "clock": "time.monotonic",
                        "complete_request_to_verified_output": False,
                        "start": "Immediately before managed host dispatch",
                        "stop": "After managed return, execution receipt write, RF binding and API provenance checks; before final result validation",
                        "excluded": ["Separate prepare call", "Adapter input admission and SimIR compilation",
                            "Input, object mapping and environment receipt writes", "Final result validation and power normalization",
                            "Final antenna-result serialization", "Caller delivery and structural verification"],
                        "native_run_id": native["execution_id"], "execution_kind": api["execution_kind"]},
                    "native_elapsed_seconds": {"metric": "native_report_interval", "unit": "seconds",
                        "complete_request_to_verified_output": False,
                        "source": "native_report.elapsed_seconds", "native_report": native["paths"]["native_report"],
                        "scope": "Original native report timer; not a complete coordinator interval or an isolated solve-stage timer"}},
                "requested_cores": None if report.get('readonly_resource_closure') else 4,
                "requested_gpus": None if report.get('readonly_resource_closure') else 0,
                "native_resource_reports": [row.get("resource_solve") for row in report.get("setups", [])],
                "managed_host": str(root/"native-host"), "native_timeout_seconds": timeout}}
        result = validate_result(scene, candidate, self.solver, result)
        if recovering:
            original = result['evidence']['original_native_run_id']
            if not isinstance(original,str) or not original:
                raise ValueError('Retained solution export is missing its original analysis owner')
            result['evidence']['analysis_owner'] = {'native_run_id':original,
                'operation':'fresh_native_solve'}
            result['evidence']['extraction_execution'] = {'native_run_id':native['execution_id'],
                'operation':'retained_solution_export_only','fresh_solve_performed':False}
        result['evidence']['hfss_api'] = api
        if any(row.get('constitutive_model') == 'finite_conductivity' for row in scene['conductors']):
            if not isinstance(rf.get('power'), dict):
                raise ValueError('Finite copper native result is missing mandatory independent power integrals')
            result['power'] = rf['power']
            from metaclaw_core.antenna_power_response import from_harmonic
            result['power_response'] = from_harmonic(rf['power'],rf['frequencies_hz'])
            result['evidence']['power_readback'] = report.get('native_reopen', {}).get('antenna_power')
            if report.get('resident_fresh'):
                result['resident_fresh'] = report['resident_fresh']
            if report.get('fixed_geometry_transitions'):
                result['fixed_geometry_transitions'] = report['fixed_geometry_transitions']
        _write(root/"antenna-result.yaml", result)
        return result


VERIFICATION_PROTOCOL = "metaclaw.antenna-hfss-verification-worker/1"
VERIFICATION_PHASES = (
    "preflight_license", "construction", "adaptive_solve",
    "discrete_sweep", "result_verification",
)
_MANAGED_VERIFICATION_PHASES = {
    "native_start": "construction",
    "native_build": "construction",
    "native_readback": "construction",
    # The managed host reports adaptive analysis and its sweep as one operation.
    "native_solve": "adaptive_solve",
    "native_exports": "result_verification",
    "terminal_check": "result_verification",
}


def _native_phase(value):
    native_phase = value.get("phase") if isinstance(value, dict) else None
    if not isinstance(native_phase, str):
        return None
    if value.get("schema") == "metaclaw.hfss-progress/2":
        return _MANAGED_VERIFICATION_PHASES.get(native_phase)
    # Preserve the phase hints emitted by adapters without managed progress records.
    label = native_phase.lower()
    if "adaptive" in label or "analy" in label:
        return "adaptive_solve"
    if "sweep" in label:
        return "discrete_sweep"
    return None


def _validate_verification_source(scene, candidate):
    """Admit the selected planar PEC geometry for the paired Studio worker."""
    scene = validate_scene(scene)
    candidate = validate_candidate(scene, candidate)
    aperture = scene["ports"][0]["sheet_bounds_m"]
    normal = next(axis for axis in (0, 2, 4) if aperture[axis] == aperture[axis + 1])
    plane = aperture[normal]
    selected = set(candidate["conductor_ids"])
    for conductor in scene["conductors"]:
        if conductor["role"] == "fixed" or conductor["id"] in selected:
            bounds = conductor["bounds_m"]
            if conductor["kind"] != "sheet" or bounds[normal] != plane or bounds[normal + 1] != plane:
                raise ValueError("HFSS verification requires selected PEC sheets coplanar with the lumped port")
    boards = scene["dielectrics"]
    if len(boards) != 1 or plane not in boards[0]["bounds_m"][normal:normal + 2]:
        raise ValueError("HFSS verification requires one dielectric substrate with a face at the conductor plane")
    return scene, candidate


def verification_worker(stdin, stdout, adapter=None) -> int:
    output_lock = threading.Lock()
    job_id = None

    def write(value):
        with output_lock:
            try:
                line = json.dumps(value, default=str, allow_nan=False)
            except ValueError:
                line = json.dumps({"event": "failed", "job_id": job_id,
                                   "error": "non-finite value in worker output"})
            stdout.write(line + "\n")
            stdout.flush()

    def event(name, **fields):
        write({"event": name, "job_id": job_id, **fields})

    write({"event": "ready", "protocol": VERIFICATION_PROTOCOL, "pid": os.getpid()})
    try:
        request = json.loads(stdin.readline())
        if not isinstance(request, dict):
            raise ValueError("evaluate request must be an object")
        if isinstance(request.get("job_id"), str):
            job_id = request["job_id"]
        if (request.get("command") != "evaluate"
                or request.get("protocol") != VERIFICATION_PROTOCOL
                or job_id is None
                or not isinstance(request.get("output_dir"), str)
                or any(not isinstance(request.get(key), dict)
                       for key in ("scene", "candidate", "settings"))):
            raise ValueError("invalid evaluate command, protocol, or fields")
    except ValueError as error:
        event("failed", error=f"worker protocol refused: {error}"[:4096])
        return 2

    cancellation = threading.Event()

    def watch_stdin():
        while True:
            line = stdin.readline()
            if not line:
                cancellation.set()
                return
            try:
                command = json.loads(line)
            except ValueError:
                continue
            if (isinstance(command, dict) and command.get("command") == "cancel"
                    and command.get("job_id") == job_id):
                cancellation.set()

    threading.Thread(target=watch_stdin, daemon=True).start()
    last_phase = -1

    def phase(name):
        nonlocal last_phase
        index = VERIFICATION_PHASES.index(name)
        if index > last_phase:
            last_phase = index
            event("phase", phase=name)

    def emit(value):
        name = _native_phase(value)
        if name in ("adaptive_solve", "discrete_sweep"):
            phase("construction")
        if name is not None:
            phase(name)
        event("native_progress", value=value)

    previous_stdout = sys.stdout
    sys.stdout = sys.stderr
    try:
        phase("preflight_license")
        scene, candidate, settings = (request[key] for key in ("scene", "candidate", "settings"))
        if adapter is None:
            scene, candidate = _validate_verification_source(scene, candidate)
            adapter = HfssAntennaAdapter()
        ready = adapter.capabilities(scene, settings)
        if not ready["ready"]:
            event("failed", error="; ".join(ready["requirements"]), stage="preflight_license")
            return 0
        result = adapter.evaluate(scene, candidate, settings, request["output_dir"], emit, cancellation)
        phase("result_verification")
        event("succeeded", result=result)
    except InterruptedError:
        event("cancelled")
    except Exception as error:
        event("failed", error=f"{type(error).__name__}: {error}"[:4096])
    finally:
        sys.stdout = previous_stdout
    return 0


if __name__ == "__main__" and "--verification-worker" in sys.argv[1:]:
    # The Rust host writes UTF-8, even when Windows defaults a redirected pipe to an ANSI code page.
    sys.stdin.reconfigure(encoding="utf-8")
    raise SystemExit(verification_worker(sys.stdin, sys.stdout))
