from __future__ import annotations

import inspect
import logging
import os
import queue
import re
import subprocess
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import modules.pyaedt_integration as backend
from modules.hfss_transport_gate import (
    HfssTransportGateError,
    require_hfss_transport_compatible,
)
from modules.skill_profiles import is_hfss_skill_profile, load_skill_profiles


ROOT = Path(__file__).resolve().parent
SKILLS_DIR = ROOT / "skills"
RESULTS_DIR = ROOT / "results"
REPORTS_DIR = RESULTS_DIR / "reports"
HFSS_PROJECTS_DIR = RESULTS_DIR / "hfss_projects"
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
HFSS_PROJECTS_DIR.mkdir(parents=True, exist_ok=True)

SUBSTRATE_OPTIONS = [
    "FR4_epoxy",
    "Rogers RT/duroid 5880 (tm)",
    "silicon",
    "alumina",
    "ABS",
    "PLA",
    "Nylon",
    "PETG",
    "PP",
    "COP_Zeonor",
    "COC_TOPAS",
    "HP PA 12",
    "HP 3D HR PA 12",
]
METAL_OPTIONS = ["copper", "aluminum", "silver", "gold", "pec"]
DEFAULT_UI_PARAMS = {
    "pattern_type": "millimirror",
    "cell_width": 2.5,
    "cell_height": 2.5,
    "substrate_er": 2.57,
    "substrate_thickness": 1.0,
    "frequency_ghz": 60.0,
    "substrate_material": "PLA",
    "metal_material": "copper",
}
S_PARAMETER_CANDIDATES: Dict[str, List[str]] = {
    "S11": [
        "S(FloquetPort1:1,FloquetPort1:1)",
        "S(Port1,Port1)",
        "S(1,1)",
    ],
    "S12": [
        "S(FloquetPort1:1,FloquetPort2:1)",
        "S(Port1,Port2)",
        "S(1,2)",
    ],
    "S21": [
        "S(FloquetPort2:1,FloquetPort1:1)",
        "S(Port2,Port1)",
        "S(2,1)",
    ],
    "S22": [
        "S(FloquetPort2:1,FloquetPort2:1)",
        "S(Port2,Port2)",
        "S(2,2)",
    ],
}
SETUP_CANDIDATES = ["Setup1 : Sweep1", "Setup1:Sweep1", "Setup1"]

logger = logging.getLogger(__name__)
DEFAULT_GRPC_PORT = 8927


def _env_timeout(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None:
        return default
    try:
        value = int(float(raw))
    except (TypeError, ValueError):
        return default
    return max(1, value)


HFSS_START_TIMEOUT_SEC = _env_timeout("METACLAW_HFSS_START_TIMEOUT_SEC", 420)
HFSS_MODEL_ATTACH_TIMEOUT_SEC = _env_timeout("METACLAW_HFSS_MODEL_ATTACH_TIMEOUT_SEC", 180)
HFSS_MODEL_ATTACH_RETRY_SEC = 1
HFSS_ATTACH_HEARTBEAT_SEC = 15
HFSS_MODEL_BUILD_TIMEOUT_SEC = _env_timeout("METACLAW_HFSS_MODEL_BUILD_TIMEOUT_SEC", 180)
HFSS_MODEL_BUILD_HEARTBEAT_SEC = 15
HFSS_SIMULATION_TIMEOUT_SEC = _env_timeout("METACLAW_HFSS_SIMULATION_TIMEOUT_SEC", 900)
HFSS_SIMULATION_HEARTBEAT_SEC = 15
HFSS_REPORT_TIMEOUT_SEC = _env_timeout("METACLAW_HFSS_REPORT_TIMEOUT_SEC", 180)
HFSS_REPORT_HEARTBEAT_SEC = 5
HFSS_GRPC_DISCOVERY_POLL_SEC = 0.5
HFSS_GRPC_FALLBACK_ACCEPT_SEC = 4
HFSS_CLOSE_LOCK_TIMEOUT_SEC = 2
HFSS_CLOSE_HANDLE_TIMEOUT_SEC = _env_timeout("METACLAW_HFSS_CLOSE_TIMEOUT_SEC", 15)

# Python cannot safely terminate a blocked COM/gRPC worker thread. After a
# watchdog timeout, prohibit every replacement modeler from launching another
# AEDT session until that exact worker reports completion. This prevents a
# late worker from rebinding module-global PyAEDT handles into a new session.
_TIMED_OUT_HFSS_CALLS_LOCK = threading.RLock()
_TIMED_OUT_HFSS_CALL_EVENTS: set[threading.Event] = set()


def _register_timed_out_hfss_call(finished: threading.Event) -> None:
    with _TIMED_OUT_HFSS_CALLS_LOCK:
        _TIMED_OUT_HFSS_CALL_EVENTS.add(finished)


def _timed_out_hfss_call_barrier_status() -> tuple[int, int]:
    """Return ``(active, completed_removed)`` for quarantined workers."""

    with _TIMED_OUT_HFSS_CALLS_LOCK:
        completed = {
            finished for finished in _TIMED_OUT_HFSS_CALL_EVENTS if finished.is_set()
        }
        _TIMED_OUT_HFSS_CALL_EVENTS.difference_update(completed)
        return len(_TIMED_OUT_HFSS_CALL_EVENTS), len(completed)


def active_timed_out_hfss_call_count() -> int:
    """Return workers still running after a watchdog timeout without mutation."""

    with _TIMED_OUT_HFSS_CALLS_LOCK:
        return sum(
            1 for finished in _TIMED_OUT_HFSS_CALL_EVENTS if not finished.is_set()
        )


@dataclass
class SessionState:
    hfss_running: bool = False
    session_owned: bool = False
    owned_pid: Optional[int] = None
    owned_process_create_time: Optional[float] = None
    owned_process_executable: Optional[str] = None
    grpc_port: Optional[int] = None
    project_file: Optional[str] = None
    design_name: Optional[str] = None
    skill_key: Optional[str] = None
    skill_label: Optional[str] = None
    params: Dict[str, Any] = field(default_factory=dict)
    simulation_started: bool = False
    simulation_finished: bool = False
    reports_generated: bool = False
    last_report_file: Optional[str] = None
    last_report_dir: Optional[str] = None
    last_result: Optional[Dict[str, Any]] = None


def _capture_process_identity(process_id: Optional[int]) -> Optional[Dict[str, Any]]:
    """Capture stable PID identity fields used to prevent PID-reuse kills."""
    return backend._capture_aedt_process_identity(int(process_id or 0))


def _same_process_identity(expected: Dict[str, Any], observed: Dict[str, Any]) -> bool:
    return backend._same_aedt_process_identity(expected, observed)


class HFSSModeler:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._skills = self._load_skills()
        self._state = SessionState(params=self.default_params())
        self._desktop = None
        self._hfss = None
        self._owned_process: Optional[subprocess.Popen] = None
        self._hfss_worker_lock = threading.Lock()
        self._hfss_worker_queue: Optional[queue.Queue] = None
        self._hfss_worker_thread: Optional[threading.Thread] = None
        self._hfss_worker_generation = 0

    def _load_skills(self) -> Dict[str, Dict[str, Any]]:
        skills: Dict[str, Dict[str, Any]] = {}
        catalog = load_skill_profiles(SKILLS_DIR)
        for key, profile in sorted(catalog.items()):
            if not is_hfss_skill_profile(profile):
                continue
            data = dict(profile)
            data["skill_file"] = str(SKILLS_DIR / f"{key}.yaml")
            skills[key] = data
        if not skills:
            raise RuntimeError(f"No direct HFSS skill profiles found in {SKILLS_DIR}")
        return skills

    @staticmethod
    def _production_gate_error(skill: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        status = str(skill.get("status") or "missing").strip().lower()
        implemented = skill.get("implemented") is True
        ui_enabled = skill.get("ui_enabled") is True
        if status == "production" and implemented and ui_enabled:
            return None
        key = str(skill.get("key") or "unknown")
        return {
            "success": False,
            "error_code": "hfss_skill_not_production",
            "error": (
                f"HFSS skill '{key}' cannot launch: status={status!r}, "
                f"implemented={implemented}, ui_enabled={ui_enabled}. "
                "Only validated production skills may start an HFSS modeling session."
            ),
            "skill_key": key,
            "skill_status": status,
            "implemented": implemented,
            "ui_enabled": ui_enabled,
        }

    def list_skills(self) -> List[Dict[str, Any]]:
        return [
            self._serialize_skill(self._skills[key])
            for key in self._skills
            if self._is_ui_skill(self._skills[key])
        ]

    def list_all_skills(self) -> List[Dict[str, Any]]:
        return [self._serialize_skill(self._skills[key]) for key in self._skills]

    def _is_ui_skill(self, skill: Dict[str, Any]) -> bool:
        return skill.get("implemented") is True and skill.get("ui_enabled") is True

    def _serialize_skill(self, skill: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "key": skill["key"],
            "label": skill.get("label", skill["key"]),
            "engine": "hfss",
            "description": skill.get("description", ""),
            "paper_file": skill.get("paper_file", ""),
            "hfss_pattern": skill.get("hfss_pattern"),
            "hfss": dict(skill.get("hfss", {})),
            "defaults": dict(skill.get("defaults", {})),
            "implemented": bool(skill.get("implemented", True)),
            "ui_enabled": self._is_ui_skill(skill),
        }

    def default_params(self, skill_key: Optional[str] = None) -> Dict[str, Any]:
        ui_skills = [key for key, skill in self._skills.items() if self._is_ui_skill(skill)]
        key = (skill_key or (ui_skills[0] if ui_skills else next(iter(self._skills)))).strip().lower()
        skill = self._skills.get(key)
        params = dict(DEFAULT_UI_PARAMS)
        if skill:
            params.update(skill.get("defaults", {}))
            params["pattern_type"] = key
        return params

    def get_skill(self, skill_key: str) -> Dict[str, Any]:
        key = (skill_key or "").strip().lower()
        skill = self._skills.get(key)
        if not skill:
            raise KeyError(f"Unknown skill: {skill_key}")
        return skill

    def state(self) -> Dict[str, Any]:
        with self._lock:
            payload = asdict(self._state)
            payload["available_skills"] = [skill["key"] for skill in self.list_skills()]
            payload["hfss_available"] = bool(backend.PYAEDT_AVAILABLE)
            return payload

    def export_fabrication_step(
        self,
        *,
        expected_skill_key: str,
        output_directory: Path,
        file_name: str,
    ) -> Dict[str, Any]:
        """Export STEP from the verified active design under modeler ownership.

        Fabrication code must never borrow ``_hfss`` directly: doing so releases
        the modeler lock between the state check and native export, allowing a
        concurrent solve, close, or model replacement to invalidate the handle.
        This method keeps validation and export in one critical section.
        """

        normalized_skill = str(expected_skill_key or "").strip().lower()
        normalized_name = str(file_name or "").strip()
        if not normalized_skill:
            return {"success": False, "error": "An expected HFSS skill is required."}
        if (
            not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}\.step", normalized_name)
            or Path(normalized_name).name != normalized_name
        ):
            return {"success": False, "error": "The fabrication STEP filename is invalid."}

        try:
            resolved_output = Path(output_directory).resolve(strict=True)
        except (OSError, RuntimeError):
            return {"success": False, "error": "The fabrication output directory is unavailable."}
        if not resolved_output.is_dir():
            return {"success": False, "error": "The fabrication output directory is unavailable."}
        output_path = resolved_output / normalized_name

        with self._lock:
            if not self._session_alive() or not self._state.hfss_running:
                return {"success": False, "error": "No verified MetaClaw HFSS session is active."}
            if str(self._state.skill_key or "").strip().lower() != normalized_skill:
                return {
                    "success": False,
                    "error": "The active HFSS design does not match the fabrication skill.",
                }
            hfss = self._hfss or getattr(backend, "_global_hfss_instance", None)
            exporter = getattr(hfss, "export_3d_model", None)
            if not callable(exporter):
                return {"success": False, "error": "The owned HFSS handle cannot export STEP geometry."}
            if output_path.exists():
                return {"success": False, "error": "The fabrication STEP output already exists."}
            try:
                exported = bool(
                    exporter(
                        file_name=normalized_name,
                        file_path=str(resolved_output),
                        file_format=".step",
                        assignment_to_remove=["AirRegion"],
                    )
                )
            except Exception as exc:
                logger.warning("Owned HFSS fabrication export failed: %s", exc)
                return {"success": False, "error": "HFSS could not export the active design."}
            try:
                valid_output = (
                    exported
                    and output_path.is_file()
                    and not output_path.is_symlink()
                    and output_path.stat().st_size > 0
                )
            except OSError:
                valid_output = False
            if not valid_output:
                return {
                    "success": False,
                    "error": "HFSS did not produce a verified nonempty STEP artifact.",
                }
            return {"success": True, "step_file": str(output_path)}

    def _merge_params(self, skill: Dict[str, Any], overrides: Optional[Dict[str, Any]]) -> Dict[str, Any]:
        params = self.default_params(skill["key"])
        source = overrides or {}
        params.update(
            {
                "pattern_type": skill["key"],
                "cell_width": float(source.get("cell_width", params["cell_width"])),
                "cell_height": float(source.get("cell_height", params["cell_height"])),
                "substrate_er": float(source.get("substrate_er", params["substrate_er"])),
                "substrate_thickness": float(source.get("substrate_thickness", params["substrate_thickness"])),
                "frequency_ghz": float(source.get("frequency_ghz", params["frequency_ghz"])),
                "substrate_material": str(source.get("substrate_material", params["substrate_material"])),
                "metal_material": str(source.get("metal_material", params["metal_material"])),
            }
        )
        return params

    def _session_alive(self) -> bool:
        if not self._owned_identity_current():
            return False
        if self._hfss_handle_alive():
            return True
        if self._desktop_handle_alive():
            return True
        return self._owned_process_alive()

    def _owned_identity_current(self) -> bool:
        if not self._state.session_owned:
            return False
        expected = {
            "pid": self._state.owned_pid,
            "create_time": self._state.owned_process_create_time,
            "executable": self._state.owned_process_executable,
        }
        observed = _capture_process_identity(self._state.owned_pid)
        return bool(observed and _same_process_identity(expected, observed))

    def _hfss_handle_alive(self) -> bool:
        handle = self._hfss or getattr(backend, "_global_hfss_instance", None)
        if handle is None:
            return False
        try:
            return bool(backend._is_hfss_instance_alive(handle))
        except Exception:
            return False

    def _desktop_handle_alive(self) -> bool:
        desktop = self._desktop or getattr(backend, "_global_desktop_instance", None)
        if desktop is None:
            return False
        try:
            return bool(backend._is_desktop_instance_alive(desktop))
        except Exception:
            return False

    def _owned_process_alive(self) -> bool:
        if not self._owned_identity_current():
            return False
        process = self._owned_process
        return bool(process is None or process.poll() is None)

    def _pick_grpc_port(self) -> int:
        for candidate in range(DEFAULT_GRPC_PORT, DEFAULT_GRPC_PORT + 50):
            if not backend._is_tcp_port_open(candidate):
                return candidate
        raise RuntimeError("No free HFSS gRPC port was available in the expected range.")

    def _listening_ports_for_pid(self, pid: int) -> List[int]:
        try:
            completed = subprocess.run(
                ["netstat", "-ano", "-p", "tcp"],
                check=False,
                capture_output=True,
                text=True,
                timeout=15,
            )
        except Exception:
            return []

        ports: List[int] = []
        for line in completed.stdout.splitlines():
            if "LISTENING" not in line.upper():
                continue
            parts = re.split(r"\s+", line.strip())
            if len(parts) < 5 or parts[-1] != str(pid):
                continue
            local = parts[1]
            if ":" not in local:
                continue
            try:
                ports.append(int(local.rsplit(":", 1)[-1]))
            except ValueError:
                continue
        return sorted(set(ports))

    def _discover_grpc_port_for_pid(self, pid: int, timeout_sec: int) -> Optional[int]:
        deadline = time.time() + timeout_sec
        preferred_deadline = time.time() + min(timeout_sec, HFSS_GRPC_FALLBACK_ACCEPT_SEC)
        fallback_ports: List[int] = []
        preferred_candidate: Optional[int] = None
        preferred_hits = 0
        while time.time() < deadline:
            ports = self._listening_ports_for_pid(pid)
            if ports:
                if 50051 in ports:
                    return 50051
                fallback_ports = ports
                high_ports = [port for port in ports if port >= 10000]
                candidate = max(high_ports) if high_ports else max(ports)
                if candidate == preferred_candidate:
                    preferred_hits += 1
                else:
                    preferred_candidate = candidate
                    preferred_hits = 1
                if preferred_hits >= 2:
                    return candidate
                if time.time() >= preferred_deadline:
                    return candidate
            time.sleep(HFSS_GRPC_DISCOVERY_POLL_SEC)
        if fallback_ports:
            high_ports = [port for port in fallback_ports if port >= 10000]
            if high_ports:
                return max(high_ports)
            return max(fallback_ports)
        return None

    def _pid_for_listening_port(self, port: int) -> Optional[int]:
        try:
            completed = subprocess.run(
                ["netstat", "-ano", "-p", "tcp"],
                check=False,
                capture_output=True,
                text=True,
                timeout=15,
            )
        except Exception:
            return None

        needle = f":{int(port)}"
        for line in completed.stdout.splitlines():
            if "LISTENING" not in line.upper():
                continue
            parts = re.split(r"\s+", line.strip())
            if len(parts) < 5:
                continue
            local = parts[1]
            if not local.endswith(needle):
                continue
            try:
                return int(parts[-1])
            except ValueError:
                continue
        return None

    def _reset_owned_session(self) -> None:
        self._desktop = None
        self._owned_process = None
        self._hfss = None
        self._set_backend_globals(None, None)

    def _build_fresh_params(self) -> Dict[str, Any]:
        params = dict(self._state.params or {})
        pattern_type = str(params.get("pattern_type") or "").strip().lower() or None
        fresh = self.default_params(pattern_type)
        for key, value in params.items():
            if key in fresh:
                fresh[key] = value
        return fresh

    def _reset_session_state(self) -> None:
        self._state = SessionState(params=self._build_fresh_params())

    def _drop_backend_session_references(self) -> None:
        self._desktop = None
        self._owned_process = None
        try:
            setattr(backend, "_global_desktop_instance", None)
            setattr(backend, "_global_desktop_identity", None)
        except Exception:
            pass
        self._set_backend_globals(None, None)
        try:
            os.environ.pop("METACLAW_HFSS_GRPC_PORT", None)
        except Exception:
            pass
        try:
            setattr(backend, "_global_hfss_grpc_port", None)
        except Exception:
            pass

    def _requires_hfss_thread_affinity(self) -> bool:
        return bool(
            getattr(backend, "PREFER_PYAEDT_COM", False)
            and getattr(backend, "PYTHONNET_AVAILABLE", False)
        )

    def _hfss_worker_loop(self, task_queue: queue.Queue, generation: int) -> None:
        while True:
            task = task_queue.get()
            if task is None:
                return
            if generation != self._hfss_worker_generation:
                task["finished"].set()
                continue
            try:
                task["result_box"]["result"] = task["target"]()
            except BaseException as exc:  # noqa: BLE001
                task["error_box"]["error"] = exc
            finally:
                task["finished"].set()

    def _ensure_hfss_worker(self) -> tuple[queue.Queue, int]:
        with self._hfss_worker_lock:
            if (
                self._hfss_worker_queue is not None
                and self._hfss_worker_thread is not None
                and self._hfss_worker_thread.is_alive()
            ):
                return self._hfss_worker_queue, self._hfss_worker_generation

            self._hfss_worker_generation += 1
            task_queue: queue.Queue = queue.Queue()
            worker = threading.Thread(
                target=self._hfss_worker_loop,
                args=(task_queue, self._hfss_worker_generation),
                daemon=True,
                name=f"metaclaw-hfss-affinity-{self._hfss_worker_generation}",
            )
            worker.start()
            self._hfss_worker_queue = task_queue
            self._hfss_worker_thread = worker
            return task_queue, self._hfss_worker_generation

    def _invalidate_hfss_worker(self) -> None:
        with self._hfss_worker_lock:
            self._hfss_worker_generation += 1
            try:
                if self._hfss_worker_queue is not None:
                    self._hfss_worker_queue.put_nowait(None)
            except Exception:
                pass
            self._hfss_worker_queue = None
            self._hfss_worker_thread = None

    def _close_handle(self) -> None:
        handle = self._hfss or getattr(backend, "_global_hfss_instance", None)
        desktop = self._desktop or getattr(backend, "_global_desktop_instance", None)
        if handle is None and desktop is None:
            return
        released = False
        try:
            target = handle or desktop
            release = getattr(target, "release_desktop", None)
            if callable(release):
                for args, kwargs in [
                    ((), {"close_projects": True, "close_desktop": True}),
                    ((True, True), {}),
                    ((), {}),
                ]:
                    try:
                        release(*args, **kwargs)
                        released = True
                        break
                    except TypeError:
                        continue
            if not released:
                raise RuntimeError(
                    "No compatible PyAEDT release_desktop call completed for the owned session."
                )
        finally:
            self._desktop = None
            self._hfss = None
            try:
                setattr(backend, "_global_desktop_instance", None)
                setattr(backend, "_global_desktop_identity", None)
            except Exception:
                pass
            self._set_backend_globals(None, None)

    def _close_handle_with_timeout(self, timeout_sec: int) -> tuple[bool, Optional[str]]:
        handle = self._hfss or getattr(backend, "_global_hfss_instance", None)
        desktop = self._desktop or getattr(backend, "_global_desktop_instance", None)
        if handle is None and desktop is None:
            return True, None

        if self._requires_hfss_thread_affinity():
            task_queue, generation = self._ensure_hfss_worker()
            error_box: Dict[str, Exception] = {}
            result_box: Dict[str, Any] = {}
            finished = threading.Event()
            task_queue.put(
                {
                    "target": self._close_handle,
                    "error_box": error_box,
                    "result_box": result_box,
                    "finished": finished,
                }
            )
            if not finished.wait(timeout_sec):
                self._invalidate_hfss_worker()
                _register_timed_out_hfss_call(finished)
                return False, f"HFSS did not respond to a graceful close request within {timeout_sec} seconds."
            if generation != self._hfss_worker_generation:
                return False, "HFSS close worker was recycled while closing the session."
            error = error_box.get("error")
            if error is not None:
                raise error
            return True, None

        error_box: Dict[str, Exception] = {}
        finished = threading.Event()

        def _runner() -> None:
            try:
                self._close_handle()
            except Exception as exc:
                error_box["error"] = exc
            finally:
                finished.set()

        thread = threading.Thread(target=_runner, daemon=True, name="metaclaw-hfss-close")
        thread.start()
        if not finished.wait(timeout_sec):
            _register_timed_out_hfss_call(finished)
            return False, f"HFSS did not respond to a graceful close request within {timeout_sec} seconds."

        error = error_box.get("error")
        if error is not None:
            raise error
        return True, None

    def _terminate_owned_process(self) -> Dict[str, Any]:
        owned_process = self._owned_process
        target_pid = self._state.owned_pid or (
            owned_process.pid if owned_process else None
        )
        if target_pid is None:
            return {"terminated": False, "already_stopped": False, "refused": True, "reason": "No owned AEDT PID was recorded."}
        if not self._state.session_owned:
            return {"terminated": False, "already_stopped": False, "refused": True, "reason": "The AEDT session is not marked as MetaClaw-owned."}

        expected = {
            "pid": int(target_pid),
            "create_time": self._state.owned_process_create_time,
            "executable": self._state.owned_process_executable,
        }
        observed = _capture_process_identity(int(target_pid))
        if observed is None:
            try:
                alive = bool(backend._is_windows_pid_alive(int(target_pid)))
            except Exception:
                alive = True
            if not alive:
                self._owned_process = None
                return {"terminated": False, "already_stopped": True, "refused": False, "reason": "The owned AEDT process is already stopped."}
            return {
                "terminated": False,
                "already_stopped": False,
                "refused": True,
                "reason": "Could not prove the live AEDT process identity; force termination was refused.",
            }
        if not _same_process_identity(expected, observed):
            return {
                "terminated": False,
                "already_stopped": True,
                "refused": True,
                "reason": "The launch-bound AEDT identity is no longer running; the reused PID was not touched.",
            }

        try:
            import psutil

            process = psutil.Process(int(target_pid))
        except Exception as exc:
            return {
                "terminated": False,
                "already_stopped": False,
                "refused": True,
                "reason": f"The verified owned AEDT process could not be opened safely: {exc}",
            }

        # A psutil Process retains creation-time identity and uses a native
        # process handle on Windows. Recheck immediately before action so a
        # reused numeric PID is never passed to taskkill or another shell tool.
        before_action = _capture_process_identity(int(target_pid))
        if before_action is None:
            if not psutil.pid_exists(int(target_pid)):
                self._owned_process = None
                return {
                    "terminated": False,
                    "already_stopped": True,
                    "refused": False,
                    "reason": "The owned AEDT process stopped before termination.",
                }
            return {
                "terminated": False,
                "already_stopped": False,
                "refused": True,
                "reason": "The AEDT PID remained live but its identity became unreadable; termination was refused.",
            }
        if not _same_process_identity(expected, before_action):
            return {
                "terminated": False,
                "already_stopped": True,
                "refused": True,
                "reason": "The AEDT identity changed before termination; the reused PID was not touched.",
            }

        try:
            process.terminate()
        except psutil.NoSuchProcess:
            self._owned_process = None
            return {
                "terminated": False,
                "already_stopped": True,
                "refused": False,
                "reason": "The owned AEDT process stopped before termination completed.",
            }
        except Exception as exc:
            return {
                "terminated": False,
                "already_stopped": False,
                "refused": False,
                "reason": f"Owned AEDT termination failed: {exc}",
            }

        try:
            gone, alive = psutil.wait_procs([process], timeout=8)
        except Exception as exc:
            return {
                "terminated": False,
                "already_stopped": False,
                "refused": False,
                "reason": f"Owned AEDT process exit verification failed: {exc}",
            }
        if alive:
            before_kill = _capture_process_identity(int(target_pid))
            if before_kill is not None and _same_process_identity(expected, before_kill):
                try:
                    process.kill()
                except psutil.NoSuchProcess:
                    gone = [*gone, process]
                    alive = []
                except Exception:
                    pass
                try:
                    gone_after_kill, alive = psutil.wait_procs([process], timeout=4)
                    gone = [*gone, *gone_after_kill]
                except Exception:
                    alive = [process]

        observed_after = _capture_process_identity(int(target_pid))
        if observed_after is None:
            owned_process_exited = not psutil.pid_exists(int(target_pid))
        else:
            owned_process_exited = not _same_process_identity(expected, observed_after)
        owned_process_exited = bool(gone) or owned_process_exited

        if not owned_process_exited:
            return {
                "terminated": False,
                "already_stopped": False,
                "refused": False,
                "reason": "The verified owned AEDT process remained live after the termination request.",
            }
        self._owned_process = None
        return {
            "terminated": True,
            "already_stopped": False,
            "refused": False,
            "reason": "Verified owned AEDT process terminated.",
        }

    def _session_may_exist_without_lock(self) -> bool:
        return bool(
            self._state.hfss_running
            or self._state.owned_pid
            or self._state.grpc_port
            or self._desktop is not None
            or self._owned_process is not None
            or self._hfss is not None
            or getattr(backend, "_global_desktop_instance", None) is not None
            or getattr(backend, "_global_hfss_instance", None) is not None
        )

    def _adopt_backend_launch_identity_for_cleanup(self) -> bool:
        """Bind only an immutable backend launch record for timeout cleanup."""

        if (
            self._state.session_owned
            and self._state.owned_pid
            and self._state.owned_process_create_time
            and self._state.owned_process_executable
        ):
            return True
        raw_identity = getattr(backend, "_global_desktop_identity", None)
        if not isinstance(raw_identity, dict) or not _same_process_identity(
            raw_identity, raw_identity
        ):
            return False
        try:
            pid = int(raw_identity["pid"])
        except (KeyError, TypeError, ValueError):
            return False
        observed = _capture_process_identity(pid)
        if observed is not None and not _same_process_identity(raw_identity, observed):
            return False
        if observed is None:
            try:
                if backend._is_windows_pid_alive(pid):
                    return False
            except Exception:
                return False
        self._state.session_owned = True
        self._state.owned_pid = pid
        self._state.owned_process_create_time = float(raw_identity["create_time"])
        self._state.owned_process_executable = str(raw_identity["executable"])
        return True

    def _force_close_without_lock(
        self,
        log: Callable[[str], None],
        phase: Optional[Callable[[str, str, float], None]] = None,
        reason: Optional[str] = None,
    ) -> Dict[str, Any]:
        message = (
            reason
            or "HFSS was force-closed because MetaClaw detected an unresponsive session."
        )
        if phase:
            phase("Force Closing HFSS", message, 0.55)

        # A startup worker can time out before ``start_hfss`` copies the
        # backend's immutable launch identity into SessionState. Adopt only
        # that pre-recorded, exact identity so the new process is not orphaned.
        self._adopt_backend_launch_identity_for_cleanup()
        had_session = self._session_may_exist_without_lock()
        if not had_session:
            self._drop_backend_session_references()
            self._reset_session_state()
            return {"success": False, "error": "No MetaClaw HFSS session is currently running."}

        log(message)
        termination = self._terminate_owned_process()
        if not (termination.get("terminated") or termination.get("already_stopped")):
            error = str(termination.get("reason") or "Owned HFSS process termination was not verified.")
            log(error)
            return {
                "success": False,
                "error": error,
                "forced": False,
                "force_close_refused": bool(termination.get("refused")),
            }
        self._invalidate_hfss_worker()
        self._drop_backend_session_references()
        self._reset_session_state()
        return {
            "success": True,
            "message": message,
            "forced": True,
            "requires_modeler_reset": True,
            "reset_reason": message,
        }

    def _project_path(self, prefix: str = "MetaClaw_Session") -> str:
        safe_prefix = backend._sanitize_hfss_name(prefix, "MetaClaw_Session")
        return str(HFSS_PROJECTS_DIR / f"{safe_prefix}_{uuid.uuid4().hex}.aedt")

    def _set_backend_globals(self, hfss_handle, simulator=None) -> None:
        backend._global_hfss_instance = hfss_handle
        backend._global_simulator = simulator
        self._hfss = hfss_handle
        if hfss_handle is not None:
            desktop = getattr(hfss_handle, "desktop_class", None)
            if desktop is not None:
                if not backend._is_managed_desktop_identity_current(desktop):
                    raise RuntimeError(
                        "Refusing HFSS handle binding because the desktop does not match the "
                        "isolated session's stored PID, creation time, and executable path."
                    )
                backend._global_desktop_instance = desktop
                self._desktop = desktop

    def _watchdog_timeout_result(
        self,
        *,
        finished: threading.Event,
        log: Callable[[str], None],
        timeout_reason: str,
    ) -> Dict[str, Any]:
        _register_timed_out_hfss_call(finished)
        cleanup = self._force_close_without_lock(log=log, reason=timeout_reason)
        # Stopping the owned process is cleanup evidence, never evidence that
        # the interrupted geometry/solve/report operation succeeded.
        return {
            **cleanup,
            "success": False,
            "status": "timeout",
            "error": timeout_reason,
            "cleanup_success": bool(cleanup.get("success")),
            "cleanup": cleanup,
            "requires_modeler_reset": True,
            "stale_worker_quarantined": not finished.is_set(),
        }

    def _run_backend_call_with_watchdog(
        self,
        target: Callable[[], Dict[str, Any]],
        log: Callable[[str], None],
        timeout_sec: int,
        heartbeat_sec: int,
        timeout_reason: str,
        activity_label: str = "model request",
    ) -> Dict[str, Any]:
        if self._requires_hfss_thread_affinity():
            task_queue, generation = self._ensure_hfss_worker()
            result_box: Dict[str, Dict[str, Any]] = {}
            error_box: Dict[str, BaseException] = {}
            finished = threading.Event()
            task_queue.put(
                {
                    "target": target,
                    "result_box": result_box,
                    "error_box": error_box,
                    "finished": finished,
                }
            )
            deadline = time.time() + timeout_sec
            next_heartbeat = time.time() + heartbeat_sec
            while True:
                remaining = deadline - time.time()
                if remaining <= 0:
                    self._invalidate_hfss_worker()
                    break
                if finished.wait(timeout=min(1.0, remaining)):
                    error = error_box.get("error")
                    if error is not None:
                        raise error
                    return result_box.get("result", {"success": False, "error": "HFSS backend returned no result."})
                if time.time() >= next_heartbeat:
                    log(
                        f"HFSS is still processing the {activity_label} "
                        f"({max(0, int(deadline - time.time()))}s remaining)."
                    )
                    next_heartbeat = time.time() + heartbeat_sec
            return self._watchdog_timeout_result(
                finished=finished,
                log=log,
                timeout_reason=timeout_reason,
            )

        result_box: Dict[str, Dict[str, Any]] = {}
        error_box: Dict[str, BaseException] = {}
        finished = threading.Event()

        def _runner() -> None:
            try:
                result_box["result"] = target()
            except BaseException as exc:  # noqa: BLE001
                error_box["error"] = exc
            finally:
                finished.set()

        thread = threading.Thread(
            target=_runner,
            daemon=True,
            name="metaclaw-hfss-backend-call",
        )
        thread.start()

        deadline = time.time() + timeout_sec
        next_heartbeat = time.time() + heartbeat_sec
        while True:
            remaining = deadline - time.time()
            if remaining <= 0:
                break
            if finished.wait(timeout=min(1.0, remaining)):
                error = error_box.get("error")
                if error is not None:
                    raise error
                return result_box.get("result", {"success": False, "error": "HFSS backend returned no result."})
            if time.time() >= next_heartbeat:
                log(
                    f"HFSS is still processing the {activity_label} "
                    f"({max(0, int(deadline - time.time()))}s remaining)."
                )
                next_heartbeat = time.time() + heartbeat_sec

        return self._watchdog_timeout_result(
            finished=finished,
            log=log,
            timeout_reason=timeout_reason,
        )

    def _run_call_with_watchdog(
        self,
        target: Callable[[], Any],
        log: Callable[[str], None],
        timeout_sec: int,
        heartbeat_sec: int,
        timeout_reason: str,
    ) -> Any:
        if self._requires_hfss_thread_affinity():
            task_queue, generation = self._ensure_hfss_worker()
            result_box: Dict[str, Any] = {}
            error_box: Dict[str, BaseException] = {}
            finished = threading.Event()
            task_queue.put(
                {
                    "target": target,
                    "result_box": result_box,
                    "error_box": error_box,
                    "finished": finished,
                }
            )
            deadline = time.time() + timeout_sec
            next_heartbeat = time.time() + heartbeat_sec
            while True:
                remaining = deadline - time.time()
                if remaining <= 0:
                    self._invalidate_hfss_worker()
                    _register_timed_out_hfss_call(finished)
                    self._force_close_without_lock(log=log, reason=timeout_reason)
                    raise TimeoutError(timeout_reason)
                if finished.wait(timeout=min(1.0, remaining)):
                    error = error_box.get("error")
                    if error is not None:
                        raise error
                    return result_box.get("result")
                if time.time() >= next_heartbeat:
                    log(f"HFSS is still responding slowly ({max(0, int(deadline - time.time()))}s remaining).")
                    next_heartbeat = time.time() + heartbeat_sec

        result_box: Dict[str, Any] = {}
        error_box: Dict[str, BaseException] = {}
        finished = threading.Event()

        def _runner() -> None:
            try:
                result_box["result"] = target()
            except BaseException as exc:  # noqa: BLE001
                error_box["error"] = exc
            finally:
                finished.set()

        thread = threading.Thread(
            target=_runner,
            daemon=True,
            name="metaclaw-hfss-call",
        )
        thread.start()

        deadline = time.time() + timeout_sec
        next_heartbeat = time.time() + heartbeat_sec
        while True:
            remaining = deadline - time.time()
            if remaining <= 0:
                _register_timed_out_hfss_call(finished)
                self._force_close_without_lock(log=log, reason=timeout_reason)
                raise TimeoutError(timeout_reason)
            if finished.wait(timeout=min(1.0, remaining)):
                error = error_box.get("error")
                if error is not None:
                    raise error
                return result_box.get("result")
            if time.time() >= next_heartbeat:
                log(f"HFSS is still responding slowly ({max(0, int(deadline - time.time()))}s remaining).")
                next_heartbeat = time.time() + heartbeat_sec

    def start_hfss(
        self,
        log: Callable[[str], None],
        phase: Optional[Callable[[str, str, float], None]] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            active_timed_out_calls, completed_timed_out_calls = (
                _timed_out_hfss_call_barrier_status()
            )
            if active_timed_out_calls:
                return {
                    "success": False,
                    "status": "stale_worker_quarantine",
                    "retryable": True,
                    "requires_process_restart": True,
                    "error": (
                        "A timed-out HFSS automation worker is still unwinding. "
                        "Starting another AEDT session is blocked to prevent cross-session mutation; "
                        "retry after it exits or restart MetaClaw if it remains stuck."
                    ),
                }
            if completed_timed_out_calls:
                # No replacement session was admitted while the worker was
                # active. If the late worker completed a launch, close only
                # its immutable exact identity before discarding stale handles.
                self._adopt_backend_launch_identity_for_cleanup()
                if self._session_may_exist_without_lock():
                    cleanup = self._terminate_owned_process()
                    if not (
                        cleanup.get("terminated") or cleanup.get("already_stopped")
                    ):
                        return {
                            "success": False,
                            "status": "stale_worker_cleanup_failed",
                            "retryable": False,
                            "requires_process_restart": True,
                            "error": str(
                                cleanup.get("reason")
                                or "The timed-out HFSS worker exited, but its process cleanup could not be verified."
                            ),
                        }
                self._drop_backend_session_references()
                self._reset_session_state()
            if self._session_alive():
                self._state.hfss_running = True
                log("HFSS session is already running for MetaClaw.")
                return {
                    "success": True,
                    "message": "HFSS session is already running.",
                    "project_file": self._state.project_file,
                    "grpc_port": self._state.grpc_port,
                }

            if not backend.PYAEDT_AVAILABLE or backend.Desktop is None:
                return {"success": False, "error": "PyAEDT/HFSS is not available in this environment."}

            try:
                transport_gate = require_hfss_transport_compatible()
            except HfssTransportGateError as exc:
                log(str(exc))
                return {
                    "success": False,
                    "stage": "aedt_transport_gate",
                    "error": str(exc),
                    "aedt_transport_compatibility": exc.payload,
                }

            if phase:
                phase("Launching HFSS", "Opening a dedicated HFSS desktop for MetaClaw.", 0.10)

            try:
                start_result = self._run_call_with_watchdog(
                    target=lambda: backend.create_empty_hfss_project(),
                    log=log,
                    timeout_sec=HFSS_START_TIMEOUT_SEC,
                    heartbeat_sec=HFSS_ATTACH_HEARTBEAT_SEC,
                    timeout_reason=(
                        "HFSS desktop startup did not complete in time. "
                        "MetaClaw closed the stalled session so you can retry cleanly."
                    ),
                )
            except Exception as exc:
                logger.exception("Failed to start HFSS desktop")
                return {"success": False, "error": f"Failed to start HFSS desktop: {exc}"}

            if not start_result.get("success"):
                return start_result

            desktop = getattr(backend, "_global_desktop_instance", None)
            if desktop is None:
                return {"success": False, "error": "HFSS desktop startup completed without a live PyAEDT Desktop handle."}

            self._desktop = desktop
            self._state.hfss_running = True
            self._state.owned_pid = int(start_result.get("owned_pid") or getattr(desktop, "aedt_process_id", 0) or 0) or None
            stored_identity = getattr(backend, "_global_desktop_identity", None)
            process_identity = _capture_process_identity(self._state.owned_pid)
            if not (
                isinstance(stored_identity, dict)
                and process_identity
                and _same_process_identity(stored_identity, process_identity)
            ):
                self._state.hfss_running = False
                self._state.session_owned = False
                self._state.owned_process_create_time = None
                self._state.owned_process_executable = None
                try:
                    backend._release_global_desktop(close_projects=True, close_desktop=True)
                except Exception:
                    pass
                self._desktop = None
                return {
                    "success": False,
                    "error": (
                        "HFSS started without matching PID, creation-time, and canonical "
                        "ansysedt.exe ownership proof; refusing to manage the session."
                    ),
                }
            self._state.session_owned = True
            self._state.owned_process_create_time = float(process_identity["create_time"])
            self._state.owned_process_executable = str(process_identity["executable"])
            self._state.grpc_port = int(start_result.get("grpc_port") or getattr(desktop, "port", 0) or 0) or None
            self._state.project_file = str(start_result.get("project_file") or "") or None
            self._state.design_name = start_result.get("design_name") or None
            self._state.last_result = {"message": "HFSS session started."}
            if self._state.grpc_port:
                os.environ["METACLAW_HFSS_GRPC_PORT"] = str(self._state.grpc_port)
                setattr(backend, "_global_hfss_grpc_port", self._state.grpc_port)
            if self._state.grpc_port:
                log(
                    f"HFSS session started on gRPC port {self._state.grpc_port} "
                    f"(pid={self._state.owned_pid})."
                )
            else:
                log(f"HFSS session started on the COM backend (pid={self._state.owned_pid}).")
            return {
                "success": True,
                "message": "HFSS session started.",
                "grpc_port": self._state.grpc_port,
                "owned_pid": self._state.owned_pid,
                "project_file": self._state.project_file,
                "design_name": self._state.design_name,
                "aedt_transport_compatibility": transport_gate,
            }

    def close_hfss(
        self,
        log: Callable[[str], None],
        phase: Optional[Callable[[str, str, float], None]] = None,
    ) -> Dict[str, Any]:
        acquired = self._lock.acquire(timeout=HFSS_CLOSE_LOCK_TIMEOUT_SEC)
        if not acquired:
            return self._force_close_without_lock(
                log=log,
                phase=phase,
                reason=(
                    "HFSS worker was busy or unresponsive, so MetaClaw terminated the owned HFSS process tree "
                    "and will reset its control state."
                ),
            )

        try:
            if not self._session_alive():
                self._drop_backend_session_references()
                self._reset_session_state()
                return {"success": False, "error": "No MetaClaw HFSS session is currently running."}

            if phase:
                phase("Closing HFSS", "Closing only the HFSS desktop owned by MetaClaw.", 0.20)

            close_finished = False
            close_warning: Optional[str] = None
            try:
                close_finished, close_warning = self._close_handle_with_timeout(HFSS_CLOSE_HANDLE_TIMEOUT_SEC)
                if close_warning:
                    log(close_warning)
            except Exception as exc:
                log(f"Graceful HFSS close failed: {exc}. Terminating the owned HFSS process tree.")
                logger.exception("Graceful HFSS close failed")
            finally:
                # A successful release_desktop return is not process-exit
                # evidence. Always verify the immutable launch identity and
                # terminate it only when it is still an exact match.
                termination = self._terminate_owned_process()
                verified_closed = bool(
                    termination.get("terminated") or termination.get("already_stopped")
                )
                if verified_closed:
                    self._drop_backend_session_references()
                    self._reset_session_state()

            if not verified_closed:
                error = str(
                    termination.get("reason")
                    or "Owned HFSS process termination was not verified."
                )
                log(error)
                return {
                    "success": False,
                    "error": error,
                    "forced": False,
                    "force_close_refused": bool(termination.get("refused")),
                }

            forced = bool(termination.get("terminated"))
            if forced:
                message = "HFSS stopped after MetaClaw force-terminated the unresponsive session."
                log(message)
                return {
                    "success": True,
                    "message": message,
                    "forced": True,
                    "requires_modeler_reset": not close_finished,
                    "reset_reason": message if not close_finished else None,
                }

            if not close_finished:
                message = (
                    "HFSS stopped while the graceful close worker was unresponsive; "
                    "MetaClaw verified the launch-bound process exited."
                )
                log(message)
                return {
                    "success": True,
                    "message": message,
                    "forced": False,
                    "requires_modeler_reset": True,
                    "reset_reason": message,
                }

            log("Closed the MetaClaw HFSS session.")
            return {"success": True, "message": "Closed the MetaClaw HFSS session."}
        except Exception as exc:
            logger.exception("Failed to close MetaClaw HFSS session")
            return {"success": False, "error": f"Failed to close MetaClaw HFSS session: {exc}"}
        finally:
            self._lock.release()

    def model_unit_cell(
        self,
        skill_key: str,
        overrides: Optional[Dict[str, Any]],
        log: Callable[[str], None],
        phase: Optional[Callable[[str, str, float], None]] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            skill = self.get_skill(skill_key)
            gate_error = self._production_gate_error(skill)
            if gate_error is not None:
                log(str(gate_error["error"]))
                if phase:
                    phase("Skill Blocked", str(gate_error["error"]), 1.0)
                return gate_error
            params = self._merge_params(skill, overrides)
            start_result = self.start_hfss(log=log, phase=phase)
            if not start_result.get("success"):
                return start_result

            if phase:
                phase("Loading Skill", f"Loading {skill['label']} from {Path(skill['skill_file']).name}.", 0.18)
            log(f"Loaded skill file: {skill['skill_file']}")
            log(
                "Model parameters: "
                f"pattern={skill['hfss_pattern']}, freq={params['frequency_ghz']} GHz, "
                f"cell={params['cell_width']}x{params['cell_height']} mm, "
                f"substrate={params['substrate_material']} (Er={params['substrate_er']}), "
                f"thickness={params['substrate_thickness']} mm"
            )

            if phase:
                phase("Building Geometry", f"Creating the {skill['label']} unit cell in HFSS.", 0.35)
            model_result = None
            deadline = time.time() + HFSS_MODEL_ATTACH_TIMEOUT_SEC
            while time.time() < deadline:
                model_result = self._run_backend_call_with_watchdog(
                    target=lambda: backend.model_unit_cell_basic(
                        pattern_type=skill["hfss_pattern"],
                        frequency_ghz=params["frequency_ghz"],
                        substrate_material=params["substrate_material"],
                        metal_material=params["metal_material"],
                        substrate_er=params["substrate_er"],
                        substrate_thickness=params["substrate_thickness"],
                        cell_width_mm=params["cell_width"],
                        cell_height_mm=params["cell_height"],
                        skill_key=skill["key"],
                        hfss_profile=skill.get("hfss"),
                        force_two_port=bool(skill.get("simulation", {}).get("force_two_port", True)),
                    ),
                    log=log,
                    timeout_sec=HFSS_MODEL_BUILD_TIMEOUT_SEC,
                    heartbeat_sec=HFSS_MODEL_BUILD_HEARTBEAT_SEC,
                    timeout_reason=(
                        "HFSS stopped responding while MetaClaw was building the unit cell. "
                        "MetaClaw force-closed the owned HFSS session so you can retry cleanly."
                    ),
                    activity_label="unit-cell model request",
                )
                if model_result.get("success"):
                    break

                error_text = str(model_result.get("error", "")).lower()
                transient = any(
                    token in error_text
                    for token in (
                        "cannot initialize an hfss modeling session",
                        "cannot connect",
                        "grpc",
                        "desktop",
                        "project handle",
                        "design",
                    )
                )
                if not transient:
                    break
                remaining = max(0, int(deadline - time.time()))
                log(f"HFSS is still starting. Retrying model load in {HFSS_MODEL_ATTACH_RETRY_SEC}s ({remaining}s remaining).")
                time.sleep(HFSS_MODEL_ATTACH_RETRY_SEC)

            model_result = model_result or {"success": False, "error": "HFSS model creation did not return a result."}
            self._state.params = params
            self._state.skill_key = skill["key"]
            self._state.skill_label = skill.get("label", skill["key"])
            self._state.last_result = model_result
            if not model_result.get("success"):
                return model_result

            self._state.project_file = str(model_result.get("project_file") or self._state.project_file)
            self._state.design_name = str(model_result.get("project_name") or self._state.design_name)
            self._state.simulation_started = True
            self._state.simulation_finished = False
            self._state.reports_generated = False
            self._set_backend_globals(getattr(backend, "_global_hfss_instance", None), getattr(backend, "_global_simulator", None))
            log(f"HFSS model created: design={self._state.design_name}")

            if phase:
                phase("Geometry Ready", "Unit cell geometry loaded into HFSS. Ready for simulation.", 1.0)
            log(f"{skill['label']} geometry loaded. Use 'Run Simulation' to start the solve.")
            return {
                "success": True,
                "message": f"{skill['label']} unit cell modeled successfully. Click 'Run Simulation' to solve.",
                "model": model_result,
            }

    def run_simulation(
        self,
        log: Callable[[str], None],
        phase: Optional[Callable[[str, str, float], None]] = None,
    ) -> Dict[str, Any]:
        """Run the HFSS simulation solve on the currently loaded geometry."""
        with self._lock:
            if not self._state.simulation_started:
                return {"success": False, "error": "No geometry loaded. Click 'Model Unit Cell' first."}
            if self._state.simulation_finished:
                return {"success": False, "error": "Simulation already completed. Generate reports or model a new unit cell."}

            if phase:
                phase("Running Simulation", "Starting the HFSS solve for the loaded unit cell.", 0.30)
            log("Starting HFSS simulation solve...")
            simulation_result = self._run_backend_call_with_watchdog(
                target=backend.run_simulation_step2,
                log=log,
                timeout_sec=HFSS_SIMULATION_TIMEOUT_SEC,
                heartbeat_sec=HFSS_SIMULATION_HEARTBEAT_SEC,
                timeout_reason=(
                    "HFSS stopped responding while MetaClaw was running the solve. "
                    "MetaClaw force-closed the owned HFSS session so you can retry cleanly."
                ),
                activity_label="simulation solve",
            )
            self._state.last_result = {
                **(self._state.last_result or {}),
                "simulation": simulation_result,
            }
            if not simulation_result.get("success"):
                return {"success": False, "error": simulation_result.get("error", "HFSS simulation failed."), "simulation": simulation_result}

            self._state.simulation_finished = True
            self._state.hfss_running = True
            if phase:
                phase("Simulation Complete", "HFSS solve finished. Ready to generate reports.", 1.0)
            log("HFSS simulation finished successfully.")
            return {
                "success": True,
                "message": "Simulation completed. Click 'Generate Reports' for S-parameter data.",
                "simulation": simulation_result,
            }

    def generate_reports(
        self,
        log: Callable[[str], None],
        phase: Optional[Callable[[str, str, float], None]] = None,
    ) -> Dict[str, Any]:
        with self._lock:
            if not self._state.simulation_started:
                return {"success": False, "error": "No simulation has been started. Click Model Unit Cell first."}
            if not self._state.simulation_finished:
                return {"success": False, "error": "The HFSS simulation is still running. Wait for it to finish before generating reports."}

            if phase:
                phase("Generating Reports", "Extracting S11, S12, S21, and S22 amplitude/phase data.", 0.82)

            report_result = self._run_backend_call_with_watchdog(
                target=backend.generate_report_step3,
                log=log,
                timeout_sec=HFSS_REPORT_TIMEOUT_SEC,
                heartbeat_sec=HFSS_REPORT_HEARTBEAT_SEC,
                timeout_reason=(
                    "HFSS stopped responding while MetaClaw was extracting solved S-parameter data. "
                    "MetaClaw force-closed the owned HFSS session so you can retry cleanly."
                ),
                activity_label="report generation",
            )
            if not report_result.get("success"):
                return report_result

            csv_file = Path(str(report_result.get("csv_file") or "")).resolve()
            report_dir = csv_file.parent
            created_reports = list(report_result.get("report_plots") or [])
            available_terms: List[str] = []
            raw_s11 = report_result.get("s11") or []
            raw_s21 = report_result.get("s21") or []
            if raw_s11:
                available_terms.append("S11")
            if raw_s21 and any(abs(complex(value)) > 0 for value in raw_s21):
                available_terms.append("S21")

            self._state.reports_generated = True
            self._state.last_report_file = str(csv_file)
            self._state.last_report_dir = str(report_dir)
            self._state.last_result = {
                "csv_file": str(csv_file),
                "report_names": created_reports,
                "available_terms": available_terms,
            }
            log(f"Saved report CSV: {csv_file}")
            if created_reports:
                log(f"Created HFSS report plots: {', '.join(created_reports)}")
            return {
                "success": True,
                "message": str(report_result.get("message") or "S-parameter reports generated successfully."),
                "csv_file": str(csv_file),
                "report_dir": str(report_dir),
                "available_terms": available_terms,
                "report_names": created_reports,
            }

    def _extract_report_matrix(self, hfss, log: Callable[[str], None]) -> Dict[str, Any]:
        reference_freq = None
        frame_data: Dict[str, np.ndarray] = {}
        expressions_used: Dict[str, str] = {}
        setup_name = None

        for term, candidates in S_PARAMETER_CANDIDATES.items():
            freq_values, complex_values, expression, resolved_setup = self._extract_term(hfss, term, candidates)
            if expression:
                expressions_used[term] = expression
            if resolved_setup and setup_name is None:
                setup_name = resolved_setup
            if freq_values is not None and complex_values is not None:
                if reference_freq is None:
                    reference_freq = freq_values
                frame_data[f"{term}_Amplitude_dB"] = 20.0 * np.log10(np.clip(np.abs(complex_values), 1e-12, None))
                frame_data[f"{term}_Phase_deg"] = np.degrees(np.angle(complex_values))
                log(f"Extracted {term} using expression {expression}.")
            else:
                log(f"WARN: {term} could not be extracted from the solved design.")

        if reference_freq is None:
            return {"success": False, "error": "No solved S-parameter data was available for report generation."}

        dataframe = pd.DataFrame({"Frequency_GHz": reference_freq})
        available_terms: List[str] = []
        for term in S_PARAMETER_CANDIDATES:
            amp_key = f"{term}_Amplitude_dB"
            phase_key = f"{term}_Phase_deg"
            if amp_key in frame_data and phase_key in frame_data:
                dataframe[amp_key] = frame_data[amp_key]
                dataframe[phase_key] = frame_data[phase_key]
                available_terms.append(term)
            else:
                dataframe[amp_key] = np.nan
                dataframe[phase_key] = np.nan

        return {
            "success": True,
            "dataframe": dataframe,
            "available_terms": available_terms,
            "expressions": expressions_used,
            "setup_name": setup_name or "Setup1 : Sweep1",
        }

    def _extract_term(self, hfss, term: str, expressions: List[str]) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], Optional[str], Optional[str]]:
        for setup_name in SETUP_CANDIDATES:
            for expression in expressions:
                try:
                    solution = hfss.post.get_solution_data(
                        expressions=[expression],
                        setup_sweep_name=setup_name,
                        context=None,
                    )
                    if solution in (None, False):
                        continue
                    frequencies = self._solution_frequencies(solution)
                    if frequencies is None or len(frequencies) == 0:
                        continue
                    values = self._solution_complex_values(hfss, solution, expression, setup_name)
                    if values is None or len(values) == 0:
                        continue
                    return frequencies, values, expression, setup_name
                except Exception:
                    continue
        return None, None, None, None

    def _solution_frequencies(self, solution) -> Optional[np.ndarray]:
        try:
            if hasattr(solution, "primary_sweep_values") and solution.primary_sweep_values is not None:
                return np.array(list(solution.primary_sweep_values), dtype=float)
        except Exception:
            pass
        try:
            sweeps = getattr(solution, "sweeps", None) or {}
            for key, values in sweeps.items():
                if "freq" in str(key).lower():
                    return np.array(list(values), dtype=float)
        except Exception:
            pass
        try:
            intrinsics = getattr(solution, "intrinsics", None) or {}
            for key, values in intrinsics.items():
                if "freq" in str(key).lower():
                    return np.array(list(values), dtype=float)
        except Exception:
            pass
        return None

    def _solution_complex_values(self, hfss, solution, expression: str, setup_name: str) -> Optional[np.ndarray]:
        try:
            real = backend.solution_component(solution, expression, "real")
            imag = backend.solution_component(solution, expression, "imag")
            return real + 1j * imag
        except Exception:
            pass

        try:
            re_expression = f"re({expression})"
            im_expression = f"im({expression})"
            alt = hfss.post.get_solution_data(
                expressions=[re_expression, im_expression],
                setup_sweep_name=setup_name,
                context=None,
            )
            real = backend.solution_component(alt, re_expression, "real")
            imag = backend.solution_component(alt, im_expression, "real")
            return real + 1j * imag
        except Exception:
            return None

    def _create_hfss_reports(self, hfss, expressions: Dict[str, str], setup_name: str, log: Callable[[str], None]) -> List[str]:
        created: List[str] = []
        for term, expression in expressions.items():
            report_specs = [
                (f"{term}_Amplitude_dB", f"dB({expression})"),
                (f"{term}_Phase_deg", f"ang_deg({expression})"),
            ]
            for report_name, report_expression in report_specs:
                try:
                    hfss.post.create_report(
                        expressions=[report_expression],
                        domain="Sweep",
                        plot_type="Rectangular Plot",
                        setup_sweep_name=setup_name,
                    )
                    created.append(report_name)
                except TypeError:
                    try:
                        hfss.post.create_report(
                            expressions=[report_expression],
                            domain="Sweep",
                            plot_type="Rectangular Plot",
                        )
                        created.append(report_name)
                    except Exception as exc:
                        log(f"WARN: Could not create HFSS report {report_name}: {exc}")
                except Exception as exc:
                    log(f"WARN: Could not create HFSS report {report_name}: {exc}")
        return created


# ---------------------------------------------------------------------------
# EngineBackend adapter — registers HFSSModeler into the engine registry
# ---------------------------------------------------------------------------
from modules.engine_registry import EngineBackend, register_engine, load_skill_json
from modules.simulation_outcome import failure_outcome


class HfssEngineBackend(EngineBackend):
    """Fail-closed compatibility identifier for the retired legacy HFSS path.

    Authoritative HFSS execution uses validated SimIR/canonical input and the
    hash-bound ``hfss_simir`` lifecycle.  The stateful modeler cannot satisfy
    that evidence contract and therefore cannot start, model, solve, or report
    through the registered ``hfss`` engine.
    """

    engine_name = "hfss"

    def __init__(self, modeler: HFSSModeler) -> None:
        self._modeler = modeler

    @staticmethod
    def _blocked(stage: str, log: Callable[[str], None]) -> Dict[str, Any]:
        message = (
            "Legacy HFSS execution is disabled because it does not use the canonical "
            "hash-bound runtime, project, preflight, license, solve, and result-evidence "
            "lifecycle. Use an hfss_simir/canonical HFSS skill. No AEDT process was started."
        )
        log(f"[hfss] {message}")
        return {
            "success": False,
            "engine": "hfss",
            "stage": stage,
            "execution_mode": "blocked",
            "allow_launch": False,
            "launch_attempted": False,
            "native_executed": False,
            "solver_execution_verified": False,
            "result_semantics_verified": False,
            "outcome_contract": failure_outcome(stage),
            "failure": {
                "category": "legacy_solver_execution_disabled",
                "message": message,
                "retryable": False,
                "evidence": [],
            },
            "error": message,
            "message": message,
        }

    def _merge_overrides(self, skill_key: str, overrides: Dict[str, Any]) -> Dict[str, Any]:
        """Merge skill defaults with caller-supplied overrides."""
        params = dict(self._modeler.default_params(skill_key))
        params.update({k: v for k, v in overrides.items() if v is not None and v != ""})
        params.setdefault("pattern_type", skill_key)
        return params

    def start(self, log, phase=None):
        return self._blocked("legacy_hfss_start_blocked", log)

    def stop(self, log, phase=None):
        return self._modeler.close_hfss(log=log, phase=phase)

    def model(self, skill_key, overrides, log, phase=None):
        return self._blocked("legacy_hfss_model_blocked", log)

    def solve(self, log, phase=None):
        return self._blocked("legacy_hfss_solve_blocked", log)

    def report(self, log, phase=None):
        return self._blocked("legacy_hfss_report_blocked", log)
