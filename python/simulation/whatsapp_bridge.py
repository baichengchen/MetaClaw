"""
WhatsApp Bridge for MetaClaw Web UI.
Manages a whatsapp-web.js session via a Node.js subprocess.
"""
from __future__ import annotations

from metaclaw_core.yaml_frame import encode_frame, read_frames
import os
import shutil
import subprocess
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

ROOT = Path(__file__).resolve().parent
# Prefer the bundled version (has all deps inlined, no node_modules needed)
_NODE_HELPER_BUNDLED = ROOT / "whatsapp_helper_bundled.cjs"
_NODE_HELPER_SRC = ROOT / "whatsapp_node_helper.mjs"
MAX_LOG = 200
_CHROMIUM_PROCESS_NAMES = {
    "chrome.exe",
    "chromium.exe",
    "msedge.exe",
    "chrome",
    "chromium",
    "msedge",
}


def _normalized_path_text(value: str) -> str:
    """Normalize path-like process arguments for ownership checks."""

    return os.path.normcase(os.path.abspath(value)).replace("\\", "/").rstrip("/")


def _argument_references_session(argument: str, session_dir: str) -> bool:
    """Return true only when an argv token contains the bounded session path."""

    session = _normalized_path_text(session_dir)
    token = os.path.normcase(str(argument)).replace("\\", "/").strip().strip('"')
    start = token.find(session)
    if start < 0:
        return False
    before_ok = start == 0 or token[start - 1] in {'=', '"', "'"}
    end = start + len(session)
    after_ok = end == len(token) or token[end] in {"/", '"', "'"}
    return before_ok and after_ok


def _is_owned_session_chromium(process_info: Dict[str, Any], session_dir: str) -> bool:
    """Identify Chromium by both executable name and its session argv."""

    name = str(process_info.get("name") or "").strip().lower()
    command_line = process_info.get("cmdline")
    return name in _CHROMIUM_PROCESS_NAMES and isinstance(command_line, (list, tuple)) and any(
        isinstance(argument, str) and _argument_references_session(argument, session_dir)
        for argument in command_line
    )


class WhatsAppBridge:
    def __init__(self, project_root: str, debug_log: Callable[[str], None] | None = None):
        self.project_root = project_root
        self._process: Optional[subprocess.Popen] = None
        self._status: Dict[str, Any] = {"state": "disconnected", "qr": None, "error": None}
        self._messages: List[Dict[str, str]] = []
        self._lock = threading.RLock()
        self._stdin_lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._stderr_thread: Optional[threading.Thread] = None
        self._command_handler: Optional[Callable[[str], str]] = None
        self._debug_log = debug_log or (lambda msg: None)

    def _dbg(self, msg: str):
        self._debug_log(f"[WhatsApp] {msg}")

    @property
    def has_saved_session(self) -> bool:
        """Check if a previous WhatsApp session exists on disk."""
        session_dir = os.path.join(self.project_root, ".metaclaw", "whatsapp-session", "session")
        if not os.path.isdir(session_dir):
            return False
        # LocalAuth stores IndexedDB data when authenticated
        default_dir = os.path.join(session_dir, "Default")
        return os.path.isdir(default_dir)

    @property
    def status(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._status)

    def get_messages(self, since: int = 0) -> List[Dict[str, str]]:
        with self._lock:
            return list(self._messages[since:])

    @property
    def message_count(self) -> int:
        with self._lock:
            return len(self._messages)

    def set_command_handler(self, handler: Callable[[str], str]):
        self._command_handler = handler

    def _log_msg(self, direction: str, sender: str, text: str):
        ts = datetime.now().strftime("%H:%M:%S")
        with self._lock:
            self._messages.append({"time": ts, "direction": direction, "sender": sender, "text": text})
            if len(self._messages) > MAX_LOG:
                del self._messages[:-MAX_LOG]

    def _send_to_node(self, data: dict):
        if self._process and self._process.poll() is None and self._process.stdin:
            try:
                with self._stdin_lock:
                    self._process.stdin.write(encode_frame(data))
                    self._process.stdin.flush()
            except Exception as e:
                self._dbg(f"stdin write error: {e}")

    def send_message(self, number: str, text: str):
        self._send_to_node({"action": "send", "to": number, "text": text})
        self._log_msg("out", "MetaClaw", text[:200])

    def start(self) -> bool:
        if self._process and self._process.poll() is None:
            self._dbg("Already running")
            return True

        # Find the helper script — prefer bundled (no node_modules needed)
        helper = None
        bundled = False
        candidates = [
            (_NODE_HELPER_BUNDLED, True),
            (Path(self.project_root) / "python" / "simulation" / "whatsapp_helper_bundled.cjs", True),
            (_NODE_HELPER_SRC, False),
            (Path(self.project_root) / "python" / "simulation" / "whatsapp_node_helper.mjs", False),
        ]
        for c, is_bundled in candidates:
            if c.exists():
                helper = c
                bundled = is_bundled
                break

        if not helper:
            err = f"WhatsApp helper not found. Searched: {[str(c) for c, _ in candidates]}"
            self._dbg(err)
            with self._lock:
                self._status = {"state": "error", "qr": None, "error": err}
            return False

        # Find node executable
        node_exe = shutil.which("node")
        if not node_exe:
            err = "Node.js not found in PATH. Install Node.js 22.12+ from https://nodejs.org"
            self._dbg(err)
            with self._lock:
                self._status = {"state": "error", "qr": None, "error": err}
            return False

        # For bundled helper, any cwd works (deps are inlined).
        # For source helper, need a cwd with node_modules.
        cwd = Path(self.project_root)
        if not bundled:
            cwd_candidates = [
                Path(self.project_root),
                ROOT.parent.parent,
            ]
            found_cwd = None
            for c in cwd_candidates:
                if (c / "node_modules" / "whatsapp-web.js").exists():
                    found_cwd = c
                    break
            if not found_cwd:
                err = f"node_modules/whatsapp-web.js not found (needed for unbundled helper)"
                self._dbg(err)
                with self._lock:
                    self._status = {"state": "error", "qr": None, "error": err}
                return False
            cwd = found_cwd

        self._dbg(f"Starting: node={node_exe}, helper={helper} (bundled={bundled}), cwd={cwd}")

        with self._lock:
            self._status = {"state": "starting", "qr": None, "error": None}

        self._thread = threading.Thread(target=self._run_node, args=(str(node_exe), str(helper), str(cwd)), daemon=True)
        self._thread.start()
        return True

    def stop(self, clear_session: bool = False):
        """Stop WhatsApp. If clear_session=True, wipe saved login so next connect shows QR."""
        if self._process and self._process.poll() is None:
            self._send_to_node({"action": "quit"})
            try:
                self._process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._process.kill()
                try:
                    self._process.wait(timeout=3)
                except Exception:
                    pass
        self._process = None

        # Kill any orphaned Chrome instances from our session
        session_dir = os.path.join(self.project_root, ".metaclaw", "whatsapp-session")
        self._kill_session_chrome(session_dir)

        if clear_session:
            self._wipe_session(session_dir)

        with self._lock:
            self._status = {"state": "disconnected", "qr": None, "error": None}
        self._dbg("Stopped" + (" (session cleared)" if clear_session else ""))

    def logout(self):
        """Disconnect AND wipe session — next connect will require a fresh QR scan."""
        self.stop(clear_session=True)
        self._dbg("Logged out (session wiped)")

    def _kill_session_chrome(self, session_dir: str):
        """Terminate only Chromium processes provably using our session path."""
        lockfile = os.path.join(session_dir, "session", "lockfile")
        if not os.path.exists(lockfile):
            return
        try:
            import psutil
        except ImportError as exc:
            self._dbg(f"Chrome cleanup skipped: psutil unavailable ({exc})")
            return

        owned = []
        try:
            for process in psutil.process_iter(["pid", "name", "cmdline"]):
                try:
                    if _is_owned_session_chromium(process.info, session_dir):
                        owned.append(process)
                except (psutil.NoSuchProcess, psutil.AccessDenied, OSError, ValueError):
                    continue
        except Exception as exc:
            self._dbg(f"Chrome cleanup inspection failed: {type(exc).__name__}: {exc}")
            return

        if not owned:
            self._dbg("No Chromium process could be attributed to the WhatsApp session; none terminated.")
            return

        for process in owned:
            try:
                process.terminate()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        _, alive = psutil.wait_procs(owned, timeout=5)
        for process in alive:
            try:
                process.kill()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        if alive:
            psutil.wait_procs(alive, timeout=3)
        self._dbg(f"Terminated {len(owned)} MetaClaw WhatsApp Chromium process(es).")

    def _wipe_session(self, session_dir: str):
        """Remove the saved WhatsApp session so next connect requires a fresh QR scan."""
        import shutil as _shutil
        if os.path.exists(session_dir):
            try:
                _shutil.rmtree(session_dir, ignore_errors=True)
                self._dbg(f"Session directory wiped: {session_dir}")
            except Exception as e:
                self._dbg(f"Could not wipe session: {e}")

    def _run_node(self, node_exe: str, helper: str, cwd: str):
        session_dir = os.path.join(self.project_root, ".metaclaw", "whatsapp-session")
        os.makedirs(session_dir, exist_ok=True)

        # Kill stale Chrome and clean lockfile before starting
        lockfile = os.path.join(session_dir, "session", "lockfile")
        if os.path.exists(lockfile):
            self._dbg("Found stale session lockfile, killing orphaned Chrome...")
            self._kill_session_chrome(session_dir)

        cmd = [node_exe, helper, "--session-dir", session_dir]
        self._dbg(f"Launching: {' '.join(cmd)}")
        self._dbg(f"CWD: {cwd}")

        try:
            self._process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                stdin=subprocess.PIPE,
                cwd=cwd,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except Exception as e:
            err = f"Failed to start Node.js: {e}"
            self._dbg(err)
            with self._lock:
                self._status = {"state": "error", "qr": None, "error": err}
            return

        self._dbg(f"Process started (PID {self._process.pid})")

        # Read stderr in a separate thread for debugging
        self._stderr_thread = threading.Thread(target=self._read_stderr, daemon=True)
        self._stderr_thread.start()

        # Binary framing preserves byte counts, Unicode and multiline text on Windows.
        for msg in self._read_events(self._process.stdout):

            event = msg.get("event")
            self._dbg(f"Event: {event}")

            if event == "qr":
                with self._lock:
                    self._status = {"state": "waiting_for_scan", "qr": msg.get("data"), "error": None}
            elif event == "authenticated":
                with self._lock:
                    self._status = {"state": "authenticated", "qr": None, "error": None}
            elif event == "ready":
                with self._lock:
                    self._status = {"state": "connected", "qr": None, "error": None}
                self._log_msg("sys", "System", "WhatsApp connected.")
            elif event == "disconnected":
                with self._lock:
                    self._status = {"state": "disconnected", "qr": None, "error": msg.get("data")}
                self._log_msg("sys", "System", f"Disconnected: {msg.get('data', '')}")
            elif event == "auth_failure":
                with self._lock:
                    self._status = {"state": "error", "qr": None, "error": f"Auth failed: {msg.get('data')}"}
            elif event == "error":
                with self._lock:
                    self._status = {"state": "error", "qr": None, "error": msg.get("data", "Unknown error")}
                self._dbg(f"Node error: {msg.get('data')}")
            elif event == "message":
                sender = msg.get("sender", "unknown")
                text = msg.get("text", "")
                if not text:
                    continue
                display_sender = sender.replace("@c.us", "")
                self._log_msg("in", f"+{display_sender}", text)
                if self._command_handler:
                    try:
                        reply = self._command_handler(text)
                        if reply:
                            self.send_message(sender, reply)
                    except Exception as e:
                        self.send_message(sender, f"Error: {e}")

        # Process ended — wait for it to fully exit and get the code
        try:
            exit_code = self._process.wait(timeout=5)
        except Exception:
            exit_code = self._process.poll()
        self._dbg(f"Process exited (code {exit_code})")

        # Collect any remaining stderr
        remaining_stderr = ""
        try:
            remaining_stderr = (self._process.stderr.read() or b"").decode("utf-8", errors="replace")
        except Exception:
            pass
        if remaining_stderr.strip():
            self._dbg(f"Final stderr: {remaining_stderr.strip()[:500]}")

        with self._lock:
            if self._status.get("state") not in ("disconnected", "error"):
                err_detail = remaining_stderr.strip()[:200] if remaining_stderr.strip() else f"exit code {exit_code}"
                self._status = {"state": "error", "qr": None, "error": f"Node.js process exited: {err_detail}"}

    def _read_events(self, stream):
        try:
            for message in read_frames(stream):
                if not isinstance(message, dict) or not isinstance(message.get("event"), str):
                    raise ValueError("WhatsApp event must be a mapping with an event name")
                for field in ("data", "sender", "text"):
                    if field in message and not isinstance(message[field], str):
                        raise ValueError("WhatsApp event text must be a string")
                yield message
        except (ValueError, UnicodeError) as exc:
            self._dbg(f"Invalid helper protocol: {exc}")
            with self._lock:
                self._status = {"state": "error", "qr": None, "error": "Invalid WhatsApp helper protocol"}
            # Request shutdown only from this owned helper; never repair/retry input.
            self._send_to_node({"action": "quit"})
            process = self._process
            if process is not None:
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=3)

    def _read_stderr(self):
        """Read stderr from the Node.js process and log it."""
        if not self._process or not self._process.stderr:
            return
        for line in iter(self._process.stderr.readline, b""):
            line = line.decode("utf-8", errors="replace").strip()
            if line:
                self._dbg(f"stderr: {line[:300]}")


_bridge: Optional[WhatsAppBridge] = None

def get_bridge(project_root: str = "", debug_log: Callable[[str], None] | None = None) -> WhatsAppBridge:
    global _bridge
    if _bridge is None:
        root = project_root or str(ROOT.parent.parent)
        _bridge = WhatsAppBridge(root, debug_log=debug_log)
    return _bridge
