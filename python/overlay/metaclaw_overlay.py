"""
MetaClaw floating overlay.

Compact always-on-top Tkinter window for quick status, command entry, and
session controls. It talks to the TypeScript overlay control server on port
18765 and sends chat/command text to the Flask Web UI API.
"""

from __future__ import annotations

import ipaddress
from metaclaw_core.yaml_io import loads, dumps, YamlError
import os
import threading
import time
import tkinter as tk
import webbrowser
from tkinter import ttk
from typing import Any
from urllib import request
from urllib.error import HTTPError, URLError
from urllib.parse import quote, urlsplit


def _overlay_port_from_environment() -> int:
    raw = os.environ.get("METACLAW_OVERLAY_PORT", "18765").strip()
    try:
        port = int(raw)
    except ValueError:
        return 18765
    return port if 1 <= port <= 65535 else 18765


OVERLAY_PORT = _overlay_port_from_environment()
POLL_INTERVAL_MS = 2000
MAX_ACTIVITY_LINES = 3
MAX_OWNER_POLL_FAILURES = 3

NOTIFY_OPTIONS: list[tuple[str, int]] = [
    ("1 min", 60_000),
    ("5 min", 300_000),
    ("15 min", 900_000),
    ("30 min", 1_800_000),
    ("1 hr", 3_600_000),
]

BG_DARK = "#1a1a2e"
BG_PANEL = "#16213e"
BG_BUTTON = "#0f3460"
BG_BUTTON_HOV = "#1a4a80"
ACCENT_BLUE = "#4facfe"
ACCENT_PAUSE = "#f9ca24"
ACCENT_EXIT = "#e84393"
TEXT_PRIMARY = "#e0e0e0"
TEXT_MUTED = "#8a8a9a"
TEXT_TIME = "#6a6a8a"
DOT_GREEN = "#00d26a"
DOT_YELLOW = "#f9ca24"
DOT_RED = "#ff6b6b"

WINDOW_W = 430
WINDOW_H = 228
TITLE_BAR_H = 30


def _is_trusted_loopback_http_url(url: str) -> bool:
    try:
        parsed = urlsplit(url)
        if parsed.scheme.casefold() != "http" or not parsed.hostname:
            return False
        if parsed.username is not None or parsed.password is not None or parsed.fragment:
            return False
        _ = parsed.port  # Reject malformed/out-of-range ports.
        return ipaddress.ip_address(parsed.hostname).is_loopback
    except (ValueError, TypeError):
        return False


def _loopback_origin(url: str) -> str | None:
    try:
        parsed = urlsplit(url.strip())
        if not _is_trusted_loopback_http_url(url):
            return None
        host = ipaddress.ip_address(str(parsed.hostname))
        host_text = f"[{host.compressed}]" if host.version == 6 else host.compressed
        port_text = f":{parsed.port}" if parsed.port is not None else ""
        return f"http://{host_text}{port_text}"
    except (ValueError, TypeError):
        return None


def _normalized_loopback_base_url(url: str) -> str | None:
    try:
        parsed = urlsplit(url.strip())
        if (
            not _is_trusted_loopback_http_url(url)
            or parsed.path not in ("", "/")
            or parsed.query
        ):
            return None
        return _loopback_origin(url)
    except (ValueError, TypeError):
        return None


def _configured_flask_base_url() -> str | None:
    explicit = os.environ.get("METACLAW_WEB_UI_URL", "").strip()
    if explicit:
        return _normalized_loopback_base_url(explicit)
    for key in ("METACLAW_FLASK_PORT", "FLASK_PORT"):
        raw = os.environ.get(key, "").strip()
        if raw.isdigit() and len(raw) <= 5:
            port = int(raw)
            if 1 <= port <= 65_535:
                return f"http://127.0.0.1:{port}"
    return None


def _yaml_request(url: str, payload: dict[str, Any] | None = None, timeout: float = 2.0) -> dict[str, Any] | None:
    try:
        parsed_url = urlsplit(url)
    except (ValueError, TypeError):
        return None
    is_control_request = parsed_url.path.startswith(("/api/", "/overlay/"))
    if is_control_request and not _is_trusted_loopback_http_url(url):
        return None
    data = dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/yaml; charset=utf-8", "Accept": "application/yaml"}
    control_token = os.environ.get("METACLAW_CONTROL_TOKEN", "").strip()
    if parsed_url.path.startswith("/api/") and control_token:
        configured_origin = _configured_flask_base_url()
        if configured_origin is None or _loopback_origin(url) != configured_origin:
            return None
        headers["X-MetaClaw-Control-Token"] = control_token
    overlay_token = os.environ.get("METACLAW_OVERLAY_TOKEN", "").strip()
    if parsed_url.path.startswith("/overlay/") and overlay_token:
        headers["X-MetaClaw-Overlay-Token"] = overlay_token
    req = request.Request(
        url,
        data=data,
        headers=headers,
        method="POST" if payload is not None else "GET",
    )
    try:
        with request.urlopen(req, timeout=timeout) as resp:
            if resp.headers.get_content_type() != "application/yaml":
                return None
            body = resp.read(16 * 1024 * 1024 + 1)
            if len(body) > 16 * 1024 * 1024:
                return None
            if not body:
                return {}
            parsed = loads(body)
            return parsed if isinstance(parsed, dict) else {}
    except (HTTPError, URLError, OSError, YamlError):
        return None


def _get_state() -> dict[str, Any] | None:
    return _yaml_request(f"http://127.0.0.1:{OVERLAY_PORT}/overlay/state", timeout=1.2)


def _post_overlay_command(cmd: str, notify_interval_ms: int) -> bool:
    result = _yaml_request(
        f"http://127.0.0.1:{OVERLAY_PORT}/overlay/command",
        {"cmd": cmd, "notifyInterval": notify_interval_ms},
        timeout=1.5,
    )
    return result is not None


def _candidate_flask_urls() -> list[str]:
    explicit = os.environ.get("METACLAW_WEB_UI_URL", "").strip()
    if explicit:
        normalized = _normalized_loopback_base_url(explicit)
        return [normalized] if normalized is not None else []

    configured = _configured_flask_base_url()
    if configured is not None:
        return [configured]

    # Discovery is permitted only for an unauthenticated development helper.
    # A token-bearing helper must never disclose its capability while probing.
    if os.environ.get("METACLAW_CONTROL_TOKEN", "").strip():
        return []

    ports = list(range(8505, 8511))

    seen: set[int] = set()
    urls: list[str] = []
    for port in ports:
        if port in seen:
            continue
        seen.add(port)
        urls.append(f"http://127.0.0.1:{port}")
    return urls


def _resolve_flask_url() -> str | None:
    candidates = _candidate_flask_urls()
    for base_url in candidates:
        if _yaml_request(f"{base_url}/api/state", timeout=0.45) is not None:
            return base_url
    return candidates[0] if candidates else None


def _post_flask_api(path: str, payload: dict[str, Any] | None = None, timeout: float = 4.0) -> dict[str, Any] | None:
    base_url = _resolve_flask_url()
    if base_url is None:
        return None
    return _yaml_request(f"{base_url}{path}", payload, timeout=timeout)


class MetaClawOverlay:
    def __init__(self) -> None:
        self.root = tk.Tk()
        self._paused = False
        self._connected = False
        self._close_requested = False
        self._maximized = False
        self._normal_geometry = ""
        self._notify_interval_ms = NOTIFY_OPTIONS[1][1]

        self._setup_window()
        self._build_ui()
        self._start_drag_support()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close_overlay)

        self._poll_thread = threading.Thread(
            target=self._poll_loop,
            daemon=True,
            name="metaclaw-overlay-poll",
        )
        self._poll_thread.start()

    def _setup_window(self) -> None:
        root = self.root
        root.title("MetaClaw")
        root.resizable(False, False)
        root.overrideredirect(True)
        root.wm_attributes("-topmost", True)
        root.wm_attributes("-alpha", 0.9)
        root.configure(bg=BG_DARK)

        sw = root.winfo_screenwidth()
        x = sw - WINDOW_W - 12
        root.geometry(f"{WINDOW_W}x{WINDOW_H}+{x}+12")

    def _build_ui(self) -> None:
        root = self.root
        pad_x = 8

        self._header = tk.Frame(root, bg=BG_PANEL, height=TITLE_BAR_H)
        self._header.pack(fill=tk.X, side=tk.TOP)
        self._header.pack_propagate(False)

        self._dot = tk.Canvas(self._header, width=10, height=10, bg=BG_PANEL, highlightthickness=0)
        self._dot.pack(side=tk.LEFT, padx=(9, 4), pady=10)
        self._dot_id = self._dot.create_oval(1, 1, 9, 9, fill=DOT_YELLOW, outline="")

        self._title_label = tk.Label(
            self._header,
            text="MetaClaw",
            bg=BG_PANEL,
            fg=TEXT_PRIMARY,
            font=("Segoe UI", 10, "bold"),
        )
        self._title_label.pack(side=tk.LEFT)

        self._close_btn = self._title_button("x", self._on_close_overlay, ACCENT_EXIT)
        self._close_btn.pack(side=tk.RIGHT, padx=(2, 6), pady=4)
        self._max_btn = self._title_button("[]", self._on_toggle_maximize, ACCENT_BLUE)
        self._max_btn.pack(side=tk.RIGHT, padx=2, pady=4)
        self._min_btn = self._title_button("_", self._on_minimize, TEXT_MUTED)
        self._min_btn.pack(side=tk.RIGHT, padx=2, pady=4)

        self._conn_label = tk.Label(
            self._header,
            text="offline",
            bg=BG_PANEL,
            fg=DOT_RED,
            font=("Segoe UI", 8),
        )
        self._conn_label.pack(side=tk.RIGHT, padx=6)

        self._summary_label = tk.Label(
            root,
            text="Status: connecting | Agents: - | Workflow: -",
            bg=BG_DARK,
            fg=TEXT_PRIMARY,
            font=("Segoe UI", 8),
            anchor="w",
            justify="left",
        )
        self._summary_label.pack(fill=tk.X, padx=pad_x, pady=(6, 2))

        log_frame = tk.Frame(root, bg=BG_PANEL, highlightthickness=1, highlightbackground=BG_BUTTON)
        log_frame.pack(fill=tk.X, padx=pad_x, pady=(2, 4))

        self._activity_text = tk.Text(
            log_frame,
            height=MAX_ACTIVITY_LINES,
            bg=BG_PANEL,
            fg=TEXT_PRIMARY,
            font=("Consolas", 8),
            bd=0,
            padx=5,
            pady=3,
            state=tk.DISABLED,
            wrap=tk.WORD,
            cursor="arrow",
            highlightthickness=0,
            relief=tk.FLAT,
        )
        self._activity_text.pack(fill=tk.X)
        self._activity_text.tag_config("time", foreground=TEXT_TIME, font=("Consolas", 7))
        self._activity_text.tag_config("msg", foreground=TEXT_PRIMARY, font=("Consolas", 8))

        input_frame = tk.Frame(root, bg=BG_DARK)
        input_frame.pack(fill=tk.X, padx=pad_x, pady=(0, 4))

        self._command_var = tk.StringVar()
        self._command_entry = tk.Entry(
            input_frame,
            textvariable=self._command_var,
            bg=BG_PANEL,
            fg=TEXT_PRIMARY,
            insertbackground=TEXT_PRIMARY,
            relief=tk.FLAT,
            font=("Segoe UI", 8),
        )
        self._command_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=4)
        self._command_entry.bind("<Return>", self._on_send_command)

        self._send_btn = self._make_button(input_frame, "Send", ACCENT_BLUE, self._on_send_command)
        self._send_btn.pack(side=tk.LEFT, padx=(4, 0))

        controls = tk.Frame(root, bg=BG_DARK)
        controls.pack(fill=tk.X, padx=pad_x, pady=(0, 4))

        self._web_btn = self._make_button(controls, "Web UI", ACCENT_BLUE, self._on_open_web_ui)
        self._web_btn.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(0, 3))
        self._pause_btn = self._make_button(controls, "Pause", ACCENT_PAUSE, self._on_pause)
        self._pause_btn.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=3)
        self._resume_btn = self._make_button(controls, "Resume", DOT_GREEN, self._on_resume)
        self._resume_btn.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=3)
        self._resume_btn.configure(state=tk.DISABLED, bg=BG_PANEL)
        self._exit_btn = self._make_button(controls, "Exit", ACCENT_EXIT, self._on_exit_session)
        self._exit_btn.pack(side=tk.LEFT, expand=True, fill=tk.X, padx=(3, 0))

        notify_frame = tk.Frame(root, bg=BG_DARK)
        notify_frame.pack(fill=tk.X, padx=pad_x, pady=(0, 4))

        tk.Label(
            notify_frame,
            text="Notify:",
            bg=BG_DARK,
            fg=TEXT_MUTED,
            font=("Segoe UI", 8),
        ).pack(side=tk.LEFT)

        self._notify_var = tk.StringVar(value=NOTIFY_OPTIONS[1][0])
        style = ttk.Style()
        style.theme_use("clam")
        style.configure(
            "Dark.TCombobox",
            fieldbackground=BG_BUTTON,
            background=BG_BUTTON,
            foreground=TEXT_PRIMARY,
            arrowcolor=ACCENT_BLUE,
            bordercolor=BG_PANEL,
            lightcolor=BG_BUTTON,
            darkcolor=BG_BUTTON,
            selectbackground=BG_BUTTON,
            selectforeground=TEXT_PRIMARY,
        )
        self._notify_combo = ttk.Combobox(
            notify_frame,
            textvariable=self._notify_var,
            values=[opt[0] for opt in NOTIFY_OPTIONS],
            state="readonly",
            width=7,
            style="Dark.TCombobox",
            font=("Segoe UI", 8),
        )
        self._notify_combo.pack(side=tk.LEFT, padx=(5, 0))
        self._notify_combo.bind("<<ComboboxSelected>>", self._on_notify_change)

    def _title_button(self, text: str, command: Any, color: str) -> tk.Button:
        return tk.Button(
            self._header,
            text=text,
            command=command,
            bg=BG_PANEL,
            fg=color,
            activebackground=BG_BUTTON_HOV,
            activeforeground=TEXT_PRIMARY,
            relief=tk.FLAT,
            font=("Segoe UI", 8, "bold"),
            padx=6,
            pady=0,
            cursor="hand2",
            bd=0,
        )

    def _make_button(self, parent: tk.Widget, text: str, color: str, command: Any) -> tk.Button:
        return tk.Button(
            parent,
            text=text,
            command=command,
            bg=color,
            fg=BG_DARK,
            activebackground=BG_BUTTON_HOV,
            activeforeground=TEXT_PRIMARY,
            relief=tk.FLAT,
            font=("Segoe UI", 8, "bold"),
            padx=5,
            pady=3,
            cursor="hand2",
            bd=0,
        )

    def _start_drag_support(self) -> None:
        self._drag_x = 0
        self._drag_y = 0
        for widget in (self._header, self._title_label, self._dot):
            widget.bind("<ButtonPress-1>", self._drag_start)
            widget.bind("<B1-Motion>", self._drag_move)

    def _drag_start(self, event: tk.Event) -> None:  # type: ignore[type-arg]
        self._drag_x = event.x_root - self.root.winfo_x()
        self._drag_y = event.y_root - self.root.winfo_y()

    def _drag_move(self, event: tk.Event) -> None:  # type: ignore[type-arg]
        if self._maximized:
            return
        x = event.x_root - self._drag_x
        y = event.y_root - self._drag_y
        self.root.geometry(f"+{x}+{y}")

    def _poll_loop(self) -> None:
        owner_poll_failures = 0
        while True:
            state = _get_state()
            owner_poll_failures = owner_poll_failures + 1 if state is None else 0
            try:
                self.root.after(0, self._apply_state, state)
                if owner_poll_failures >= MAX_OWNER_POLL_FAILURES:
                    # The capability-authenticated Node control server is the
                    # sole process owner. If it disappears, self-terminate so
                    # an abrupt parent exit cannot leave an orphan Tk window.
                    self.root.after(0, self.root.destroy)
                    return
            except tk.TclError:
                return
            time.sleep(POLL_INTERVAL_MS / 1000)

    def _apply_state(self, state: dict[str, Any] | None) -> None:
        if state is None:
            self._connected = False
            self._conn_label.configure(text="offline", fg=DOT_RED)
            self._dot.itemconfigure(self._dot_id, fill=DOT_RED)
            self._summary_label.configure(text="Status: engine unreachable | Agents: - | Workflow: -")
            return

        self._connected = True
        paused = bool(state.get("paused", False))
        status = str(state.get("status") or "running")
        backend_state = str(state.get("backendState") or "online").lower()
        current_op = str(state.get("currentOp") or ("Paused" if paused else "Idle"))
        agents = state.get("agents", [])
        workflow = state.get("activeWorkflow")
        messages = state.get("messages", [])

        if backend_state == "offline" or status == "stopped":
            dot_color = DOT_RED
            conn_text = "offline"
            conn_color = DOT_RED
        elif paused:
            dot_color = DOT_YELLOW
            conn_text = "paused"
            conn_color = DOT_YELLOW
        else:
            dot_color = DOT_GREEN
            conn_text = "online"
            conn_color = DOT_GREEN

        self._dot.itemconfigure(self._dot_id, fill=dot_color)
        self._conn_label.configure(text=conn_text, fg=conn_color)
        self._summary_label.configure(
            text=f"Status: {self._shorten(current_op, 28)} | Agents: {self._agents_line(agents)} | Workflow: {self._workflow_line(workflow)}"
        )

        if paused != self._paused:
            self._paused = paused
            self._pause_btn.configure(state=tk.DISABLED if paused else tk.NORMAL, bg=BG_PANEL if paused else ACCENT_PAUSE)
            self._resume_btn.configure(state=tk.NORMAL if paused else tk.DISABLED, bg=DOT_GREEN if paused else BG_PANEL)

        self._refresh_activity(messages[-MAX_ACTIVITY_LINES:])

    def _refresh_activity(self, messages: list[dict[str, str]]) -> None:
        self._activity_text.configure(state=tk.NORMAL)
        self._activity_text.delete("1.0", tk.END)
        for msg in messages:
            time_str = str(msg.get("time", ""))
            text = str(msg.get("text", ""))
            if time_str:
                self._activity_text.insert(tk.END, f"[{time_str}] ", "time")
            self._activity_text.insert(tk.END, f"{text}\n", "msg")
        self._activity_text.configure(state=tk.DISABLED)
        self._activity_text.see(tk.END)

    def _append_local_activity(self, text: str) -> None:
        self._activity_text.configure(state=tk.NORMAL)
        self._activity_text.insert(tk.END, f"{text}\n", "msg")
        lines = self._activity_text.get("1.0", tk.END).splitlines()[-MAX_ACTIVITY_LINES:]
        self._activity_text.delete("1.0", tk.END)
        for line in lines:
            self._activity_text.insert(tk.END, f"{line}\n", "msg")
        self._activity_text.configure(state=tk.DISABLED)
        self._activity_text.see(tk.END)

    def _agents_line(self, agents: Any) -> str:
        if not isinstance(agents, list) or not agents:
            return "-"
        parts: list[str] = []
        for agent in agents[:4]:
            if not isinstance(agent, dict):
                continue
            name = self._shorten(str(agent.get("name") or "?"), 10)
            state = str(agent.get("state") or "idle")
            mark = "*" if state == "running" else "!" if state == "error" else "-"
            parts.append(f"{mark}{name}")
        return " ".join(parts) if parts else "-"

    def _workflow_line(self, workflow: Any) -> str:
        if not isinstance(workflow, dict):
            return "-"
        phase = self._shorten(str(workflow.get("phase") or "?"), 14)
        iteration = workflow.get("iteration", 0)
        max_iterations = workflow.get("maxIterations", 0)
        score = workflow.get("score")
        bits = [f"{phase} {iteration}/{max_iterations}"]
        if score is not None:
            bits.append(f"s={score:.2f}" if isinstance(score, float) else f"s={score}")
        return " ".join(bits)

    def _shorten(self, text: str, max_len: int) -> str:
        text = " ".join(text.split())
        if len(text) <= max_len:
            return text
        return text[: max(0, max_len - 1)] + "~"

    def _current_notify_ms(self) -> int:
        label = self._notify_var.get()
        for opt_label, opt_ms in NOTIFY_OPTIONS:
            if opt_label == label:
                return opt_ms
        return NOTIFY_OPTIONS[1][1]

    def _on_notify_change(self, _event: Any = None) -> None:
        self._notify_interval_ms = self._current_notify_ms()

    def _on_pause(self) -> None:
        threading.Thread(
            target=_post_overlay_command,
            args=("pause", self._current_notify_ms()),
            daemon=True,
        ).start()
        self._append_local_activity("Pause requested.")

    def _on_resume(self) -> None:
        threading.Thread(
            target=_post_overlay_command,
            args=("resume", self._current_notify_ms()),
            daemon=True,
        ).start()
        self._append_local_activity("Resume requested.")

    def _on_send_command(self, _event: Any = None) -> None:
        command_text = self._command_var.get().strip()
        if not command_text:
            return
        self._command_var.set("")
        self._append_local_activity(f"> {command_text}")
        threading.Thread(target=self._send_command_worker, args=(command_text,), daemon=True).start()

    def _send_command_worker(self, command_text: str) -> None:
        result = _post_flask_api("/api/command", {"command": command_text}, timeout=6.0)
        if result is None:
            message = "Command failed: Web UI API unreachable."
        elif result.get("success") and result.get("job_id"):
            message = f"Queued job {result.get('job_id')}"
        elif result.get("success"):
            output = str(result.get("output") or "Command completed.")
            message = self._shorten(output.replace("\n", " | "), 140)
        else:
            message = f"Command failed: {result.get('error', 'unknown error')}"
        try:
            self.root.after(0, self._append_local_activity, message)
        except tk.TclError:
            pass

    def _on_open_web_ui(self) -> None:
        url = _resolve_flask_url()
        if url is None:
            self._append_local_activity("Web UI unavailable: trusted endpoint is not configured.")
            return
        token = os.environ.get("METACLAW_CONTROL_TOKEN", "").strip()
        launch_url = (
            f"{url}/#metaclaw_token={quote(token, safe='')}" if token else url
        )
        webbrowser.open(launch_url)
        self._append_local_activity(f"Opening Web UI: {url}")

    def _on_minimize(self) -> None:
        self.root.overrideredirect(False)
        self.root.iconify()
        self.root.bind("<Map>", self._restore_titleless_after_minimize, add="+")

    def _restore_titleless_after_minimize(self, _event: Any = None) -> None:
        if self.root.state() == "normal":
            self.root.after(20, lambda: self.root.overrideredirect(True))

    def _on_toggle_maximize(self) -> None:
        if self._maximized:
            if self._normal_geometry:
                self.root.geometry(self._normal_geometry)
            self._maximized = False
            self._max_btn.configure(text="[]")
            return

        self._normal_geometry = self.root.geometry()
        sw = self.root.winfo_screenwidth()
        sh = self.root.winfo_screenheight()
        self.root.geometry(f"{max(WINDOW_W, sw - 24)}x{max(WINDOW_H, sh - 72)}+12+12")
        self._maximized = True
        self._max_btn.configure(text="<>")

    def _on_close_overlay(self) -> None:
        self._close_requested = True
        self.root.destroy()

    def _on_exit_session(self) -> None:
        self._append_local_activity("Exit requested.")

        def worker() -> None:
            _post_overlay_command("shutdown", self._current_notify_ms())
            try:
                self.root.after(0, self.root.destroy)
            except tk.TclError:
                pass

        threading.Thread(target=worker, daemon=True).start()

    def run(self) -> None:
        self.root.mainloop()


if __name__ == "__main__":
    app = MetaClawOverlay()
    app.run()
