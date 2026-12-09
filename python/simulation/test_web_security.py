from __future__ import annotations

import re
import shutil
import subprocess
import sys
from html.parser import HTMLParser
from pathlib import Path

import pytest
from metaclaw_core import yaml_io
from flask import Flask, jsonify, render_template, render_template_string, request

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from web_security import DEFAULT_MAX_REQUEST_BYTES, install_local_web_security


TEMPLATE_NAMES = (
    "3d",
    "calc",
    "challenges",
    "configurator",
    "fabrication",
    "gallery",
    "papers_search",
    "scene",
    "smith_chart",
    "terminology",
)

PRODUCTION_TEMPLATE_ROUTES = (
    "/",
    "/configurator",
    "/3d",
    "/scene",
    "/terminology",
    "/calc",
    "/learning-studio/papers",
    "/challenges",
    "/gallery",
    "/papers-search",
    "/fabrication",
    "/smith",
)


class _RenderedControlCollector(HTMLParser):
    """Collect user-facing control text and inline scripts from rendered HTML."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.button_text: list[str] = []
        self.placeholders: list[str] = []
        self.user_facing_text: list[str] = []
        self.control_attributes: list[tuple[str, str, str]] = []
        self.inline_scripts: list[str] = []
        self.local_script_sources: list[str] = []
        self._button_parts: list[str] | None = None
        self._script_parts: list[str] | None = None
        self._suppressed_text_depth = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attributes = dict(attrs)
        if tag in {"script", "style", "template"}:
            self._suppressed_text_depth += 1
        if tag == "button":
            self._button_parts = []
        placeholder = attributes.get("placeholder")
        if placeholder is not None:
            self.placeholders.append(placeholder)
        for attribute_name in (
            "value",
            "placeholder",
            "title",
            "alt",
            "aria-label",
            "aria-description",
            "aria-valuetext",
            "aria-placeholder",
            "aria-roledescription",
        ):
            attribute_value = attributes.get(attribute_name)
            if attribute_value is not None:
                self.control_attributes.append((tag, attribute_name, attribute_value))
        if tag == "script" and "src" not in attributes:
            self._script_parts = []
        if tag == "script" and attributes.get("src", "").startswith(("/static/", "../static/")):
            self.local_script_sources.append(attributes["src"])

    def handle_data(self, data: str) -> None:
        if self._button_parts is not None:
            self._button_parts.append(data)
        if self._script_parts is not None:
            self._script_parts.append(data)
        if self._suppressed_text_depth == 0 and data.strip():
            self.user_facing_text.append(data.strip())

    def handle_endtag(self, tag: str) -> None:
        if tag == "button" and self._button_parts is not None:
            self.button_text.append("".join(self._button_parts).strip())
            self._button_parts = None
        if tag == "script" and self._script_parts is not None:
            self.inline_scripts.append("".join(self._script_parts))
            self._script_parts = None
        if tag in {"script", "style", "template"}:
            self._suppressed_text_depth = max(0, self._suppressed_text_depth - 1)


def _index_template_context() -> dict[str, object]:
    return {
        "params": {
            "pattern_type": "patch",
            "frequency_ghz": 10.0,
            "cell_width": 10.0,
            "cell_height": 10.0,
            "substrate_thickness": 1.0,
            "substrate_er": 2.2,
            "substrate_material": "Rogers RT/duroid 5880 (tm)",
            "metal_material": "copper",
        },
        "skills": [],
        "hfss_skills": [],
        "substrate_options": ["Rogers RT/duroid 5880 (tm)"],
        "metal_options": ["copper"],
        "available_engines": [],
        "active_engine": "none",
        "hfss_available": False,
        "modeler_state": {},
        "runtime_info": {
            "uptime_label": "test",
            "llm_provider_label": "test",
            "llm_model_label": "test",
        },
        "fabrication": {
            "bambu": {"label": "Unavailable", "supports_slicing": False, "path": ""},
            "printer_count": 0,
            "printers": [],
            "current_skill": "patch",
            "last_export": None,
            "can_slice": False,
        },
        "antenna_design": {"status": "not_started", "request": ""},
        "design_iteration": {"status": "not_started", "objective": ""},
        "mobile_bridge": {},
        "overlay_state": {"available": False, "running": False},
        "active_job": None,
        "console_lines": [],
    }


def _test_app() -> Flask:
    app = Flask(__name__)
    app.config.update(TESTING=True)
    install_local_web_security(app)

    @app.get("/api/status")
    def status():
        return jsonify({"success": True})

    @app.post("/api/mutate")
    def mutate():
        return jsonify({"success": True, "length": len(request.get_data())})

    @app.get("/page")
    def page():
        return render_template_string(
            '<style nonce="{{ csp_nonce }}">body { color: black; }</style>'
            '<script nonce="{{ csp_nonce }}">window.pageReady = true;</script>'
        )

    @app.get("/templates/<template_name>")
    def template_page(template_name: str):
        if template_name not in TEMPLATE_NAMES:
            return jsonify({"success": False, "error": "Unknown test template."}), 404
        context = _index_template_context() if template_name == "index" else {}
        if template_name == "index" and "active_job_id" in request.args:
            context["active_job"] = {
                "id": request.args["active_job_id"],
                "label": "test job",
                "phase": "queued",
                "progress": 0.0,
                "detail": "",
            }
        return render_template(f"{template_name}.html", **context)

    return app


def _csp_directives(response) -> dict[str, list[str]]:
    directives: dict[str, list[str]] = {}
    for raw_directive in response.headers["Content-Security-Policy"].split(";"):
        fields = raw_directive.strip().split()
        if fields:
            directives[fields[0]] = fields[1:]
    return directives


def test_rejects_dns_rebinding_host_header(monkeypatch):
    monkeypatch.delenv("METACLAW_ALLOWED_HOSTS", raising=False)
    response = _test_app().test_client().get("/api/status", headers={"Host": "attacker.example"})

    assert response.status_code == 421
    assert response.mimetype == "application/yaml"
    assert yaml_io.loads(response.data)["success"] is False


def test_rejects_cross_origin_mutation_but_allows_same_origin(monkeypatch):
    monkeypatch.delenv("METACLAW_TRUSTED_ORIGINS", raising=False)
    client = _test_app().test_client()

    rejected = client.post(
        "/api/mutate",
        headers={"Host": "localhost:8505", "Origin": "https://attacker.example"},
    )
    accepted = client.post(
        "/api/mutate",
        headers={"Host": "localhost:8505", "Origin": "http://localhost:8505"},
    )

    assert rejected.status_code == 403
    assert accepted.status_code == 200


def test_non_browser_loopback_client_remains_supported():
    response = _test_app().test_client().post(
        "/api/mutate",
        headers={"Host": "127.0.0.1:8505"},
        data=b"cli request",
    )

    assert response.status_code == 200


def test_request_size_is_bounded(monkeypatch):
    monkeypatch.delenv("METACLAW_MAX_REQUEST_BYTES", raising=False)
    response = _test_app().test_client().post(
        "/api/mutate",
        headers={"Host": "localhost"},
        data=b"x" * (DEFAULT_MAX_REQUEST_BYTES + 1),
    )

    assert response.status_code == 413
    assert response.mimetype == "application/yaml"
    assert yaml_io.loads(response.data)["success"] is False


def test_api_responses_receive_security_headers_and_request_id():
    response = _test_app().test_client().get("/api/status", headers={"Host": "localhost"})

    assert response.status_code == 200
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    assert response.headers["X-Frame-Options"] == "DENY"
    assert response.headers["Referrer-Policy"] == "no-referrer"
    assert response.headers["Cross-Origin-Opener-Policy"] == "same-origin"
    assert response.headers["Cross-Origin-Resource-Policy"] == "same-origin"
    assert response.headers["Origin-Agent-Cluster"] == "?1"
    directives = _csp_directives(response)
    assert directives["base-uri"] == ["'none'"]
    assert directives["object-src"] == ["'none'"]
    assert directives["frame-src"] == ["'none'"]
    assert directives["frame-ancestors"] == ["'none'"]
    assert directives["form-action"] == ["'self'"]
    assert directives["script-src-attr"] == ["'none'"]
    assert "'unsafe-inline'" not in directives["script-src"]
    assert "'unsafe-inline'" not in directives["script-src-elem"]
    assert "'unsafe-eval'" not in directives["script-src"]
    assert "'strict-dynamic'" in directives["script-src"]
    assert "'strict-dynamic'" in directives["script-src-elem"]
    assert directives["style-src-attr"] == ["'unsafe-inline'"]
    assert "'unsafe-inline'" not in directives["style-src"]
    assert "'unsafe-inline'" not in directives["style-src-elem"]
    assert response.headers["Cache-Control"] == "no-store"
    assert re.fullmatch(r"[0-9a-f]{24}", response.headers["X-Request-ID"])


def test_csp_nonce_matches_rendered_content_and_is_unique_per_response():
    client = _test_app().test_client()

    first = client.get("/page", headers={"Host": "localhost"})
    second = client.get("/page", headers={"Host": "localhost"})

    first_directives = _csp_directives(first)
    second_directives = _csp_directives(second)
    first_nonce = first_directives["script-src"][1].removeprefix("'nonce-").removesuffix("'")
    second_nonce = second_directives["script-src"][1].removeprefix("'nonce-").removesuffix("'")

    assert re.fullmatch(r"[A-Za-z0-9_-]{32}", first_nonce)
    assert re.fullmatch(r"[A-Za-z0-9_-]{32}", second_nonce)
    assert first_nonce != second_nonce
    assert first_directives["script-src-elem"][1] == f"'nonce-{first_nonce}'"
    assert first_directives["style-src-elem"][1] == f"'nonce-{first_nonce}'"
    assert first.get_data(as_text=True).count(f'nonce="{first_nonce}"') == 2
    assert second.get_data(as_text=True).count(f'nonce="{second_nonce}"') == 2
    assert first.headers["Cache-Control"] == "no-store"
    assert second.headers["Cache-Control"] == "no-store"


def test_all_executable_templates_render_with_their_response_nonce():
    client = _test_app().test_client()

    for template_name in TEMPLATE_NAMES:
        response = client.get(f"/templates/{template_name}", headers={"Host": "localhost"})
        directives = _csp_directives(response)
        nonce = directives["script-src"][1].removeprefix("'nonce-").removesuffix("'")
        body = response.get_data(as_text=True)

        assert response.status_code == 200, template_name
        assert f'nonce="{nonce}"' in body, template_name
        assert "{{" not in body, template_name
        assert "{%" not in body, template_name
        assert "{#" not in body, template_name


def test_rendered_controls_never_show_template_source_or_escaped_paths():
    client = _test_app().test_client()

    for template_name in TEMPLATE_NAMES:
        response = client.get(f"/templates/{template_name}", headers={"Host": "localhost"})
        collector = _RenderedControlCollector()
        collector.feed(response.get_data(as_text=True))

        for label in collector.button_text:
            assert label, (template_name, "empty button label")
            assert "{" not in label and "}" not in label, (template_name, label)
            assert r"\_" not in label, (template_name, label)
        for placeholder in collector.placeholders:
            assert "{{" not in placeholder and "}}" not in placeholder, (
                template_name,
                placeholder,
            )
            assert r"\_" not in placeholder, (template_name, placeholder)
            assert r"\\" not in placeholder, (template_name, placeholder)
        for text in collector.user_facing_text:
            assert not re.search(r"\{[{%#]|[}%#]}|\\_", text), (template_name, text)
        for tag, attribute_name, value in collector.control_attributes:
            assert not re.search(r"\{[{%#]|[}%#]}|\\_", value), (
                template_name,
                tag,
                attribute_name,
                value,
            )


@pytest.mark.parametrize("route", PRODUCTION_TEMPLATE_ROUTES)
def test_production_html_routes_never_serve_template_source(route: str):
    import app as production_app

    response = production_app.app.test_client().get(route, headers={"Host": "localhost"}, follow_redirects=True)
    body = response.get_data(as_text=True)

    if route in {"/challenges", "/papers-search"}:
        assert len(response.history) == 1
        assert response.history[0].status_code == 308
        assert response.history[0].headers["Location"] == "/learning-studio/papers"
    elif route == "/learning-studio/papers":
        assert not response.history
    assert response.status_code == 200, route
    assert response.mimetype == "text/html", route
    assert "{{" not in body, route
    assert "{%" not in body, route
    assert "{#" not in body, route

    collector = _RenderedControlCollector()
    collector.feed(body)
    exposed = collector.user_facing_text + [value for _, _, value in collector.control_attributes]
    assert all(not re.search(r"\{[{%#]|[}%#]}|\\_[A-Za-z]", value) for value in exposed), route


@pytest.mark.parametrize("template_name", TEMPLATE_NAMES)
def test_template_source_is_static_safe_except_for_csp_nonce_slots(template_name: str):
    """Executable shells are static safe; compatibility aliases delegate to one."""

    source = (HERE / "templates" / f"{template_name}.html").read_text(encoding="utf-8")
    if template_name == "papers_search":
        wrapper = re.sub(r"\{#.*?#\}", "", source, flags=re.DOTALL).strip()
        assert wrapper == '{% include "challenges.html" %}'
        source = (HERE / "templates" / "challenges.html").read_text(encoding="utf-8")
    nonce_slot = 'nonce="{{ csp_nonce }}"'

    assert source.count(nonce_slot) >= 1
    static_shell = source.replace(nonce_slot, 'nonce="STATIC_SAFE_NONCE_SLOT"')
    assert "{{" not in static_shell, template_name
    assert "{%" not in static_shell, template_name
    assert "{#" not in static_shell, template_name

    collector = _RenderedControlCollector()
    collector.feed(source)
    exposed = collector.user_facing_text + [value for _, _, value in collector.control_attributes]
    assert all(not re.search(r"\{[{%#]|[}%#]}|\\_", value) for value in exposed), template_name


def test_rendered_inline_javascript_is_syntactically_valid():
    node = shutil.which("node")
    if node is None:
        return
    client = _test_app().test_client()
    checked_external = set()

    for template_name in TEMPLATE_NAMES:
        response = client.get(f"/templates/{template_name}", headers={"Host": "localhost"})
        collector = _RenderedControlCollector()
        collector.feed(response.get_data(as_text=True))
        script = "\n".join(collector.inline_scripts)

        assert script.strip() or collector.local_script_sources, template_name
        checked = subprocess.run(
            [node, "--check", "-"],
            input=script,
            text=True,
            encoding="utf-8",
            capture_output=True,
            timeout=10,
            check=False,
        )
        assert checked.returncode == 0, (
            template_name,
            checked.stderr or checked.stdout,
        )
        for source in collector.local_script_sources:
            relative = source.split("static/", 1)[1]
            path = (HERE / "static" / relative).resolve()
            assert path.is_relative_to((HERE / "static").resolve()) and path.is_file(), source
            if path in checked_external:
                continue
            checked_external.add(path)
            checked = subprocess.run([node, "--check", str(path)], capture_output=True,
                                     text=True, encoding="utf-8", timeout=10, check=False)
            assert checked.returncode == 0, (source, checked.stderr or checked.stdout)










def test_child_catalog_failure_paths_settle_loading_placeholders():
    gallery = (HERE / "templates" / "gallery.html").read_text(encoding="utf-8")
    fabrication = (HERE / "templates" / "fabrication.html").read_text(encoding="utf-8")
    papers = (HERE / "static" / "research-library.js").read_text(encoding="utf-8")

    assert "document.getElementById('countBadge').textContent = 'Unavailable';" in gallery
    assert "MetaClaw did not respond within 5 seconds." in gallery
    assert "MetaClaw did not respond within 10 seconds." in fabrication
    assert "byId('paperList').replaceChildren(message);" in papers
    assert "byId('statTotal').textContent = 'Unavailable';" in papers
    assert "The bibliography could not be loaded." in papers
    assert "byId('paperList').setAttribute('aria-busy', 'false');" in papers
    assert "retry.addEventListener('click', () => window.location.reload());" in papers

    # Terminology's controller is external. Check its CSP/loading and accessible
    # recovery hooks here; test_terminology_ui executes rejection and retry paths.
    class RecoveryControls(HTMLParser):
        def __init__(self):
            super().__init__()
            self.controls = {}
            self.controllers = []

        def handle_starttag(self, tag, attrs):
            attributes = dict(attrs)
            if "id" in attributes:
                self.controls[attributes["id"]] = (tag, attributes)
            if tag == "script" and attributes.get("src") == "/static/terminology-library.js":
                self.controllers.append(attributes)

    response = _test_app().test_client().get("/templates/terminology", headers={"Host": "localhost"})
    assert response.status_code == 200
    collector = RecoveryControls()
    collector.feed(response.get_data(as_text=True))
    assert len(collector.controllers) == 1
    controller = collector.controllers[0]
    assert "defer" in controller
    assert controller.get("nonce")
    assert f"'nonce-{controller['nonce']}'" in response.headers["Content-Security-Policy"]
    for status_id in ("catalogStatus", "searchStatus"):
        assert collector.controls[status_id][1].get("role") == "status"
    tag, retry = collector.controls["retryCatalog"]
    assert tag == "button" and retry.get("type") == "button"
    assert "hidden" in retry and "disabled" not in retry
    tag, fields = collector.controls["translationFields"]
    assert tag == "fieldset" and "disabled" in fields
