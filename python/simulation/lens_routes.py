"""Lens Studio routes on the existing authenticated runtime and YAML transport."""
from functools import wraps
from contextlib import nullcontext
from io import BytesIO
from pathlib import Path
import threading

from flask import request, send_file
from simulation.lens_service import LensService
from simulation.yaml_http import YamlRequest, require_yaml_accept, yaml_response


def register_lens_routes(app, *, runtime_dir: Path, principal_getter, admission_guard=nullcontext):
    instance = None
    lock = threading.Lock()

    def service():
        nonlocal instance
        with lock:
            if instance is None:
                instance = LensService(runtime_dir / "lens-designer", admission_guard=admission_guard)
                app.extensions["metaclaw_lens_service"] = instance
        return instance

    def guarded(handler):
        @wraps(handler)
        def wrapped(*args, **kwargs):
            require_yaml_accept()
            if request.args:
                return yaml_response({"error": "Lens routes do not accept query parameters."}, 400)
            try:
                return handler(*args, **kwargs)
            except KeyError:
                return yaml_response({"error": "Unknown lens run or artifact."}, 404)
            except (ValueError, TypeError) as exc:
                return yaml_response({"error": str(exc)}, 400)
            except RuntimeError as exc:
                return yaml_response({"error": str(exc)}, 409)
        return wrapped

    @app.get("/api/lens/capabilities")
    @guarded
    def lens_capabilities():
        release = app.extensions.get("metaclaw_runtime_release")
        return yaml_response(service().capabilities(runtime_version=getattr(release, "version", None)))

    @app.get("/api/lens/jobs")
    @guarded
    def lens_jobs():
        return yaml_response(service().list(principal_getter()))

    @app.post("/api/lens/jobs")
    @guarded
    def lens_submit():
        body = YamlRequest(max_bytes=2 * 1024 * 1024).parse()
        return yaml_response(service().submit(body, principal_getter()), 202)

    @app.get("/api/lens/jobs/<run_id>")
    @guarded
    def lens_status(run_id):
        return yaml_response(service().status(run_id, principal_getter()))

    @app.post("/api/lens/jobs/<run_id>/cancel")
    @guarded
    def lens_cancel(run_id):
        if YamlRequest(max_bytes=1024).parse() != {}:
            raise ValueError("Cancel requires an empty YAML mapping.")
        return yaml_response(service().cancel(run_id, principal_getter()))

    @app.get("/api/lens/jobs/<run_id>/result")
    @guarded
    def lens_result(run_id):
        response = send_file(service().artifact(run_id, "result.yaml", principal_getter()),
                             mimetype="application/yaml", conditional=False)
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/api/lens/jobs/<run_id>/artifacts/<name>")
    @guarded
    def lens_artifact(run_id, name):
        artifact = service().artifact(run_id, name, principal_getter())
        response = send_file(BytesIO(artifact) if isinstance(artifact, bytes) else artifact, as_attachment=True,
                             download_name=name, conditional=False)
        response.headers["Cache-Control"] = "no-store"
        return response

    return service
