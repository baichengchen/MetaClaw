"""Hosted Lens/RFIC browser path through the real runtime route and CORS hooks.

Service submission is stubbed so these requests cannot start a solver job.
"""

from pathlib import Path
import sys

from flask import Flask
from metaclaw_core.yaml_io import dumps, loads

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from configurator_bridge import (  # noqa: E402
    PRIVATE_NETWORK_REQUEST_HEADER,
    PRIVATE_NETWORK_RESPONSE_HEADER,
    install_configurator_bridge,
)
from control_auth import (  # noqa: E402
    CONTROL_TOKEN_HEADER,
    ControlAuthenticator,
    current_principal_id,
    install_control_authentication,
)
from web_security import install_local_web_security  # noqa: E402
from simulation import lens_routes, rfic_routes  # noqa: E402


HOSTED = "https://metahz.ai"
PAGES = "https://metaclaw-ds8.pages.dev"
DEPLOYMENT = "https://preview.metaclaw-ds8.pages.dev"
HOST = "127.0.0.1:8505"


def _app(monkeypatch, tmp_path):
    submissions = []
    checkpoint = tmp_path / "radome-checkpoint.yaml"
    checkpoint.write_bytes(b"checkpoint: retained\n")

    class LensStub:
        def __init__(self, *_args, **_kwargs):
            pass

        def capabilities(self, **_kwargs):
            return {"success": True, "lens": True}

        def submit(self, body, principal):
            submissions.append(("lens", body, principal))
            return {"success": True, "run_id": "lens-job"}

        def artifact(self, run_id, name, _principal):
            assert (run_id, name) == ("lens-job", "radome-checkpoint.yaml")
            return checkpoint

    class AmplifierStub:
        def __init__(self, *_args, **_kwargs):
            pass

        def submit(self, body, principal):
            submissions.append(("rfic", body, principal))
            return {"success": True, "run_id": "rfic-job"}

    monkeypatch.setattr(lens_routes, "LensService", LensStub)
    monkeypatch.setattr(rfic_routes, "RficAmplifierService", AmplifierStub)
    app = Flask(__name__)
    app.config.update(TESTING=True, METACLAW_ALLOW_TEST_AUTH_BYPASS=False)
    install_local_web_security(app)
    authenticator = ControlAuthenticator(())
    install_control_authentication(app, authenticator, require=False)
    lens_routes.register_lens_routes(app, runtime_dir=tmp_path, principal_getter=current_principal_id)
    rfic_routes.register_rfic_routes(app, runtime_dir=tmp_path, principal_getter=current_principal_id)
    install_configurator_bridge(
        app, authenticator, contract="metaclaw.webui-runtime/1",
        fingerprint="f" * 64, version="test", origins=(HOSTED, PAGES),
        auto_pair_origins=(HOSTED,),
    )
    return app.test_client(), submissions


def _headers(origin=HOSTED, token=None):
    headers = {"Host": HOST, "Origin": origin, "Accept": "application/yaml, application/json"}
    if token:
        headers[CONTROL_TOKEN_HEADER] = token
    return headers


def test_hosted_lens_and_rfic_preflight_pairing_and_job_transport(monkeypatch, tmp_path):
    client, submissions = _app(monkeypatch, tmp_path)
    for path in ("/api/lens/jobs", "/api/rfic/amplifier/jobs"):
        preflight = client.options(path, headers={
            **_headers(), "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": f"content-type, {CONTROL_TOKEN_HEADER}",
            PRIVATE_NETWORK_REQUEST_HEADER: "true",
        })
        assert preflight.status_code == 204
        assert preflight.headers["Access-Control-Allow-Origin"] == HOSTED
        assert {"content-type", CONTROL_TOKEN_HEADER.lower()} <= {
            item.strip().lower() for item in preflight.headers["Access-Control-Allow-Headers"].split(",")
        }
        assert preflight.headers[PRIVATE_NETWORK_RESPONSE_HEADER] == "true"

    unpaired = client.post("/api/lens/jobs", data=dumps({"action": "evaluate"}),
                           content_type="application/yaml", headers=_headers())
    assert unpaired.status_code == 403
    assert unpaired.headers["Access-Control-Allow-Origin"] == HOSTED
    assert submissions == []

    paired = client.post("/api/configurator/pair", data=dumps({"automatic": True}),
                         content_type="application/yaml", headers=_headers())
    assert paired.status_code == 200
    token = loads(paired.get_data())["token"]
    for path, kind in (("/api/lens/jobs", "lens"), ("/api/rfic/amplifier/jobs", "rfic")):
        response = client.post(path, data=dumps({"action": "evaluate"}),
                               content_type="application/yaml", headers=_headers(token=token))
        assert response.status_code == 202
        assert response.headers["Access-Control-Allow-Origin"] == HOSTED
        assert loads(response.get_data())["success"] is True
        assert submissions[-1][:2] == (kind, {"action": "evaluate"})
        assert submissions[-1][2]

    artifact = client.get("/api/lens/jobs/lens-job/artifacts/radome-checkpoint.yaml",
                          headers=_headers(token=token))
    assert artifact.status_code == 200
    assert artifact.headers["Access-Control-Allow-Origin"] == HOSTED
    assert artifact.get_data() == b"checkpoint: retained\n"
    assert len(submissions) == 2

    # A stale tab token still gets a readable denial and cannot enqueue work.
    assert client.application.extensions["metaclaw_control_auth"].revoke_session_token(token)
    stale = client.post("/api/rfic/amplifier/jobs", data=dumps({"action": "evaluate"}),
                        content_type="application/yaml", headers=_headers(token=token))
    assert stale.status_code == 403
    assert stale.headers["Access-Control-Allow-Origin"] == HOSTED
    assert len(submissions) == 2


def test_canonical_pages_origin_is_manual_and_deployment_origin_gets_no_cors(monkeypatch, tmp_path):
    client, submissions = _app(monkeypatch, tmp_path)
    manual = client.get("/api/hello", headers=_headers(PAGES))
    assert manual.headers["Access-Control-Allow-Origin"] == PAGES
    assert loads(manual.get_data())["configurator"]["automatic_pairing_available"] is False
    denied_pair = client.post("/api/configurator/pair", data=dumps({"automatic": True}),
                              content_type="application/yaml", headers=_headers(PAGES))
    assert denied_pair.status_code == 403
    assert denied_pair.headers["Access-Control-Allow-Origin"] == PAGES

    for path in ("/api/lens/jobs", "/api/rfic/amplifier/jobs"):
        preflight = client.options(path, headers={**_headers(DEPLOYMENT),
            "Access-Control-Request-Method": "POST", PRIVATE_NETWORK_REQUEST_HEADER: "true"})
        assert "Access-Control-Allow-Origin" not in preflight.headers
        assert PRIVATE_NETWORK_RESPONSE_HEADER not in preflight.headers
        denied = client.post(path, data=dumps({"action": "evaluate"}),
                             content_type="application/yaml", headers=_headers(DEPLOYMENT))
        assert denied.status_code == 403
        assert "Access-Control-Allow-Origin" not in denied.headers
    assert submissions == []
