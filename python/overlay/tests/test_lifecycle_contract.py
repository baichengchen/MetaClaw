from __future__ import annotations

from metaclaw_core import yaml_io
from pathlib import Path

import pytest

from overlay import lifecycle_contract as contract


def _snapshot(**overrides: str) -> dict[str, str]:
    value = {
        "schema": contract.SNAPSHOT_SCHEMA,
        "caller": contract.EXCLUSIVE_OWNER,
        "owner_state": "active",
        "capability_state": "present",
        "helper_state": "available",
        "preflight_state": "ready",
        "child_state": "absent",
    }
    value.update(overrides)
    return value


def _audit_fixture(root: Path) -> Path:
    sources = {
        contract.OWNER_PATH: "\n".join(
            [
                "// The Node process exclusively owns the overlay helper.",
                'const helper = "start_overlay.py";',
                'const tray = "metaclaw_tray.ps1";',
                "let overlayProc: ChildProcess | null = null;",
                "const startOwnedOverlay = () => spawnOverlayProcess();",
                "const stopOwnedOverlay = () => { const owned = overlayProc; owned?.kill(); };",
                "terminateOwnedChild(overlayProc);",
                "spawn(launch.command, [], { detached: false, shell: false });",
            ]
        ),
        contract.CAPABILITY_BOUNDARY_PATH: "\n".join(
            [
                'const OVERLAY_TOKEN_ENV = "METACLAW_OVERLAY_TOKEN";',
                'const OVERLAY_WINDOW_TOKEN_ENV = "METACLAW_OVERLAY_WINDOW_TOKEN";',
                "buildHelperEnvironment(base: object) {}",
                "buildFlaskWindowEnvironment() {}",
                "this.windowCommandHandler = handler;",
                'if (url === "/overlay/window") {}',
                'throw new Error("Overlay window process owner is not ready");',
            ]
        ),
        contract.HELPER_PATH: "def _launch_overlay():\n    return None\n",
        contract.PACKAGING_PATH: (
            'const files = ["overlay/start_overlay.py", '
            '"overlay/metaclaw_tray.ps1"];\n'
        ),
    }
    for relative, content in sources.items():
        path = root.joinpath(*Path(relative).parts)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    return root


def test_fresh_start_requires_owner_helper_and_preflight() -> None:
    plan = contract.plan_lifecycle("start", _snapshot())

    assert plan["decision"] == "allow"
    assert plan["operation"] == "spawn_and_record_exact_child_handle"
    assert plan["projected_child_state"] == "owned_running"
    assert plan["mutation_performed"] is False

    blocked = contract.plan_lifecycle(
        "start", _snapshot(preflight_state="blocked")
    )
    assert blocked["decision"] == "deny"
    assert blocked["reason_code"] == "preflight_not_ready"


def test_duplicate_start_is_noop_and_stopping_start_is_denied() -> None:
    running = contract.plan_lifecycle(
        "start", _snapshot(child_state="owned_running")
    )
    stopping = contract.plan_lifecycle(
        "start", _snapshot(child_state="owned_stopping")
    )

    assert (running["decision"], running["operation"]) == ("allow", "none")
    assert stopping["decision"] == "deny"
    assert stopping["reason_code"] == "owned_child_still_stopping"


def test_stop_signals_only_exact_owned_handle() -> None:
    owned = contract.plan_lifecycle(
        "stop", _snapshot(child_state="owned_running")
    )
    unowned = contract.plan_lifecycle(
        "stop", _snapshot(child_state="unowned_running")
    )

    assert owned["operation"] == "signal_exact_owned_child_handle"
    assert owned["projected_child_state"] == "owned_stopping"
    assert unowned["decision"] == "deny"
    assert unowned["reason_code"] == "unowned_process_refused"


def test_external_status_is_read_only_but_mutations_are_denied() -> None:
    external = _snapshot(caller="external", owner_state="inactive")

    status = contract.plan_lifecycle("status", external)
    start = contract.plan_lifecycle("start", external)

    assert status["decision"] == "allow"
    assert status["operation"] == "report_snapshot_only"
    assert status["snapshot"] == external
    assert start["decision"] == "deny"
    assert start["reason_code"] == "caller_not_exclusive_owner"


def test_snapshot_validation_is_exact_and_closed() -> None:
    with pytest.raises(contract.LifecycleContractError, match="unexpected keys"):
        contract.plan_lifecycle("status", {**_snapshot(), "pid": "123"})
    with pytest.raises(contract.LifecycleContractError, match="child_state"):
        contract.plan_lifecycle("status", _snapshot(child_state="unknown"))
    with pytest.raises(contract.LifecycleContractError, match="action"):
        contract.plan_lifecycle("restart", _snapshot())


def test_fixture_audit_finds_one_owner_and_inventory_only_packaging(
    tmp_path: Path,
) -> None:
    report = contract.audit_repository(_audit_fixture(tmp_path))

    assert report["valid"] is True
    assert report["exclusive_owner_count"] == 1
    assert report["owner_candidates"] == [contract.OWNER_PATH]
    assert report["unexpected_consumers"] == []
    assert {item["role"] for item in report["consumers"]} == {
        "exclusive_process_owner",
        "packaging_manifest",
    }
    assert report["mutation_performed"] is False


def test_audit_fails_closed_on_duplicate_launch_path(tmp_path: Path) -> None:
    root = _audit_fixture(tmp_path)
    rogue = root / "scripts" / "rogue.py"
    rogue.write_text(
        'import subprocess\nsubprocess.Popen(["python", "python/overlay/start_overlay.py"])\n',
        encoding="utf-8",
    )

    report = contract.audit_repository(root)

    assert report["valid"] is False
    assert report["unexpected_consumers"] == ["scripts/rogue.py"]
    assert report["exclusive_owner_count"] == 2


def test_audit_fails_when_owner_contract_marker_is_removed(tmp_path: Path) -> None:
    root = _audit_fixture(tmp_path)
    owner = root.joinpath(*Path(contract.OWNER_PATH).parts)
    owner.write_text(
        owner.read_text(encoding="utf-8").replace(
            "The Node process exclusively owns the overlay helper.", "ownership unclear"
        ),
        encoding="utf-8",
    )

    report = contract.audit_repository(root)

    assert report["valid"] is False
    marker_check = next(
        item for item in report["checks"] if item["id"] == "owner.required-markers"
    )
    assert marker_check["status"] == "fail"


def test_shipped_repository_passes_static_ownership_audit() -> None:
    repository_root = Path(__file__).resolve().parents[3]

    first = contract.audit_repository(repository_root)
    second = contract.audit_repository(repository_root)

    assert first == second
    assert first["valid"] is True
    assert first["owner_candidates"] == [contract.OWNER_PATH]


def test_cli_plan_is_json_and_uses_stable_denial_exit(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    snapshot = tmp_path / "snapshot.yaml"
    snapshot.write_text(
        yaml_io.dumps(_snapshot(caller="compatibility_helper")), encoding="utf-8"
    )

    exit_code = contract.main(
        ["plan", "--action", "stop", "--snapshot", str(snapshot)]
    )
    output = yaml_io.loads(capsys.readouterr().out)

    assert exit_code == contract.LifecycleExitCode.DENIED
    assert output["decision"] == "deny"
    assert output["mutation_performed"] is False
