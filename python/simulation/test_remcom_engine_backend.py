from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from unittest.mock import patch


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from modules.remcom_integration import RemcomWirelessInSiteEngineBackend  # noqa: E402
from validation.remcom_fixture_inventory import (  # noqa: E402
    inventory_wireless_insite_fixtures,
    write_inventory_report,
)
from remcom_wireless_insite import (  # noqa: E402
    MAX_EXPECTED_OUTPUT_PATH_CHARS,
    MAX_EXPECTED_OUTPUTS,
    MAX_EXPECTED_OUTPUTS_TOTAL_CHARS,
    OutputEvidence,
    RunClassification,
    WirelessInSiteInstallation,
    WirelessInSiteRunResult,
)


def _installation(tmp_path: Path) -> WirelessInSiteInstallation:
    root = tmp_path / "Wireless InSite 4.0.0"
    executable = root / "bin" / "calc" / "wibatch.exe"
    executable.parent.mkdir(parents=True)
    executable.write_bytes(b"fixture executable")
    return WirelessInSiteInstallation(root, executable, "4.0.0")


def _completed_result(tmp_path: Path) -> WirelessInSiteRunResult:
    workspace = tmp_path / "run"
    results = workspace / "results"
    results.mkdir(parents=True)
    manifest = workspace / "evidence-manifest.json"
    manifest.write_text("{}\n", encoding="utf-8")
    sidecar = workspace / "evidence-manifest.json.sha256"
    sidecar.write_text("a" * 64, encoding="utf-8")
    stdout = workspace / "stdout.log"
    stderr = workspace / "stderr.log"
    stdout.write_text("done\n", encoding="utf-8")
    stderr.write_text("", encoding="utf-8")
    return WirelessInSiteRunResult(
        job_id="job-1",
        classification=RunClassification.COMPLETED_WITH_OUTPUTS,
        workspace=workspace,
        results_dir=results,
        command=("wibatch.exe", "-file", "project.xml", "-outdir", str(results)),
        returncode=0,
        outputs=(OutputEvidence("received-power.csv", 12, "b" * 64),),
        missing_expected_outputs=(),
        manifest_path=manifest,
        manifest_sha256_path=sidecar,
        manifest_sha256="a" * 64,
        stdout_log_path=stdout,
        stderr_log_path=stderr,
        duration_seconds=1.25,
    )


def _qualified_environment(
    tmp_path: Path,
    installation: WirelessInSiteInstallation,
    fixture_root: Path,
) -> dict[str, str]:
    environment = {"REMCOMINC_LICENSE_FILE": "fixture-license-reference"}
    inventory = inventory_wireless_insite_fixtures(
        [fixture_root],
        installation=installation,
        environ=environment,
    )
    report_path = (tmp_path / "qualification" / "inventory.yaml").resolve()
    write_inventory_report(inventory, report_path)
    return {
        **environment,
        "METACLAW_REMCOM_FIXTURE_INVENTORY": str(report_path),
    }


def test_backend_discovery_uses_the_injected_environment(tmp_path: Path) -> None:
    program_files = tmp_path / "Program Files"
    installation_root = program_files / "Remcom" / "Wireless InSite 4.0.0"
    executable = installation_root / "bin" / "calc" / "wibatch.exe"
    executable.parent.mkdir(parents=True)
    executable.write_bytes(b"environment-scoped-wibatch")

    backend = RemcomWirelessInSiteEngineBackend(
        environ={"ProgramFiles": str(program_files.resolve())}
    )

    discovered = backend._installation()

    assert discovered is not None
    assert discovered.installation_dir == installation_root.resolve()
    assert discovered.executable == executable.resolve()


def test_existing_project_execution_retains_evidence_limit(tmp_path: Path) -> None:
    project_root = tmp_path / "project-source"
    project_root.mkdir()
    project = project_root / "project.xml"
    project.write_text(
        '<!DOCTYPE InSite>\n<InSite version="4.0"></InSite>\n',
        encoding="utf-8",
    )
    output_root = tmp_path / "outputs"
    output_root.mkdir()
    installation = _installation(tmp_path)
    backend = RemcomWirelessInSiteEngineBackend(
        installation,
        environ=_qualified_environment(tmp_path, installation, project_root),
    )
    logs: list[str] = []

    with patch(
        "modules.remcom_integration.run_wireless_insite",
        return_value=_completed_result(tmp_path),
    ) as run:
        result = backend.simulate_skill(
            "direct_wireless_insite",
            {
                "project_xml": str(project.resolve()),
                "project_root": str(project_root.resolve()),
                "output_root": str(output_root.resolve()),
                "expected_outputs": ["received-power.csv"],
                "allow_launch": True,
            },
            logs.append,
        )

    assert result["success"] is False
    assert result["classification"] == "completed_with_outputs"
    assert result["solver_execution_verified"] is False
    assert result["license_checkout_verified"] is False
    assert result["result_semantics_verified"] is False
    assert result["fixture_qualification"]["verified"] is True
    assert result["certification"]["certified"] is False
    assert result["certification"]["gates"]["license_checkout_verified"] is False
    assert result["outputs"][0]["relative_path"] == "received-power.csv"
    assert "failure" not in result
    assert result["outcome_contract"] == {
        "schema": "metaclaw.simulation-outcome/v1",
        "phase": "terminal",
        "status": "evidence_only",
        "terminal": True,
        "operation_completed": True,
        "scientific_success": False,
        "evidence_scope": "wireless_insite_process_and_expected_output_files",
    }
    call_kwargs = run.call_args.kwargs
    assert call_kwargs["expected_project_sha256"] == hashlib.sha256(
        project.read_bytes()
    ).hexdigest()
    assert call_kwargs["expected_executable_sha256"] == hashlib.sha256(
        installation.executable.read_bytes()
    ).hexdigest()


def test_fixture_a_cannot_authorize_same_content_at_project_b(tmp_path: Path) -> None:
    fixture_root = tmp_path / "qualified-fixtures"
    fixture_root.mkdir()
    fixture_a = fixture_root / "fixture-a.xml"
    fixture_a.write_text(
        '<!DOCTYPE InSite>\n<InSite version="4.0"></InSite>\n',
        encoding="utf-8",
    )
    project_root = tmp_path / "requested-project"
    project_root.mkdir()
    project_b = project_root / "fixture-b.xml"
    project_b.write_bytes(fixture_a.read_bytes())
    output_root = tmp_path / "outputs"
    output_root.mkdir()
    installation = _installation(tmp_path)
    backend = RemcomWirelessInSiteEngineBackend(
        installation,
        environ=_qualified_environment(tmp_path, installation, fixture_root),
    )

    with patch("modules.remcom_integration.run_wireless_insite") as run:
        result = backend.simulate_skill(
            "direct_wireless_insite",
            {
                "project_xml": str(project_b.resolve()),
                "project_root": str(project_root.resolve()),
                "output_root": str(output_root.resolve()),
                "expected_outputs": ["received-power.csv"],
                "allow_launch": True,
            },
            lambda _: None,
        )

    assert result["success"] is False
    assert result["failure"]["category"] == "fixture_qualification_required"
    assert result["fixture_qualification"]["verified"] is False
    assert "exact compatible fixture" in result["fixture_qualification"]["error"]
    run.assert_not_called()


def test_wibatch_mutation_after_model_is_denied_without_runner_call(
    tmp_path: Path,
) -> None:
    project_root = tmp_path / "project-source"
    project_root.mkdir()
    project = project_root / "project.xml"
    project.write_text(
        '<!DOCTYPE InSite>\n<InSite version="4.0"></InSite>\n',
        encoding="utf-8",
    )
    output_root = tmp_path / "outputs"
    output_root.mkdir()
    installation = _installation(tmp_path)
    backend = RemcomWirelessInSiteEngineBackend(
        installation,
        environ=_qualified_environment(tmp_path, installation, project_root),
    )
    overrides = {
        "project_xml": str(project.resolve()),
        "project_root": str(project_root.resolve()),
        "output_root": str(output_root.resolve()),
        "expected_outputs": ["received-power.csv"],
        "allow_launch": True,
    }
    prepared = backend.model("direct_wireless_insite", overrides, lambda _: None)
    assert prepared["success"] is True
    assert prepared["fixture_qualification"]["verified"] is True
    installation.executable.write_bytes(b"mutated-after-model-qualification")

    with patch("modules.remcom_integration.run_wireless_insite") as run:
        result = backend.solve(lambda _: None)

    assert result["success"] is False
    assert result["failure"]["category"] == "fixture_qualification_required"
    assert result["fixture_qualification"]["verified"] is False
    assert "current wibatch" in result["fixture_qualification"]["error"]
    run.assert_not_called()


def test_project_mutation_after_model_is_denied_without_runner_call(
    tmp_path: Path,
) -> None:
    project_root = tmp_path / "project-source"
    project_root.mkdir()
    project = project_root / "project.xml"
    project.write_text(
        '<!DOCTYPE InSite>\n<InSite version="4.0"></InSite>\n',
        encoding="utf-8",
    )
    output_root = tmp_path / "outputs"
    output_root.mkdir()
    installation = _installation(tmp_path)
    backend = RemcomWirelessInSiteEngineBackend(
        installation,
        environ=_qualified_environment(tmp_path, installation, project_root),
    )
    overrides = {
        "project_xml": str(project.resolve()),
        "project_root": str(project_root.resolve()),
        "output_root": str(output_root.resolve()),
        "expected_outputs": ["received-power.csv"],
        "allow_launch": True,
    }
    prepared = backend.model("direct_wireless_insite", overrides, lambda _: None)
    assert prepared["success"] is True
    assert prepared["fixture_qualification"]["verified"] is True
    project.write_text(
        '<!DOCTYPE InSite>\n<InSite version="4.0"><changed /></InSite>\n',
        encoding="utf-8",
    )

    with patch("modules.remcom_integration.run_wireless_insite") as run:
        result = backend.solve(lambda _: None)

    assert result["success"] is False
    assert result["failure"]["category"] == "fixture_qualification_required"
    assert result["fixture_qualification"]["verified"] is False
    assert "exact compatible fixture" in result["fixture_qualification"]["error"]
    run.assert_not_called()


def test_native_execution_requires_verified_fixture_inventory(tmp_path: Path) -> None:
    project_root = tmp_path / "project-source"
    project_root.mkdir()
    project = project_root / "project.xml"
    project.write_text(
        '<!DOCTYPE InSite>\n<InSite version="4.0"></InSite>\n',
        encoding="utf-8",
    )
    output_root = tmp_path / "outputs"
    output_root.mkdir()
    backend = RemcomWirelessInSiteEngineBackend(
        _installation(tmp_path),
        environ={"REMCOMINC_LICENSE_FILE": "fixture-license-reference"},
    )

    with patch("modules.remcom_integration.run_wireless_insite") as run:
        result = backend.simulate_skill(
            "direct_wireless_insite",
            {
                "project_xml": str(project.resolve()),
                "project_root": str(project_root.resolve()),
                "output_root": str(output_root.resolve()),
                "expected_outputs": ["received-power.csv"],
                "allow_launch": True,
            },
            lambda _: None,
        )

    assert result["success"] is False
    assert result["failure"]["category"] == "fixture_qualification_required"
    assert result["fixture_qualification"]["status"] == "not_configured"
    run.assert_not_called()


def test_input_preparation_success_is_explicitly_non_terminal(tmp_path: Path) -> None:
    project_root = tmp_path / "project-source"
    project_root.mkdir()
    project = project_root / "project.xml"
    project.write_text(
        '<!DOCTYPE InSite>\n<InSite version="4.0"></InSite>\n',
        encoding="utf-8",
    )
    output_root = tmp_path / "outputs"
    output_root.mkdir()
    backend = RemcomWirelessInSiteEngineBackend(_installation(tmp_path))

    result = backend.model(
        "direct_wireless_insite",
        {
            "project_xml": str(project.resolve()),
            "project_root": str(project_root.resolve()),
            "output_root": str(output_root.resolve()),
            "expected_outputs": ["received-power.csv"],
        },
        lambda _: None,
    )

    assert result["success"] is True
    assert result["outcome_contract"]["phase"] == "preflight"
    assert result["outcome_contract"]["terminal"] is False
    assert result["outcome_contract"]["scientific_success"] is False


def test_existing_project_path_is_required() -> None:
    backend = RemcomWirelessInSiteEngineBackend()

    result = backend.model("direct", {}, lambda _: None)

    assert result["success"] is False
    assert result["failure"]["category"] == "invalid_request"


def test_native_execution_is_blocked_without_literal_launch_authorization(
    tmp_path: Path,
) -> None:
    project_root = tmp_path / "project-source"
    project_root.mkdir()
    project = project_root / "project.xml"
    project.write_text(
        '<!DOCTYPE InSite>\n<InSite version="4.0"></InSite>\n',
        encoding="utf-8",
    )
    output_root = tmp_path / "outputs"
    output_root.mkdir()
    backend = RemcomWirelessInSiteEngineBackend(
        _installation(tmp_path),
        environ={"REMCOMINC_LICENSE_FILE": "fixture-license-reference"},
    )

    with patch("modules.remcom_integration.run_wireless_insite") as run:
        result = backend.simulate_skill(
            "direct_wireless_insite",
            {
                "project_xml": str(project.resolve()),
                "project_root": str(project_root.resolve()),
                "output_root": str(output_root.resolve()),
                "expected_outputs": ["received-power.csv"],
                "allow_launch": False,
            },
            lambda _: None,
        )

    assert result["success"] is False
    assert result["failure"]["category"] == "preflight_blocked"
    assert (
        "explicit_launch_authorization_required"
        in result["preflight"]["blocking_reasons"]
    )
    run.assert_not_called()


def test_backend_rejects_oversized_expected_output_list_before_preflight(
    tmp_path: Path,
) -> None:
    backend = RemcomWirelessInSiteEngineBackend(_installation(tmp_path))
    with patch("modules.remcom_integration.preflight_wireless_insite") as preflight:
        result = backend.model(
            "direct_wireless_insite",
            {
                "project_xml": str((tmp_path / "not-read.xml").resolve()),
                "expected_outputs": [
                    f"result-{index}.p2m" for index in range(MAX_EXPECTED_OUTPUTS + 1)
                ],
            },
            lambda _: None,
        )

    assert result["success"] is False
    assert result["failure"]["category"] == "invalid_request"
    assert f"at most {MAX_EXPECTED_OUTPUTS}" in result["failure"]["message"]
    preflight.assert_not_called()


