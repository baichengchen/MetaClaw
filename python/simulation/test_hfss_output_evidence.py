from __future__ import annotations

from metaclaw_core import yaml_io
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from validation.hfss_output_evidence import capture_runner_sources, validate_generated_runner_outputs


def _far_field_simir() -> dict:
    return {
        "metadata": {"id": "evidence_fixture"},
        "studies": [
            {
                "id": "study",
                "kind": "fem_frequency_domain",
                "frequency": {"value": 5.8, "unit": "GHz"},
                "outputs": [
                    {
                        "kind": "far_field",
                        "target": "gain",
                        "format": "csv",
                        "properties": {
                            "report_name": "Gain",
                            "primary_sweep": "Phi",
                            "secondary_sweep": "Theta",
                            "expression": "GainTotal",
                            "setup_sweep": "LastAdaptive",
                        },
                    }
                ],
            }
        ],
    }


def _touchstone_simir() -> dict:
    simir = _far_field_simir()
    simir["studies"][0]["outputs"] = [
        {"kind": "s_parameters", "target": "S11", "format": "touchstone"}
    ]
    return simir


class HfssOutputEvidenceTests(unittest.TestCase):
    def _validate(
        self,
        root: Path,
        filename: str,
        content: str | None,
        *,
        simir: dict,
        stale: bool = False,
        evidence_mode: str = "real_subprocess",
    ) -> dict:
        output_dir = root / "runner"
        results_dir = output_dir / "hfss_results"
        results_dir.mkdir(parents=True)
        runner_path = output_dir / "run_hfss.py"
        input_path = output_dir / "simir_input.yaml"
        project_path = output_dir / "fixture.aedt"
        runner_path.write_text("print('runner')\n", encoding="utf-8")
        input_path.write_text(yaml_io.dumps(simir) + "\n", encoding="utf-8")
        command = [sys.executable, str(runner_path), "--input", str(input_path), "--project", str(project_path), "--solve"]
        sources = capture_runner_sources(command)
        started_ns = time.time_ns()
        export_path = results_dir / filename
        if content is not None:
            export_path.write_text(content, encoding="utf-8")
        bindings = {
            "success": True,
            "status": "completed",
            "input": str(input_path),
            "project": str(project_path),
            "simir_id": "evidence_fixture",
        }
        manifest_path = results_dir / "hfss_output_manifest.yaml"
        manifest_path.write_text(
            yaml_io.dumps({**bindings, "schema": "metaclaw.hfss_output_manifest/3.0", "exported_files": [str(export_path)]}) + "\n",
            encoding="utf-8",
        )
        (results_dir / "hfss_run_report.yaml").write_text(
            yaml_io.dumps({**bindings, "schema": "metaclaw.hfss_generated_runner_report/3.0", "solve": True}) + "\n",
            encoding="utf-8",
        )
        if stale and export_path.exists():
            stale_ns = started_ns - 10_000_000_000
            os.utime(export_path, ns=(stale_ns, stale_ns))
        execution = {
            "status": "completed",
            "returncode": 0,
            "evidence_mode": evidence_mode,
            "source_attestation": sources,
            "runner_started_epoch_ns": started_ns,
            "runner_finished_epoch_ns": time.time_ns(),
        }
        return validate_generated_runner_outputs(
            manifest_path,
            expected_patterns=[filename],
            simir=simir,
            execution=execution,
            runner_command=command,
            output_dir=output_dir,
        )

    def test_valid_csv_is_semantic_and_attested(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report = self._validate(
                Path(tmp),
                "Gain.csv",
                "Freq [GHz],Phi [deg],Theta [deg],GainTotal []\n5.8,0,0,1.25\n",
                simir=_far_field_simir(),
            )
        self.assertTrue(report["success"], report)
        self.assertTrue(report["evidence_eligible"], report)
        self.assertEqual(len(report["file_checks"][0]["sha256"]), 64)

    def test_rejects_missing_empty_header_only_nan_wrong_band_and_stale_csv(self) -> None:
        cases = {
            "missing": (None, False),
            "empty": ("", False),
            "header_only": ("Freq [GHz],Phi,Theta,GainTotal\n", False),
            "nan": ("Freq [GHz],Phi,Theta,GainTotal\n5.8,0,0,NaN\n", False),
            "wrong_band": ("Freq [GHz],Phi,Theta,GainTotal\n6.2,0,0,1\n", False),
            "stale": ("Freq [GHz],Phi,Theta,GainTotal\n5.8,0,0,1\n", True),
        }
        for label, (content, stale) in cases.items():
            with self.subTest(label=label), tempfile.TemporaryDirectory() as tmp:
                report = self._validate(
                    Path(tmp),
                    "Gain.csv",
                    content,
                    simir=_far_field_simir(),
                    stale=stale,
                )
                self.assertFalse(report["success"], report)

    def test_rejects_touchstone_port_width_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report = self._validate(
                Path(tmp),
                "study_S11.s2p",
                "# GHz S MA R 50\n5.8 0.5 0\n",
                simir=_touchstone_simir(),
            )
        self.assertFalse(report["success"], report)
        self.assertIn(
            "touchstone_port_count_data_width_mismatch",
            report["file_checks"][0]["semantic"]["errors"],
        )

    def test_rejects_nonmonotonic_touchstone_and_convergence_without_signal(self) -> None:
        row = "0.5 0 0.1 0 0.1 0 0.4 0"
        with tempfile.TemporaryDirectory() as tmp:
            touchstone = self._validate(
                Path(tmp),
                "study_S11.s2p",
                f"# GHz S RI R 50\n5.8 {row}\n5.7 {row}\n",
                simir=_touchstone_simir(),
            )
        self.assertFalse(touchstone["success"], touchstone)
        self.assertIn("touchstone_frequency_not_strictly_monotonic", touchstone["file_checks"][0]["semantic"]["errors"])

        with tempfile.TemporaryDirectory() as tmp:
            convergence = self._validate(
                Path(tmp),
                "fixture.conv",
                "Pass Number|Solved Elements|Max Mag. Delta S|\n1|100|0.1|\n",
                simir=_far_field_simir(),
            )
        self.assertFalse(convergence["success"], convergence)
        self.assertIn("convergence_signal_missing", convergence["file_checks"][0]["semantic"]["errors"])

    def test_unattested_executor_is_not_retained_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            report = self._validate(
                Path(tmp),
                "Gain.csv",
                "Freq [GHz],Phi,Theta,GainTotal\n5.8,0,0,1\n",
                simir=_far_field_simir(),
                evidence_mode="test_double_or_unattested_executor",
            )
        self.assertTrue(report["success"])
        self.assertFalse(report["evidence_eligible"])
        self.assertIn("evidence_mode_not_real_subprocess", report["attestation"]["errors"])


if __name__ == "__main__":
    unittest.main()
