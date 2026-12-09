"""Tests for skills/ansys-nuhertz-filtersolutions/scripts/nuhertz_case.py.

Written as unittest.TestCase classes (the repo convention; also collectable
by pytest). Run directly:

    conda run -n metaclawsim python python\\simulation\\test_nuhertz_skill_scripts.py -v

Covers:
  * inspect / preflight JSON schema and fail-closed capability verdicts
  * write-ftr determinism (same spec -> byte-identical output)
  * structural key coverage of generated .ftr files against the vendored
    mini-fixture (verbatim copies of 2 Ansys-shipped examples + SHA-256
    manifest under skills/.../references/official/examples/)
  * byte-exact round-trip through the tool's .ftr parser
  * execute refusal semantics (no headless FilterSolutions in 2024 R2)
  * optional one-shot GUI smoke test, OFF by default (set
    NUHERTZ_GUI_SMOKE=1): launches filter_solutions.exe on a generated
    .ftr, verifies the process survives a 15 s parse window, then kills the
    process tree. Evidence class is "opens without crash" ONLY -- it never
    verifies the synthesized design.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
SKILL_DIR = REPO_ROOT / "skills" / "ansys-nuhertz-filtersolutions"
SCRIPT = SKILL_DIR / "scripts" / "nuhertz_case.py"
VENDORED_DIR = SKILL_DIR / "references" / "official" / "examples"
MANIFEST = VENDORED_DIR / "manifest.json"

SPEC_LP = {"filter_type": "butterworth", "filter_class": "lowpass",
           "order": 5, "cutoff_hz": 100e6}
SPEC_BP = {"filter_type": "chebyshev", "filter_class": "bandpass",
           "order": 3, "ripple_db": 0.1, "center_hz": 1e9,
           "bandwidth_pct": 10}
SPEC_HP = {"filter_type": "butterworth", "filter_class": "highpass",
           "order": 4, "cutoff_hz": 500e6}


def run_cli(args, timeout=300):
    proc = subprocess.run(
        [sys.executable, str(SCRIPT)] + list(args),
        capture_output=True, text=True, timeout=timeout,
    )
    return proc


def parse_single_json(stdout, testcase):
    """The CLI contract: exactly ONE JSON document on stdout."""
    doc = json.loads(stdout)
    testcase.assertIsInstance(doc, dict)
    return doc


def parse_ftr(raw):
    text = raw.decode("ascii")  # raises on non-ASCII (contract)
    lines = text.split("\r\n")
    assert lines[-1] == "", "file must end with CRLF"
    lines.pop()
    pairs = []
    for line in lines:
        assert "=" in line, "line without '=': %r" % line
        key, _, value = line.partition("=")
        pairs.append((key, value))
    return pairs


class TestVendoredFixtures(unittest.TestCase):
    def test_manifest_integrity(self):
        manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
        self.assertEqual(len(manifest["files"]), 2)
        for entry in manifest["files"]:
            path = VENDORED_DIR / entry["name"]
            self.assertTrue(path.is_file(), path)
            raw = path.read_bytes()
            self.assertEqual(len(raw), entry["bytes"])
            self.assertEqual(hashlib.sha256(raw).hexdigest(), entry["sha256"])
            self.assertTrue(entry["source_path"].lower().endswith(".ftr"))
            self.assertIn("AnsysEM", entry["source_path"])

    def test_fixtures_parse_and_roundtrip(self):
        for path in sorted(VENDORED_DIR.glob("*.ftr")):
            raw = path.read_bytes()
            pairs = parse_ftr(raw)
            rebuilt = ("".join("%s=%s\r\n" % kv for kv in pairs)).encode("ascii")
            self.assertEqual(rebuilt, raw, "round-trip mismatch for %s" % path.name)


class TestInspect(unittest.TestCase):
    doc = None

    @classmethod
    def setUpClass(cls):
        proc = run_cli(["inspect"])
        cls.returncode = proc.returncode
        cls.stdout = proc.stdout
        cls.doc = json.loads(proc.stdout)

    def test_exit_zero_and_single_json(self):
        self.assertEqual(self.returncode, 0)
        parse_single_json(self.stdout, self)

    def test_schema(self):
        doc = self.doc
        self.assertEqual(doc["schema"], "metaclaw-nuhertz/inspect/1")
        for key in ("installs", "pyaedt", "com_registry", "routes", "verdict"):
            self.assertIn(key, doc)
        for route in ("pyaedt_headless", "com_automation", "cli_batch",
                      "ftr_design_entry", "gui_manual_export",
                      "filterlib_scipy_route"):
            self.assertIn(route, doc["routes"])
            self.assertIn("available", doc["routes"][route])
        verdict = doc["verdict"]
        for key in ("headless_filtersolutions", "reason", "ftr_design_entry",
                    "aedt_2024r2_available", "upgrade_path"):
            self.assertIn(key, verdict)
        self.assertEqual(verdict["upgrade_path"], "AEDT>=2025R1")

    def test_fail_closed_headless_verdict(self):
        """If no install carries FilterSolutionsAPI.dll, the headless verdict
        MUST be False (fail-closed invariant, machine-independent)."""
        doc = self.doc
        any_dll = any(i.get("filtersolutions_api_dll") for i in doc["installs"])
        if not any_dll:
            self.assertFalse(doc["verdict"]["headless_filtersolutions"])
            self.assertFalse(doc["routes"]["pyaedt_headless"]["available"])
            self.assertTrue(doc["routes"]["pyaedt_headless"]["reasons_blocked"])

    def test_this_machine_2024r2_state(self):
        """On the dev machine (AEDT 2024.2 present, no 2025R1): the pyaedt
        version gate must have been caught as ValueError and the verdict must
        cite it. Skipped elsewhere."""
        doc = self.doc
        has_2024r2 = any(i.get("aedt_version") == "2024.2" and i.get("exe_exists")
                         for i in doc["installs"])
        installed = (doc["pyaedt"].get("aedt_installed_versions") or {})
        numeric = [float(v) for v in installed if re.match(r"^\d{4}\.\d$", v)]
        if not (has_2024r2 and doc["pyaedt"].get("filtersolutions_module")
                and numeric and max(numeric) < 2025.0):
            self.skipTest("machine does not match the 2024R2-only profile")
        gate = doc["pyaedt"]["version_gate"]
        self.assertTrue(gate["attempted"])
        self.assertTrue(gate["triggered"])
        self.assertEqual(gate["exception"], "ValueError")
        self.assertIn("2025 R1", gate["message"])
        self.assertTrue(doc["verdict"]["aedt_2024r2_available"])
        self.assertFalse(doc["verdict"]["headless_filtersolutions"])

    def test_no_com_server(self):
        """ProgIDs, if present, must be file associations without CLSID."""
        com = self.doc["com_registry"]
        self.assertFalse(com.get("com_server_found"))


class TestPreflight(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.report_path = Path(cls.tmp.name) / "capability_report.json"
        cls.proc = run_cli(["preflight", "--out", str(cls.report_path)])
        cls.doc = json.loads(cls.proc.stdout)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_report_file_written(self):
        self.assertTrue(self.report_path.is_file())
        report = json.loads(self.report_path.read_text(encoding="utf-8"))
        for key in ("headless_filtersolutions", "reason", "ftr_design_entry",
                    "aedt_2024r2_available", "upgrade_path"):
            self.assertIn(key, report)
        self.assertIsInstance(report["headless_filtersolutions"], bool)
        self.assertIsInstance(report["ftr_design_entry"], bool)
        self.assertEqual(report["upgrade_path"], "AEDT>=2025R1")

    def test_exit_code_matches_install_presence(self):
        report = json.loads(self.report_path.read_text(encoding="utf-8"))
        if report["ftr_design_entry"]:
            self.assertEqual(self.proc.returncode, 0)
        else:
            self.assertEqual(self.proc.returncode, 2)

    def test_report_agrees_with_stdout_doc(self):
        report = json.loads(self.report_path.read_text(encoding="utf-8"))
        verdict = self.doc["verdict"]
        self.assertEqual(report["headless_filtersolutions"],
                         verdict["headless_filtersolutions"])
        self.assertEqual(report["aedt_2024r2_available"],
                         verdict["aedt_2024r2_available"])


class TestWriteFtr(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.tmpdir = Path(cls.tmp.name)
        cls.results = {}
        for name, spec in (("lp", SPEC_LP), ("bp", SPEC_BP), ("hp", SPEC_HP)):
            spec_path = cls.tmpdir / ("spec_%s.json" % name)
            spec_path.write_text(json.dumps(spec), encoding="utf-8")
            out_path = cls.tmpdir / ("gen_%s.ftr" % name)
            proc = run_cli(["write-ftr", "--spec", str(spec_path),
                            "--out", str(out_path)])
            cls.results[name] = {
                "proc": proc,
                "doc": json.loads(proc.stdout) if proc.stdout.strip() else None,
                "spec_path": spec_path,
                "out_path": out_path,
            }
        # vendored key universe for structural coverage
        cls.vendored_keys = set()
        for path in sorted(VENDORED_DIR.glob("*.ftr")):
            for key, _value in parse_ftr(path.read_bytes()):
                cls.vendored_keys.add(key)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def _pairs(self, name):
        return parse_ftr(self.results[name]["out_path"].read_bytes())

    def _kv(self, name):
        # first-occurrence dict view (duplicate keys have identical values in
        # the emitted regions)
        d = {}
        for key, value in self._pairs(name):
            d.setdefault(key, value)
        return d

    def test_all_three_specs_succeed(self):
        for name, res in self.results.items():
            self.assertEqual(res["proc"].returncode, 0,
                             "%s failed: %s" % (name, res["proc"].stdout))
            self.assertTrue(res["out_path"].is_file())
            self.assertTrue(res["doc"]["ok"])

    def test_determinism_same_spec_same_bytes(self):
        for name, res in self.results.items():
            out2 = self.tmpdir / ("gen_%s_again.ftr" % name)
            proc = run_cli(["write-ftr", "--spec", str(res["spec_path"]),
                            "--out", str(out2)])
            self.assertEqual(proc.returncode, 0)
            self.assertEqual(out2.read_bytes(), res["out_path"].read_bytes(),
                             "non-deterministic output for %s" % name)

    def test_structural_key_coverage_against_vendored_fixture(self):
        """Every emitted key must exist in at least one vendored shipped
        example (independent re-check, not trusting the CLI's own check)."""
        for name in self.results:
            emitted = {key for key, _v in self._pairs(name)}
            unknown = emitted - self.vendored_keys
            self.assertFalse(
                unknown,
                "%s emitted keys absent from shipped examples: %s" % (
                    name, sorted(unknown)))

    def test_roundtrip_byte_exact(self):
        for name in self.results:
            raw = self.results[name]["out_path"].read_bytes()
            rebuilt = ("".join("%s=%s\r\n" % kv
                               for kv in parse_ftr(raw))).encode("ascii")
            self.assertEqual(rebuilt, raw)

    def test_no_cached_circuit_keys_emitted(self):
        for name in self.results:
            for key, _v in self._pairs(name):
                self.assertIsNone(
                    re.match(r"^(hcirdem\[|wcirdem\[|CIR\d|cir|gs|lhavecir)", key),
                    "cached-state key leaked into %s: %s" % (name, key))

    def test_lp_verified_values(self):
        kv = self._kv("lp")
        self.assertEqual(kv["FilterType"], "2")      # Butterworth
        self.assertEqual(kv["FilterClass"], "0")     # lowpass
        self.assertEqual(kv["FilterClas8"], "0")
        self.assertEqual(kv["Order"], "5")
        self.assertEqual(kv["EvenOrder"], "0")
        self.assertEqual(kv["PassBand"], "0")
        self.assertEqual(kv["F1val"], "100M")
        self.assertEqual(kv["F2val"], "100M")
        self.assertEqual(kv["GenResis"], "50")
        self.assertEqual(kv["LoadResis"], "50")
        self.assertEqual(kv["StandardCut"], "1")
        self.assertEqual(kv["CutOffAtten"], "3.010")
        self.assertEqual(kv["StopBand"], "0")
        self.assertEqual(kv["F3val"], "2")
        self.assertEqual(kv["passf"], "2.")
        self.assertEqual(kv["MinInd"], "0")
        self.assertEqual(kv["FCon"], "50%")
        self.assertEqual(kv["MinFreq"], "10M")
        self.assertEqual(kv["MaxFreq"], "500M")
        self.assertEqual(kv["passive"], "1")
        self.assertEqual(kv["active"], "0")
        self.assertEqual(kv["Dnull"], "%.18e" % (2.0 / 100e6))

    def test_bp_verified_values(self):
        kv = self._kv("bp")
        self.assertEqual(kv["FilterType"], "4")      # Chebyshev I
        self.assertEqual(kv["FilterClass"], "2")     # bandpass
        self.assertEqual(kv["FilterClas8"], "3")
        self.assertEqual(kv["Order"], "3")
        self.assertEqual(kv["EvenOrder"], "0")
        self.assertEqual(kv["PassBand"], "0")        # center + width
        self.assertEqual(kv["F1val"], "1G")          # center
        self.assertEqual(kv["F2val"], "100M")        # 10% of 1 GHz
        self.assertEqual(kv["Ripple"], ".1")
        self.assertEqual(kv["MinFreq"], "800M")      # center - 2*bw
        self.assertEqual(kv["MaxFreq"], "1.2G")      # center + 2*bw
        self.assertEqual(kv["MinInd"], "0")          # template quirk overridden

    def test_hp_verified_values(self):
        kv = self._kv("hp")
        self.assertEqual(kv["FilterType"], "2")
        self.assertEqual(kv["FilterClass"], "1")     # highpass
        self.assertEqual(kv["FilterClas8"], "1")
        self.assertEqual(kv["Order"], "4")
        self.assertEqual(kv["EvenOrder"], "1")
        self.assertEqual(kv["F1val"], "500M")
        self.assertEqual(kv["F2val"], "500M")

    def test_write_ftr_json_reports_template_provenance(self):
        doc = self.results["bp"]["doc"]
        gen = doc["generation"]
        self.assertEqual(gen["template"], "Coupled Resonator, Top Cap.ftr")
        self.assertIn("sha256", gen["template_info"])
        self.assertEqual(gen["unknown_keys"], [])
        self.assertIn("NOT verified", doc["honesty"])

    def test_invalid_specs_blocked(self):
        cases = [
            ({**SPEC_BP, "filter_type": "elliptic"}, "filter_type"),
            ({k: v for k, v in SPEC_BP.items() if k != "ripple_db"}, "ripple_db"),
            ({**SPEC_LP, "order": 16}, "envelope"),
            ({**SPEC_LP, "order": 0}, "envelope"),
            ({**SPEC_HP, "center_hz": 1e9}, "not valid"),
        ]
        for spec, needle in cases:
            spec_path = self.tmpdir / "spec_bad.json"
            spec_path.write_text(json.dumps(spec), encoding="utf-8")
            out_path = self.tmpdir / "gen_bad.ftr"
            if out_path.exists():
                out_path.unlink()
            proc = run_cli(["write-ftr", "--spec", str(spec_path),
                            "--out", str(out_path)])
            self.assertEqual(proc.returncode, 2, proc.stdout)
            doc = json.loads(proc.stdout)
            self.assertTrue(doc["blocked"])
            self.assertIn(needle, doc["reason"])
            self.assertFalse(out_path.exists(),
                             "blocked spec must not produce output")


class TestExecuteRefusal(unittest.TestCase):
    def test_refuses_headless_execution(self):
        proc = run_cli(["execute"])
        self.assertEqual(proc.returncode, 3)
        doc = json.loads(proc.stdout)
        self.assertTrue(doc["blocked"])
        self.assertIn("no headless API", doc["reason"])
        self.assertIn("2025 R1", doc["reason"])
        alts = doc["alternatives"]
        self.assertEqual(alts["filterlib_route"]["path"],
                         "python/simulation/filterlib")
        self.assertEqual(alts["upgrade_path"], "AEDT>=2025R1")

    def test_allow_launch_requires_ftr(self):
        proc = run_cli(["execute", "--allow-launch"])
        self.assertEqual(proc.returncode, 2)
        doc = json.loads(proc.stdout)
        self.assertIn("--ftr", doc["reason"])


@unittest.skipUnless(os.environ.get("NUHERTZ_GUI_SMOKE") == "1",
                     "one-shot GUI smoke test; set NUHERTZ_GUI_SMOKE=1 to run")
class TestGuiSmokeOnce(unittest.TestCase):
    """One-shot: open a generated .ftr in the real GUI, verify the process
    survives a 15 s parse window (a hard parse crash would exit), then kill
    the process tree. Evidence class: 'opens without crash' ONLY."""

    WAIT_S = 15

    def test_generated_ftr_opens_without_crash(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmpdir = Path(tmp)
            spec_path = tmpdir / "spec.json"
            spec_path.write_text(json.dumps(SPEC_LP), encoding="utf-8")
            ftr_path = tmpdir / "gui_smoke_lp.ftr"
            gen = run_cli(["write-ftr", "--spec", str(spec_path),
                           "--out", str(ftr_path)])
            self.assertEqual(gen.returncode, 0)
            gen_doc = json.loads(gen.stdout)

            launch = run_cli(["execute", "--allow-launch",
                              "--ftr", str(ftr_path)])
            self.assertEqual(launch.returncode, 0, launch.stdout)
            doc = json.loads(launch.stdout)
            pid = doc["pid"]
            time.sleep(self.WAIT_S)

            # Is the PID still alive? (tasklist filter returns the exe row)
            check = subprocess.run(
                ["tasklist", "/FI", "PID eq %d" % pid, "/FO", "CSV", "/NH"],
                capture_output=True, text=True)
            alive = "filter_solutions.exe" in check.stdout.lower()

            kill = subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
                capture_output=True, text=True)

            evidence = {
                "schema": "metaclaw-nuhertz/gui-smoke-evidence/1",
                "label": ("opens without crash -- NOT design verification; "
                          "nothing in FilterSolutions 2024 R2 allows headless "
                          "verification of the synthesized design"),
                "run_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "exe": doc["exe"],
                "ftr_sha256": gen_doc["sha256"],
                "ftr_spec": SPEC_LP,
                "pid": pid,
                "wait_seconds": self.WAIT_S,
                "alive_after_wait": alive,
                "gui_stdout": "",  # GUI-subsystem binary: no stdout (verified)
                "exit_code_before_kill": None,
                "tasklist_row": check.stdout.strip(),
                "taskkill_rc": kill.returncode,
                "taskkill_out": (kill.stdout + kill.stderr).strip(),
            }
            evidence_path = os.environ.get("NUHERTZ_GUI_SMOKE_EVIDENCE")
            if evidence_path:
                Path(evidence_path).parent.mkdir(parents=True, exist_ok=True)
                Path(evidence_path).write_text(
                    json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
            self.assertTrue(
                alive,
                "filter_solutions.exe did not survive the %d s parse window: %s"
                % (self.WAIT_S, evidence))


if __name__ == "__main__":
    unittest.main(verbosity=2)
