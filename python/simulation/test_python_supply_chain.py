from __future__ import annotations

import subprocess
import sys
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT = REPO_ROOT / "scripts" / "python_supply_chain.py"
LOCKS = REPO_ROOT / "python" / "simulation" / "locks"


@unittest.skipUnless(sys.platform == "win32" and sys.version_info[:2] == (3, 11), "Windows CPython 3.11 lock")
class PythonSupplyChainTest(unittest.TestCase):
    def verify(self, lock: str, sbom: str) -> None:
        completed = subprocess.run(
            [
                sys.executable,
                str(SCRIPT),
                "verify",
                "--lock",
                str(LOCKS / lock),
                "--sbom",
                str(LOCKS / sbom),
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)

    def test_core_lock_and_sbom_are_bound_and_current(self) -> None:
        self.verify("requirements-win-py311.lock", "metaclaw-python-win-py311.cdx.json")

    def test_hfss_lock_and_sbom_are_bound_and_current(self) -> None:
        self.verify("requirements-hfss-win-py311.lock", "metaclaw-python-hfss-win-py311.cdx.json")


if __name__ == "__main__":
    unittest.main()
