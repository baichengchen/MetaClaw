import os
import sys
import unittest
from pathlib import Path


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import app as app_module


class InstallerAuditLogTests(unittest.TestCase):
    def test_installer_audit_logs_payload_reads_temp_logs(self) -> None:
        log_dir = app_module.INSTALLER_AUDIT_LOG_DIR
        log_dir.mkdir(parents=True, exist_ok=True)
        log_path = log_dir / f"metaclaw-install-test-{os.getpid()}.log"
        log_path.write_text(
            "\n".join(
                [
                    "# MetaClaw install audit log",
                    "2026-06-18T00:00:00Z\tFILE_INSTALLED\tC:\\MetaClaw\\metaclaw.exe",
                    "2026-06-18T00:00:01Z\tINSTALL_COMPLETE\tC:\\MetaClaw",
                ]
            )
            + "\n",
            encoding="utf-8",
        )
        try:
            payload = app_module._installer_audit_logs_payload()
            paths = [Path(record["path"]) for record in payload["logs"]]
            self.assertIn(log_path, paths)
            matching = next(record for record in payload["logs"] if Path(record["path"]) == log_path)
            self.assertEqual(matching["kind"], "install")
            self.assertTrue(any("FILE_INSTALLED" in line for line in matching["tail"]))
        finally:
            try:
                log_path.unlink()
            except OSError:
                pass


if __name__ == "__main__":
    unittest.main()
