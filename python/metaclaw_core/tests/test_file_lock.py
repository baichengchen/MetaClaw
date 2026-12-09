"""Neutral lock compatibility and import-boundary checks; no numerical work."""
import subprocess
import sys


def test_campaign_journal_preserves_lock_aliases():
    from metaclaw_core.file_lock import LOCK_FILE, RunLock, RunnerActive
    from metaclaw_core.ado.bounded_campaign import journal
    assert journal.RunLock is RunLock
    assert journal.RunnerActive is RunnerActive
    assert journal.LOCK_FILE == LOCK_FILE


def test_array_service_does_not_import_campaign_package():
    result = subprocess.run([sys.executable, '-B', '-c',
        'import sys; from simulation.rfic_array_service import RficArrayService; '
        'assert "metaclaw_core.ado" not in sys.modules'],
        capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
