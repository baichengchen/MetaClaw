"""Tiny synthetic role calibration, not native or externally qualified evidence."""
import io
from contextlib import redirect_stdout
from metaclaw_core import yaml_io
from scripts import run_orbit_role_benchmark as benchmark
from scientific_compiler.semantic_differential import _semantic_equal


def test_current_role_calibration_preserves_physical_summary_not_old_identity():
    output=io.StringIO()
    with redirect_stdout(output):
        assert benchmark.main(['--compact']) == 0
    result=yaml_io.loads(output.getvalue())
    assert result['schema']=='metaclaw.orbit-role-benchmark/2.0'
    assert result['frozen_case_count']==12
    assert result['aggregate']==benchmark.FROZEN_EXPECTED_METRICS['aggregate']
    assert result['before_after']==benchmark.FROZEN_EXPECTED_METRICS['before_after']
    assert result['original_physical_summary_verified'] is True
    assert result['frozen_snapshot_verified'] is False
    assert _semantic_equal({'v':[1,-0.0]}, {'v':[1.0,0]})
    assert not _semantic_equal({'v':True}, {'v':1})
