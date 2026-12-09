"""A fresh runtime must not depend on another module preloading NumPy typing."""
from pathlib import Path
import subprocess
import sys


def test_touchstone_and_filter_import_in_fresh_interpreter():
    python_root = Path(__file__).resolve().parents[1]
    script = """
import importlib.util, sys
sys.path.insert(0, sys.argv[1])
assert 'numpy.typing' not in sys.modules
assert 'skrf' not in sys.modules
skrf_installed = importlib.util.find_spec('skrf') is not None
from simulation import touchstone_utils as parser
assert parser._SKRF_AVAILABLE is skrf_installed
from simulation.filterlib import hfss_validate
parsed = parser.parse_touchstone('# GHz S RI R 50\\n1.0 0.5 0.0\\n', is_content=True)
assert parsed['S11_real'] == [0.5]
assert parsed['S11_imag'] == [0.0]
assert callable(hfss_validate.validate_geometry_dict)
"""
    completed = subprocess.run(
        [sys.executable, "-I", "-B", "-c", script, str(python_root)],
        capture_output=True, text=True, timeout=30, check=False,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
