"""Bootstrap repository utilities onto the dependency-free canonical YAML codec."""
from pathlib import Path
import sys

_PYTHON_ROOT = str(Path(__file__).resolve().parents[1] / 'python')
if _PYTHON_ROOT not in sys.path:
    sys.path.insert(0, _PYTHON_ROOT)

from metaclaw_core.yaml_io import (  # noqa: E402,F401
    YamlError, dump_all, dumps, load_all, loads, read_yaml, write_yaml,
)
