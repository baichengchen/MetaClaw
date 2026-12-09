"""Source-only static-tool access to the one canonical YAML codec.

Direct repository script entrypoints do not have the Python package root on
sys.path. Load the exact sibling source module without changing import paths,
importing the Flask app or embedding a second implementation. Installed runtime
tools import metaclaw_core normally; this facade is not an installed asset.
"""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path

_path = Path(__file__).resolve().parents[1] / "metaclaw_core" / "yaml_io.py"
_spec = spec_from_file_location("_metaclaw_repository_yaml", _path)
if _spec is None or _spec.loader is None:
    raise ImportError("Canonical repository YAML codec is unavailable")
_codec = module_from_spec(_spec)
_spec.loader.exec_module(_codec)

YamlError = _codec.YamlError
loads = _codec.loads
dumps = _codec.dumps
read_yaml = _codec.read_yaml
write_yaml = _codec.write_yaml
