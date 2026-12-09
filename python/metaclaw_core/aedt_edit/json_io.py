"""Legacy import names forwarding to the owned YAML reader; no JSON exporter."""
from .request_io import MAX_REQUEST_BYTES, StrictYamlError, load_strict_yaml
StrictJsonError = StrictYamlError
load_strict_json = load_strict_yaml
__all__ = ["MAX_REQUEST_BYTES", "StrictJsonError", "load_strict_json"]
