"""Compile the active adapter's reviewed helper library once per Python worker."""
from __future__ import annotations
from functools import lru_cache
import hashlib
from types import ModuleType


@lru_cache(maxsize=1)
def load_backend():
    from .. import hfss_adapter
    source = hfss_adapter.render_hfss_pyaedt_script()
    module = ModuleType("metaclaw_hfss_construction_backend")
    module.__file__ = hfss_adapter.__file__
    module.__source_sha256__ = hashlib.sha256(source.encode("utf-8")).hexdigest()
    # Source is the installed, reviewed adapter, never a description or CAD file.
    exec(compile(source, hfss_adapter.__file__ + ":construction_helpers", "exec"), module.__dict__)
    return module
