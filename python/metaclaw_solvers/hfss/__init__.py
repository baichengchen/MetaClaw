"""Private canonical HFSS API: protocol, owned transport, selection and client.

Every module imports only the standard library at module level, so the bound
native worker and the managed host can freeze this package. Compatibility
paths in ``simulation.adapters.hfss_construction`` and
``metaclaw_hfss.runtime`` delegate here; they are not a second
implementation. This initializer deliberately imports no submodule: the bound
native worker receives only ``WORKER_MODULES``.
"""

API_VERSION = "0.1.0"

# Explicit source closures. Packagers copy these exact files; a test keeps
# HOST_MODULES equal to the package's non-test modules.
WORKER_MODULES = ("__init__.py", "errors.py", "protocol.py", "selection.py", "transport.py")
HOST_MODULES = WORKER_MODULES + ("client.py", "worker.py", "result_transport.py")
