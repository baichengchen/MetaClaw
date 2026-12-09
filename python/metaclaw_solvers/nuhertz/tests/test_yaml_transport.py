"""Owned IPC fixtures only; no vendor library or native process is invoked."""
import io

import pytest

from metaclaw_core import yaml_io
from metaclaw_solvers.nuhertz import NuhertzError, service, worker


def test_yaml_envelope_passes_exact_spec_and_service_selected_installation(monkeypatch, lumped_spec, runtime):
    for relative in ("ansysedt.exe", "nuhertz/filter_solutions.exe", "nuhertz/FilterSolutionsAPI.dll"):
        target = runtime.aedt_root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(b"inert test fixture")
    calls = []
    monkeypatch.setattr(worker, "synthesize", lambda spec, selected: calls.append((spec, selected)) or {"success": True})
    payload = yaml_io.dumps({"schema": service.REQUEST_SCHEMA, "spec": lumped_spec,
                            "aedt_root": str(runtime.aedt_root), "aedt_version": runtime.aedt_version}).encode()
    assert worker._execute(payload) == {"success": True}
    assert len(calls) == 1 and calls[0][0] == lumped_spec
    assert calls[0][1].aedt_root == runtime.aedt_root.resolve()
    assert calls[0][1].aedt_version == runtime.aedt_version


@pytest.mark.parametrize("payload", [
    b"schema: metaclaw.nuhertz-worker-request/2.0\nschema: repeated\n",
    b"spec: .nan\n",
    b"schema: metaclaw.nuhertz-worker-request/1.0\nspec: {}\n",
    b"spec: &x {}\nextra: *x\n",
])
def test_invalid_yaml_or_wire_version_never_calls_native(monkeypatch, payload):
    monkeypatch.setattr(worker, "synthesize", lambda *a: pytest.fail("must reject before native work"))
    with pytest.raises(NuhertzError) as error:
        worker._execute(payload)
    assert error.value.code == "invalid_spec"


def test_worker_stdout_is_versioned_utf8_without_codepage_loss(monkeypatch):
    raw = io.BytesIO()
    # Simulate the default Windows text code page; the wire must use bytes.
    output = io.TextIOWrapper(raw, encoding="ascii")
    monkeypatch.setattr(worker.sys, "stdin", io.TextIOWrapper(io.BytesIO(b"ignored"), encoding="utf8"))
    monkeypatch.setattr(worker.sys, "stdout", output)
    monkeypatch.setattr(worker, "_execute", lambda data: {"success": True, "native_netlist": "μ copper"})
    assert worker.main() == 0
    output.flush()
    assert yaml_io.loads(raw.getvalue()) == service._result_document({"success": True, "native_netlist": "μ copper"})


def test_worker_failure_is_bounded_yaml_with_no_raw_vendor_exception(monkeypatch):
    output = io.StringIO()
    monkeypatch.setattr(worker.sys, "stdin", io.TextIOWrapper(io.BytesIO(b"ignored"), encoding="utf8"))
    monkeypatch.setattr(worker.sys, "stdout", output)
    def fail(data):
        raise RuntimeError("private vendor path must never be returned")
    monkeypatch.setattr(worker, "_execute", fail)
    assert worker.main() == 1
    result = yaml_io.loads(output.getvalue())
    assert result["schema"] == service.RESULT_SCHEMA
    assert result["result"]["error"]["code"] == "native_failure"
    assert "private vendor" not in output.getvalue()
