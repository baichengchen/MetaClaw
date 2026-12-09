import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from hfss_designer.inspect_upload import inspect_bytes


def model(name="Design", variables="VariableProp('L', 'UD', '', '10.8mm')", extra=""):
    return (f"$begin 'AnsoftProject'\n$begin 'HFSSModel'\nName='{name}'\n"
            "SolutionType='HFSS Modal Network'\n$begin 'ModelSetup'\n"
            f"$begin 'Properties'\n{variables}\n$end 'Properties'\n"
            f"$end 'ModelSetup'\n{extra}\n$end 'HFSSModel'\n$end 'AnsoftProject'\n").encode()


def test_static_discovery_distinguishes_literals_and_expressions():
    result = inspect_bytes(model(variables="\n".join([
        "VariableProp('L', 'UD', '', '10.8mm')",
        "VariableProp('offset', 'UD', '', 'L/2')",
        "VariableProp('scalar', 'UD', '', '1e-3')",
        "VariableProp('overflow', 'UD', '', '1e999mm')"])))
    parameters = result["designs"][0]["parameters"]
    assert parameters[0]["value"] == 10.8 and parameters[0]["editable"]
    assert parameters[1]["value"] is None and not parameters[1]["editable"]
    assert parameters[2]["unit"] == "1" and parameters[2]["value"] == 0.001
    assert parameters[3]["value"] is None
    assert result["native_verified"] is False and result["aedt_launched"] is False
    json.dumps(result, allow_nan=False)


def test_static_inspection_does_not_import_native_solver_in_fresh_process():
    # Other core-lane collectors legitimately import PyAEDT. Inspect this
    # package in its own interpreter so their imports cannot mask a regression.
    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2])
    completed = subprocess.run(
        [sys.executable, "-B", "-c", """
import json
import sys
assert not any(name.startswith(("ansys", "pyaedt")) for name in sys.modules)
from hfss_designer.inspect_upload import inspect_bytes
result = inspect_bytes(sys.stdin.buffer.read())
assert not any(name.startswith(("ansys", "pyaedt")) for name in sys.modules)
print(json.dumps(result, allow_nan=False))
"""],
        input=model(), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
        env=env, timeout=30, check=True,
    )
    result = json.loads(completed.stdout)
    assert result["native_verified"] is False and result["aedt_launched"] is False
    assert result["designs"][0]["parameters"][0]["value"] == 10.8


def test_nested_names_cannot_replace_design_identity():
    result = inspect_bytes(model(extra="$begin 'Geometry'\nName='Wrong'\n$end 'Geometry'"))
    assert result["designs"][0]["name"] == "Design"


@pytest.mark.parametrize("payload", [
    b"", b"x" * (8 * 1024 * 1024 + 1),
    model(variables="VariableProp('L', 'UD', '', '10mm')\nVariableProp('L', 'UD', '', '11mm')"),
    model().replace(b"Name='Design'", b"Name='A'\nName='B'"),
    model().replace(b"$end 'Properties'", b"$end 'Wrong'"),
    model(variables="VariableProp('L', 'UD', '', malicious())"),
], ids=["empty", "oversized", "duplicate_variable", "duplicate_design_name", "bad_end", "expression_code"])
def test_ambiguous_or_unsupported_uploads_refuse(payload):
    with pytest.raises((ValueError, RuntimeError)):
        inspect_bytes(payload)
