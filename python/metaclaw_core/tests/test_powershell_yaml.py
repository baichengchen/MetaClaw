"""Synthetic PowerShell output only; no process inventory or native API calls."""
import shutil
import subprocess

import pytest

from metaclaw_core.powershell_yaml import FLAT_RECORD_WRITER
from metaclaw_core.yaml_io import loads


def test_flat_inspection_records_preserve_types_and_escaped_text(tmp_path):
    powershell = shutil.which("powershell")
    if powershell is None:
        pytest.skip("Windows PowerShell is not installed")
    script = tmp_path / "synthetic-yaml.ps1"
    script.write_text(FLAT_RECORD_WRITER + r'''
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
$rows = @([pscustomobject]@{
    Id = [uint64]18446744073709551615
    Active = $true
    Missing = $null
    Name = "Unicode: 铜 'quoted' `"double`" C:\path`nsecond`tline"
})
ConvertTo-MetaClawYamlRecords -Records $rows
''', encoding="utf-8-sig")
    result = subprocess.run([powershell, "-NoProfile", "-File", str(script)],
                            capture_output=True, check=True, timeout=15)
    assert loads(result.stdout) == [{"Id": 18446744073709551615, "Active": True,
                                    "Missing": None, "Name": "Unicode: 铜 'quoted' \"double\" C:\\path\nsecond\tline"}]
