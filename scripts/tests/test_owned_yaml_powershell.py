"""Inert adapter fixtures; never execute installer or launcher top-level code."""
from pathlib import Path
import os
import subprocess
import sys

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.skipif(os.name != "nt", reason="Windows PowerShell adapter")
def test_owned_yaml_powershell_roundtrip_and_mock_http(tmp_path):
    script = tmp_path / "inert.ps1"
    script.write_text(r'''
param([string]$Repo, [string]$Fixture, [string]$Python)
$ErrorActionPreference = 'Stop'
. (Join-Path $Repo 'scripts/owned-yaml.ps1')
$value = @{ name = 'Unicode Ω and "quotes"'; empty = @(); one = @(7); nested = @{ enabled = $true; absent = $null }; text = '$(throw "never execute")' }
$document = ConvertTo-MetaClawYamlDocument $value
foreach ($decoder in @('node', 'python')) {
    $decoded = if ($decoder -eq 'python') { ConvertFrom-MetaClawYamlDocument $document -PythonCommand $Python } else { ConvertFrom-MetaClawYamlDocument $document }
    if ($decoded.name -cne $value.name -or $decoded.text -cne $value.text -or $decoded.one.Count -ne 1 -or $decoded.one[0] -ne 7 -or $decoded.empty.Count -ne 0 -or !$decoded.nested.enabled -or $null -ne $decoded.nested.absent) { throw 'Roundtrip mismatch' }
}
$large = ConvertFrom-MetaClawYamlDocument "ns: 1789868000123456789" -PythonCommand $Python
if ($large.ns -ne [int64]1789868000123456789) { throw 'Integer lost' }
foreach ($bad in @("a: 1`na: 2", 'x: !!python/object:os {}', 'x: .nan')) {
    $rejected = $false
    try { $null = ConvertFrom-MetaClawYamlDocument $bad -PythonCommand $Python } catch { $rejected = $true }
    if (!$rejected) { throw 'Unsafe YAML admitted' }
}
$original = Join-Path $Fixture 'state.json'
[IO.File]::WriteAllText($original, '{"processId":123}', [Text.UTF8Encoding]::new($false))
$current = Join-Path $Fixture 'state.yaml'
if ((Read-MetaClawYamlState $current -ImportLegacy).processId -ne 123) { throw 'Explicit original import failed' }
Write-MetaClawYamlState $current @{ processId = 456 }
if ((Read-MetaClawYamlState $current -ImportLegacy).processId -ne 456) { throw 'Current precedence failed' }
Write-MetaClawYamlState $current @{ processId = 789 }
if ((Read-MetaClawYamlState $current).processId -ne 789) { throw 'Atomic update failed' }
[IO.File]::WriteAllText($current, "x: 1`nx: 2")
$rejected = $false
try { $null = Read-MetaClawYamlState $current -ImportLegacy } catch { $rejected = $true }
if (!$rejected -or [IO.File]::ReadAllText($original) -cne '{"processId":123}') { throw 'Invalid-current fallback or original mutation' }
function Invoke-WebRequest {
    param($Uri, $Headers, $TimeoutSec, [switch]$UseBasicParsing)
    if ($Headers.Accept -cne 'application/yaml' -or $Headers.Origin -cne 'https://metahz.ai' -or $Headers['x-antenna-client-version'] -cne '2') { throw 'Request header loss' }
    return @{ Headers = @{ 'Content-Type' = 'application/yaml; charset=utf-8' }; Content = "success: true`nschema: test/2" }
}
$headers = @{ Origin = 'https://metahz.ai'; 'x-antenna-client-version' = '2' }
$response = Invoke-MetaClawYamlRequest 'http://fixture.invalid/' $headers
if (!$response.success -or $headers.ContainsKey('Accept')) { throw 'HTTP adapter failure' }
function Invoke-WebRequest { return @{ Headers = @{ 'Content-Type' = 'application/json' }; Content = '{}' } }
$rejected = $false
try { $null = Invoke-MetaClawYamlRequest 'http://fixture.invalid/' } catch { $rejected = $true }
if (!$rejected) { throw 'Unpaired HTTP media admitted' }
foreach ($name in @('scripts/install-openems-windows.ps1', 'sites/metahz/start-runtime.ps1', 'sites/metahz/start-local-demo.ps1')) {
    $tokens = $null; $errors = $null
    $null = [Management.Automation.Language.Parser]::ParseFile((Join-Path $Repo $name), [ref]$tokens, [ref]$errors)
    if ($errors.Count) { throw ($errors | Out-String) }
}
'inert checks passed'
''', encoding="utf-8-sig")
    powershell = Path(os.environ["SystemRoot"]) / "System32/WindowsPowerShell/v1.0/powershell.exe"
    result = subprocess.run([str(powershell), "-NoProfile", "-NonInteractive", "-File", str(script),
                             "-Repo", str(ROOT), "-Fixture", str(tmp_path), "-Python", sys.executable],
                            capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=40)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "inert checks passed" in result.stdout


def test_projection_and_no_json_probe_code():
    import ast
    import re
    import runpy
    writer = runpy.run_path(str(ROOT / "python/metaclaw_core/powershell_yaml.py"))["DATA_DOCUMENT_WRITER"]
    helper = (ROOT / "scripts/owned-yaml.ps1").read_text(encoding="utf-8")
    assert "# BEGIN GENERATED METACLAW YAML DATA WRITER\n" + writer + "# END GENERATED METACLAW YAML DATA WRITER" in helper
    for name in ("scripts/install-openems-windows.ps1", "sites/metahz/start-runtime.ps1", "sites/metahz/start-local-demo.ps1"):
        source = (ROOT / name).read_text(encoding="utf-8")
        assert "ConvertFrom-Json" not in source and "ConvertTo-Json" not in source
        assert "Invoke-RestMethod" not in source and "import json" not in source
        if name.endswith("install-openems-windows.ps1"):
            for code in re.findall(r"= @'\n(.*?)\n'@", source, re.DOTALL):
                ast.parse(code)
