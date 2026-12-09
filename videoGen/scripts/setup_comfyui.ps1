<#
.SYNOPSIS
Compatibility entrypoint for the portable, hash-locked videoGen installer.
.DESCRIPTION
Creates isolated ComfyUI and Python venv. See ../deploy/README.md.
#>
param(
  [string]$RuntimeDir = (Join-Path $env:LOCALAPPDATA "MetaClaw\videoGen-runtime"),
  [string]$Python = "python",
  [switch]$DryRun,
  [switch]$Fresh,
  [string]$ComfyDir,
  [string]$ComfyTag,
  [string]$EnvName,
  [string]$CloneFromEnv
)
$ErrorActionPreference = "Stop"
if ($ComfyDir -or $ComfyTag -or $EnvName -or $CloneFromEnv) {
  throw "Legacy Conda/shared-checkout options have been retired. Use -RuntimeDir <new external directory> -Python <CPython3.11 executable>. See videoGen/deploy/README.md."
}
$installer = Join-Path $PSScriptRoot "..\deploy\deploy.py"
$arguments = @($installer, "install", "--runtime-dir", $RuntimeDir, "--python", $Python)
if ($DryRun) { $arguments += "--dry-run" }
& $Python @arguments
if ($LASTEXITCODE -ne 0) { throw "Portable videoGen deployment failed (exit $LASTEXITCODE)." }
