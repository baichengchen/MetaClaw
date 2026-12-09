param(
    [string]$CondaRoot = "",
    [string]$EnvName = "base",
    [string]$RequirementsFile = "",
    [string]$EnvironmentRoot = "",
    [string]$AdoptRecord = "",
    [switch]$Status,
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

$repoRoot = Resolve-Path (Join-Path $PSScriptRoot "..")
if ([string]::IsNullOrWhiteSpace($CondaRoot)) {
    $CondaRoot = $env:METACLAW_CONDA_ROOT
}
if ([string]::IsNullOrWhiteSpace($CondaRoot)) {
    throw "Specify -CondaRoot or set METACLAW_CONDA_ROOT to an absolute Conda installation directory."
}
if (-not [IO.Path]::IsPathRooted($CondaRoot)) {
    throw "CondaRoot must be an absolute path."
}
if ($EnvName -notmatch '^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$') {
    throw "EnvName contains unsupported characters or exceeds 64 characters."
}

$condaRootItem = Get-Item -LiteralPath $CondaRoot -ErrorAction Stop
if (-not $condaRootItem.PSIsContainer -or (($condaRootItem.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0)) {
    throw "CondaRoot must be a regular non-link directory."
}
$CondaRoot = $condaRootItem.FullName
$condaExe = Join-Path $CondaRoot "Scripts\conda.exe"
$condaItem = Get-Item -LiteralPath $condaExe -ErrorAction Stop
if ($condaItem.PSIsContainer -or (($condaItem.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0)) {
    throw "conda.exe must be a regular non-link file."
}

if ($EnvName -eq "base") {
    $targetPython = Join-Path $CondaRoot "python.exe"
} else {
    $targetPython = Join-Path $CondaRoot "envs\$EnvName\python.exe"
}

$pythonItem = Get-Item -LiteralPath $targetPython -ErrorAction Stop
if ($pythonItem.PSIsContainer -or (($pythonItem.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0)) {
    throw "Target Python must be a regular non-link file."
}
$targetPython = $pythonItem.FullName

if ($RequirementsFile) {
    throw "Custom requirements are no longer accepted. The managed WiTwin environment uses the reviewed environment-manifest.json."
}
if (-not $EnvironmentRoot) {
    $EnvironmentRoot = Join-Path $repoRoot ".metaclaw\runtime\witwin\environment"
}
if (-not [IO.Path]::IsPathRooted($EnvironmentRoot)) {
    throw "EnvironmentRoot must be an absolute path."
}

Write-Host "Bootstrap Python: $targetPython"
Write-Host "Managed solver environment: $EnvironmentRoot"
Write-Host "The bootstrap/HFSS environment will not be modified."
Write-Host "Copper-gradient execution currently requires a supported Linux NVIDIA runtime; Windows readiness is not implied by an import."

$action = if ($DryRun -or $Status) { "status" } elseif ($AdoptRecord) { "adopt" } else { "setup" }
$arguments = @("-m", "metaclaw_solvers.witwin_fdtd.environment", $action, "--root", $EnvironmentRoot)
if ($action -eq "adopt") {
    $recordItem = Get-Item -LiteralPath $AdoptRecord -ErrorAction Stop
    if ($recordItem.PSIsContainer -or (($recordItem.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0)) {
        throw "AdoptRecord must be a regular local JSON file."
    }
    $arguments += @("--record", $recordItem.FullName)
}
$previousPythonPath = $env:PYTHONPATH
try {
    $env:PYTHONPATH = Join-Path $repoRoot "python"
    & $targetPython @arguments
    $resultCode = $LASTEXITCODE
} finally {
    $env:PYTHONPATH = $previousPythonPath
}
exit $resultCode
