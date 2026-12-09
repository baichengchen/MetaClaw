param(
    [string]$CondaRoot = "",
    [string]$EnvName = "base",
    [switch]$DryRun
)

$ErrorActionPreference = "Stop"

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

Write-Host "Target Conda root: $CondaRoot"
Write-Host "Target env:        $EnvName"
Write-Host "Target Python:     $targetPython"

$installArgs = @("install", "-n", $EnvName, "-c", "conda-forge", "cadquery", "-y")
if ($DryRun) {
    Write-Host "Running CadQuery dry-run solve..."
    & $condaExe @($installArgs + "--dry-run")
    exit $LASTEXITCODE
}

Write-Host "Installing CadQuery from conda-forge..."
& $condaExe @installArgs
if ($LASTEXITCODE -ne 0) {
    exit $LASTEXITCODE
}

Write-Host "Verifying CadQuery import..."
& $condaExe run -n $EnvName --no-capture-output python -c "import cadquery as cq; print('cadquery', getattr(cq, '__version__', 'installed'))"
exit $LASTEXITCODE
