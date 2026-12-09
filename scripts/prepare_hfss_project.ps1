[CmdletBinding(DefaultParameterSetName = 'Stage')]
param(
    [Parameter(Mandatory = $true)][string]$InputPath,
    [Parameter(Mandatory = $true)][string]$RunRoot,
    [Parameter(ParameterSetName = 'Stage', Mandatory = $true)][switch]$StageOnly,
    [Parameter(ParameterSetName = 'Launch', Mandatory = $true)][switch]$AllowLaunch,
    [ValidateRange(1, 86400)][int]$TimeoutSeconds = 3600
)

$ErrorActionPreference = 'Stop'
$repositoryRoot = Split-Path -Parent $PSScriptRoot
$selectorPath = Join-Path $PSScriptRoot 'run-python311.js'
$nodeCommand = Get-Command node.exe -ErrorAction Stop
$pythonArguments = @(
    $selectorPath, '-m', 'simulation.adapters.hfss_construction.project_preparation_cli',
    '--input', $InputPath, '--run-root', $RunRoot, '--repository', $repositoryRoot,
    '--timeout-seconds', [string]$TimeoutSeconds
)
if ($AllowLaunch) { $pythonArguments += '--allow-launch' }
else { $pythonArguments += '--stage-only' }

# Use the canonical Python package root without altering import paths. Native
# startup remains inside the existing snapshotted, licensed, owned worker.
Push-Location -LiteralPath (Join-Path $repositoryRoot 'python')
try {
    & $nodeCommand.Source @pythonArguments
    $preparationExitCode = $LASTEXITCODE
}
finally {
    Pop-Location
}
exit $preparationExitCode
