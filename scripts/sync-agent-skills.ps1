<#
.SYNOPSIS
    Mirror agent skills from the MetaClaw repo (source of truth) to the
    user-profile discovery location used by the agent runtime.

.DESCRIPTION
    Direction is ONE-WAY and must never be reversed:

        SOURCE (canonical):   <repo>\skills\<skill-name>\
        DESTINATION (mirror): $env:USERPROFILE\.codex\skills\<skill-name>\

    This repository is the canonical home of ALL agent
    skills so that skills are versioned, reviewed, and reproducible with the
    rest of the codebase. ~\.codex\skills\ is only a discovery cache for the
    agent runtime. NEVER edit a skill in ~\.codex\skills\ directly — edit it
    in the repo and re-run this script. Any local-only edits inside a
    mirrored skill folder in the destination WILL BE DELETED by /MIR.

    Behavior:
      * One `robocopy /MIR` per skill folder found in <repo>\skills\.
      * Generated Python caches (`__pycache__`, `.pytest_cache`, `*.pyc`,
        `*.pyo`) and `scripts\uia\bin` build output are excluded on both sides.
        The sync neither copies nor deletes those generated paths.
      * Skill folders that exist ONLY in the destination (not in the repo)
        are never touched — mirroring is per-folder, not over the whole root.
      * -WhatIfMode performs a dry run (robocopy /L): nothing is copied or
        deleted; the summary reports what WOULD change, including any
        destination files that a real run would delete (EXTRA entries).
      * -Exclude skips named skill folders entirely (useful while a skill is
        being authored concurrently in the destination or the repo).
      * -Skill restricts the run to the named skills only.

.PARAMETER WhatIfMode
    Dry run. Uses robocopy /L to list actions without modifying anything.

.PARAMETER Exclude
    Skill folder names to skip (exact folder-name match, case-insensitive).

.PARAMETER Skill
    If given, only these skill folder names are considered (after -Exclude).

.EXAMPLE
    .\sync-agent-skills.ps1 -WhatIfMode
    Dry run over every skill in the repo; report pending changes/deletions.

.EXAMPLE
    .\sync-agent-skills.ps1 -Exclude ansys-nuhertz-filtersolutions
    Real mirror of every repo skill except the one still being authored.

.NOTES
    Exit code 0 = all requested skills synced (or verified clean in dry run).
    Exit code 1 = at least one robocopy invocation failed (robocopy code >= 8).
#>
[CmdletBinding()]
param(
    [switch]$WhatIfMode,
    [string[]]$Exclude = @(),
    [string[]]$Skill = @()
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'

function Get-NormalizedFullPath {
    param(
        [Parameter(Mandatory = $true)]
        [string] $Path
    )

    return ([System.IO.Path]::GetFullPath($Path)).TrimEnd([char[]]@('\', '/'))
}

function Assert-ImmediateChild {
    param(
        [Parameter(Mandatory = $true)]
        [string] $Root,
        [Parameter(Mandatory = $true)]
        [string] $Candidate,
        [Parameter(Mandatory = $true)]
        [string] $Label
    )

    $normalizedRoot = Get-NormalizedFullPath $Root
    $normalizedCandidate = Get-NormalizedFullPath $Candidate
    $candidateParent = Get-NormalizedFullPath (Split-Path -Parent $normalizedCandidate)
    if (-not [string]::Equals(
        $candidateParent,
        $normalizedRoot,
        [System.StringComparison]::OrdinalIgnoreCase
    )) {
        throw "$Label is not an immediate child of its intended root: $normalizedCandidate"
    }
    return $normalizedCandidate
}

function Assert-SafeExistingDirectory {
    param(
        [Parameter(Mandatory = $true)]
        [string] $Path,
        [Parameter(Mandatory = $true)]
        [string] $Label
    )

    if (-not (Test-Path -LiteralPath $Path -PathType Container)) {
        throw "$Label is unavailable or not a directory: $Path"
    }
    $item = Get-Item -LiteralPath $Path -Force
    if (-not $item.PSIsContainer -or (
        $item.Attributes -band [System.IO.FileAttributes]::ReparsePoint
    )) {
        throw "$Label cannot be a symlink or reparse-point directory: $Path"
    }
    return Get-NormalizedFullPath $item.FullName
}

function Assert-NoReparseDescendants {
    param(
        [Parameter(Mandatory = $true)]
        [string] $Path,
        [Parameter(Mandatory = $true)]
        [string] $Label
    )

    # Robocopy /MIR can delete destination-only entries. Walk one directory at
    # a time without following links and fail before Robocopy can encounter a
    # descendant whose resolved target is outside the validated skill root.
    $pending = [System.Collections.Generic.Stack[string]]::new()
    $pending.Push((Get-NormalizedFullPath $Path))
    while ($pending.Count -gt 0) {
        $current = $pending.Pop()
        foreach ($child in Get-ChildItem -LiteralPath $current -Force) {
            if ($child.Attributes -band [System.IO.FileAttributes]::ReparsePoint) {
                throw "$Label contains a symlink or reparse point: $($child.FullName)"
            }
            if ($child.PSIsContainer) {
                $pending.Push((Get-NormalizedFullPath $child.FullName))
            }
        }
    }
}

function Assert-SafeSkillName {
    param(
        [Parameter(Mandatory = $true)]
        [string] $Name
    )

    if ($Name -cnotmatch '^[a-z][a-z0-9]*(?:-[a-z0-9]+)*$') {
        throw "Unsafe skill folder name: $Name"
    }
}

# Repo root = parent of this script's folder (scripts\ -> repo).
$repoRoot = Assert-SafeExistingDirectory (Split-Path -Parent $PSScriptRoot) 'Repository root'
$sourceRoot = Assert-ImmediateChild $repoRoot (Join-Path $repoRoot 'skills') 'Canonical skills root'
$sourceRoot = Assert-SafeExistingDirectory $sourceRoot 'Canonical skills root'

if ([string]::IsNullOrWhiteSpace($env:USERPROFILE)) {
    throw 'USERPROFILE is unavailable; refusing to resolve the discovery cache.'
}
$profileRoot = Assert-SafeExistingDirectory $env:USERPROFILE 'User profile root'
$codexRoot = Assert-ImmediateChild $profileRoot (Join-Path $profileRoot '.codex') 'Codex root'
$destRoot = Assert-ImmediateChild $codexRoot (Join-Path $codexRoot 'skills') 'Skill mirror root'

if (Test-Path -LiteralPath $codexRoot) {
    $codexRoot = Assert-SafeExistingDirectory $codexRoot 'Codex root'
}
if (Test-Path -LiteralPath $destRoot) {
    $destRoot = Assert-SafeExistingDirectory $destRoot 'Skill mirror root'
} elseif (-not $WhatIfMode) {
    New-Item -ItemType Directory -Force -Path $destRoot | Out-Null
    $codexRoot = Assert-SafeExistingDirectory $codexRoot 'Codex root'
    $destRoot = Assert-SafeExistingDirectory $destRoot 'Skill mirror root'
}

foreach ($requestedName in @($Skill) + @($Exclude)) {
    Assert-SafeSkillName $requestedName
}

$skillDirs = Get-ChildItem -LiteralPath $sourceRoot -Directory | Sort-Object Name
foreach ($candidate in $skillDirs) {
    Assert-SafeSkillName $candidate.Name
    $candidatePath = Assert-ImmediateChild $sourceRoot $candidate.FullName 'Source skill'
    $null = Assert-SafeExistingDirectory $candidatePath 'Source skill'
}
if ($Skill.Count -gt 0) {
    $skillDirs = $skillDirs | Where-Object { $Skill -contains $_.Name }
}
$skillDirs = $skillDirs | Where-Object { $Exclude -notcontains $_.Name }

if (-not $skillDirs) {
    Write-Host 'No skills matched the requested set. Nothing to do.'
    exit 0
}

$mode = if ($WhatIfMode) { 'DRY RUN (no changes made)' } else { 'REAL SYNC' }
Write-Host "sync-agent-skills: $mode"
Write-Host "  source (canonical): $sourceRoot"
Write-Host "  destination:        $destRoot"
Write-Host '  ignored generated:  __pycache__, .pytest_cache, *.pyc, *.pyo, scripts\uia\bin'
Write-Host ''

$results = @()
$failed = $false

foreach ($dir in $skillDirs) {
    Assert-SafeSkillName $dir.Name
    $src = Assert-ImmediateChild $sourceRoot $dir.FullName 'Source skill'
    $src = Assert-SafeExistingDirectory $src 'Source skill'
    $dst = Assert-ImmediateChild $destRoot (Join-Path $destRoot $dir.Name) 'Destination skill'
    if (Test-Path -LiteralPath $dst) {
        $dst = Assert-SafeExistingDirectory $dst 'Destination skill'
    }
    if (Test-Path -LiteralPath $destRoot) {
        $destRoot = Assert-SafeExistingDirectory $destRoot 'Skill mirror root'
        $dst = Assert-ImmediateChild $destRoot $dst 'Destination skill'
    }
    $srcUiaBin = Join-Path $src 'scripts\uia\bin'
    $dstUiaBin = Join-Path $dst 'scripts\uia\bin'

    $roboArgs = @(
        $src,
        $dst,
        '/MIR',
        '/COPY:DAT',
        '/DCOPY:DAT',
        '/R:2',
        '/W:2',
        '/NJH',
        '/NP',
        '/XJ',
        '/XD',
        '__pycache__',
        '.pytest_cache',
        $srcUiaBin,
        $dstUiaBin,
        '/XF',
        '*.pyc',
        '*.pyo'
    )
    if ($WhatIfMode) { $roboArgs += '/L' }

    # Re-check the destructive boundary immediately before /MIR. /XJ is also
    # supplied as defense in depth, but any source or destination reparse
    # point is an input error rather than something the sync silently skips.
    $src = Assert-ImmediateChild $sourceRoot $src 'Source skill'
    $src = Assert-SafeExistingDirectory $src 'Source skill'
    Assert-NoReparseDescendants $src 'Source skill'
    if (Test-Path -LiteralPath $dst) {
        $destRoot = Assert-SafeExistingDirectory $destRoot 'Skill mirror root'
        $dst = Assert-ImmediateChild $destRoot $dst 'Destination skill'
        $dst = Assert-SafeExistingDirectory $dst 'Destination skill'
        Assert-NoReparseDescendants $dst 'Destination skill'
    }

    $output = & robocopy @roboArgs
    $code = $LASTEXITCODE

    # Robocopy exit codes: 0 = identical, 1-7 = copies/extras handled, >= 8 = failure.
    $copies  = @($output | Select-String -SimpleMatch @('New File', 'Newer', 'Older', 'Changed')).Count
    $deletes = @($output | Select-String -SimpleMatch '*EXTRA').Count

    $status =
        if ($code -ge 8) { $failed = $true; 'FAILED' }
        elseif ($code -eq 0) { 'identical' }
        elseif ($WhatIfMode) { 'WOULD CHANGE' }
        else { 'synced' }

    $results += [pscustomobject]@{
        Skill        = $dir.Name
        Status       = $status
        RobocopyCode = $code
        FilesToCopy  = $copies
        FilesToDelete = $deletes
    }

    if ($WhatIfMode -and $deletes -gt 0) {
        Write-Host "  [$($dir.Name)] a real run would DELETE these destination-only files:"
        $output | Select-String -SimpleMatch '*EXTRA' | ForEach-Object {
            Write-Host "    $($_.Line.Trim())"
        }
    }
}

Write-Host ''
Write-Host '=== Sync summary ==='
$results | Format-Table -AutoSize | Out-String | Write-Host

if ($Exclude.Count -gt 0) {
    Write-Host ("Excluded (not touched): {0}" -f ($Exclude -join ', '))
}

if ($failed) { exit 1 } else { exit 0 }
