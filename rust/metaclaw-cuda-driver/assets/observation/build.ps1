# Build-only Rust NVPTX images. Never loads CUDA or launches kernels.
[CmdletBinding()]
param([switch]$Check)
$ErrorActionPreference = 'Stop'
$assets = Split-Path -Parent $PSScriptRoot
$repo = (Resolve-Path (Join-Path $assets '../../..')).Path
$utf8 = [Text.UTF8Encoding]::new($false)
$target = Join-Path $repo 'tmp/observation64-rust-target'
$cargo = Join-Path $env:USERPROFILE '.cargo/bin/cargo.exe'
$oldFlags = $env:RUSTFLAGS
$oldJobs = $env:CARGO_BUILD_JOBS
$oldTarget = $env:CARGO_TARGET_DIR
try {
    Push-Location $repo
    foreach ($arch in @('86', '89')) {
        $fragmentPath = Join-Path $PSScriptRoot "harp_resident_f64_observe_sm$arch.ptx.inc"
        if (-not $Check) {
            $env:RUSTFLAGS = "-Ctarget-cpu=sm_$arch -Cpanic=abort -Cllvm-args=-nvptx-fma-level=0"
            $env:CARGO_BUILD_JOBS = '2'
            $env:CARGO_TARGET_DIR = $target
            & $cargo +nightly-2026-10-11 rustc -p metaclaw-harp-device --example observation64_ptx --release --target nvptx64-nvidia-cuda -Zbuild-std=core --locked --offline
            if ($LASTEXITCODE -ne 0) { throw "Rust NVPTX sm$arch build failed" }
            $generated = [IO.File]::ReadAllText((Join-Path $target 'nvptx64-nvidia-cuda/release/examples/observation64_ptx.ptx'))
            if ($generated -notmatch "(?m)^\.target sm_$arch\r?$") { throw 'Wrong compiler target' }
            $marker = '.visible .entry harp_resident_f64_observe('
            $start = $generated.IndexOf($marker)
            if ($start -lt 0 -or ([regex]::Matches($generated, '[.]entry ')).Count -ne 1 -or $generated.Contains('.func ')) { throw 'Unexpected compiler entry/dependency' }
            $end = $generated.IndexOf('}', $start)
            if ($end -lt 0 -or $generated.Substring($end+1).Trim().Length -ne 0) { throw 'Unexpected compiler suffix' }
            $fragment = $generated.Substring($start, $end-$start+1) + "`n"
            if (([regex]::Matches($fragment, 'div[.]rn[.]f64')).Count -ne 1 -or
                ([regex]::Matches($fragment, 'mul[.]rn[.]f64')).Count -ne 3 -or
                ([regex]::Matches($fragment, 'add[.]rn[.]f64')).Count -ne 3 -or
                $fragment -match 'fma[.]|mad[.]rn[.]f64|approx|atom[.]|red[.]|sin[.]|cos[.]|call') { throw 'Exact arithmetic validation failed' }
            [IO.File]::WriteAllText($fragmentPath, $fragment, $utf8)
        }
        $fragment = [IO.File]::ReadAllBytes($fragmentPath)
        $baseName = if ($arch -eq '86') { 'harp_fp64_sm86.ptx' } else { 'harp_temporal_fp64_sm89.ptx' }
        $base = [IO.File]::ReadAllBytes((Join-Path $assets $baseName))
        $out = Join-Path $assets "harp_resident_observation_fp64_sm$arch.ptx"
        $bytes = [byte[]]::new($base.Length + 1 + $fragment.Length)
        [Array]::Copy($base, 0, $bytes, 0, $base.Length)
        $bytes[$base.Length] = 10
        [Array]::Copy($fragment, 0, $bytes, $base.Length+1, $fragment.Length)
        if ($Check) {
            $actual = [IO.File]::ReadAllBytes($out)
            if ($actual.Length -ne $bytes.Length) { throw "Length mismatch: $out" }
            for ($i=0; $i -lt $bytes.Length; $i++) {
                if ($actual[$i] -ne $bytes[$i]) { throw "Byte mismatch at $i in $out" }
            }
        } else { [IO.File]::WriteAllBytes($out, $bytes) }
        Write-Output "$out : $($bytes.Length) bytes; Rust source/build only"
    }
} finally {
    Pop-Location
    $env:RUSTFLAGS = $oldFlags
    $env:CARGO_BUILD_JOBS = $oldJobs
    $env:CARGO_TARGET_DIR = $oldTarget
}