param([Parameter(Mandatory=$true)][string]$NewOutput, [string]$Architecture='sm_89')
$ErrorActionPreference='Stop'
if($Architecture -notmatch '^sm_[0-9]+[a-z]?$'){throw 'Invalid architecture'}
$output=[IO.Path]::GetFullPath($NewOutput)
if(Test-Path -LiteralPath $output){throw 'Use a new build output'}
[IO.Directory]::CreateDirectory($output) | Out-Null
$repo=(Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '../../..')).Path
$savedFlags=$env:RUSTFLAGS;$savedTarget=$env:CARGO_TARGET_DIR;$savedJobs=$env:CARGO_BUILD_JOBS
try{
 $env:RUSTFLAGS="-Ctarget-cpu=$Architecture -Cpanic=abort -Cllvm-args=-nvptx-fma-level=0"
 $env:CARGO_TARGET_DIR=Join-Path $output 'target';$env:CARGO_BUILD_JOBS='2'
 Push-Location $repo
 & "$env:USERPROFILE/.cargo/bin/cargo.exe" +nightly-2026-10-11 rustc -p metaclaw-harp-device --release --target nvptx64-nvidia-cuda -Zbuild-std=core --crate-type cdylib --locked
 if($LASTEXITCODE -ne 0){throw "FP64 PTX build failed: $LASTEXITCODE"}
 $ptx=Join-Path $output 'target/nvptx64-nvidia-cuda/release/metaclaw_harp_device.ptx'
 if(-not(Test-Path -LiteralPath $ptx -PathType Leaf)){throw 'Compiled PTX absent'}
 Copy-Item -LiteralPath $ptx -Destination (Join-Path $output 'metaclaw_harp_f64.ptx')
}finally{
 Pop-Location
 $env:RUSTFLAGS=$savedFlags;$env:CARGO_TARGET_DIR=$savedTarget;$env:CARGO_BUILD_JOBS=$savedJobs
}
