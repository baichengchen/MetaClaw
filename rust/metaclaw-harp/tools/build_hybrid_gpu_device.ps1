param([Parameter(Mandatory=$true)][string]$NewOutput)
$ErrorActionPreference='Stop'
$output=[IO.Path]::GetFullPath($NewOutput)
if (Test-Path -LiteralPath $output) {throw 'Use a new build directory'}
$source=(Resolve-Path -LiteralPath (Join-Path $PSScriptRoot 'hybrid_gpu_device.rs')).Path.Replace('\','/')
[IO.Directory]::CreateDirectory($output) | Out-Null
$manifest=@"
[package]
name = "metaclaw-hybrid-device-diagnostic"
version = "0.1.0"
edition = "2024"
publish = false
[lib]
path = "$source"
crate-type = ["cdylib"]
[features]
std = []
[workspace]
[profile.release]
panic = "abort"
opt-level = 3
codegen-units = 1
"@
[IO.File]::WriteAllText((Join-Path $output 'Cargo.toml'),$manifest,[Text.UTF8Encoding]::new($false))
$savedFlags=$env:RUSTFLAGS;$savedTarget=$env:CARGO_TARGET_DIR
try {
 $env:RUSTFLAGS='-Ctarget-cpu=sm_89 -Cpanic=abort'
 $env:CARGO_TARGET_DIR=Join-Path $output 'target'
 & "$env:USERPROFILE/.cargo/bin/cargo.exe" +nightly-2026-10-11 rustc --manifest-path (Join-Path $output 'Cargo.toml') --release --target nvptx64-nvidia-cuda -Zbuild-std=core --crate-type cdylib
 if($LASTEXITCODE -ne 0){throw "PTX build failed: $LASTEXITCODE"}
} finally {$env:RUSTFLAGS=$savedFlags;$env:CARGO_TARGET_DIR=$savedTarget}
