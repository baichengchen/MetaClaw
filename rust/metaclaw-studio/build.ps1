param(
    [Parameter(Mandatory=$true)][string]$Output,
    [string]$Bindgen='C:/MetaClaw/Tools/wasm-bindgen-0.2.129/bin/wasm-bindgen.exe'
)
$ErrorActionPreference='Stop'
$repoRoot=[System.IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../..'))
$outputRoot=[System.IO.Path]::GetFullPath($Output)
if (Test-Path -LiteralPath $outputRoot) { throw 'Build output must be new; prior artifacts are preserved.' }
if (!(Test-Path -LiteralPath $Bindgen)) { throw 'Install wasm-bindgen-cli 0.2.129 into an explicit private tool location.' }
$cargo=Join-Path $env:USERPROFILE '.cargo/bin/cargo.exe'
$previousTarget=$env:CARGO_TARGET_DIR
$target=if($previousTarget){$previousTarget}else{Join-Path $repoRoot 'tmp/rust-studio-target'}
$env:CARGO_TARGET_DIR=$target
Push-Location $repoRoot
try {
    & $cargo build -p metaclaw-studio --target wasm32-unknown-unknown --release --locked
    if ($LASTEXITCODE -ne 0) { throw 'Rust WASM compilation failed.' }
    New-Item -ItemType Directory -Path $outputRoot | Out-Null
    & $Bindgen (Join-Path $target 'wasm32-unknown-unknown/release/metaclaw_studio.wasm') --target web --out-dir (Join-Path $outputRoot 'pkg')
    if ($LASTEXITCODE -ne 0) { throw 'WASM browser binding generation failed.' }
    foreach($name in @('index.html','bootstrap.js','studio.css')) { Copy-Item -LiteralPath (Join-Path $PSScriptRoot "web/$name") -Destination (Join-Path $outputRoot $name) }
    $katex=Join-Path $repoRoot 'demos/metaRayBan_antenna/site/node_modules/katex'
    if(!(Test-Path -LiteralPath (Join-Path $katex 'dist/katex.mjs'))){throw 'Pinned site KaTeX dependency is absent.'}
    $mathOutput=Join-Path $outputRoot 'vendor/katex'
    New-Item -ItemType Directory -Path $mathOutput|Out-Null
    foreach($name in @('katex.mjs','katex.min.css')){Copy-Item -LiteralPath (Join-Path $katex "dist/$name") -Destination (Join-Path $mathOutput $name)}
    Copy-Item -LiteralPath (Join-Path $katex 'dist/fonts') -Destination (Join-Path $mathOutput 'fonts') -Recurse
    Copy-Item -LiteralPath (Join-Path $katex 'LICENSE') -Destination (Join-Path $mathOutput 'LICENSE.txt')
    [ordered]@{schema='metaclaw.rust-studio-build/1';built_at_utc=[DateTime]::UtcNow.ToString('o');source=$PSScriptRoot;output=$outputRoot;target='wasm32-unknown-unknown';bindgen_version=(& $Bindgen --version);compiler=(& (Join-Path $env:USERPROFILE '.cargo/bin/rustc.exe') --version);publication=$false;solver_dispatch=$false} | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $outputRoot 'BUILD.json') -Encoding utf8
} finally { Pop-Location; $env:CARGO_TARGET_DIR=$previousTarget }
