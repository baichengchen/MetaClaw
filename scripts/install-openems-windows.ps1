[CmdletBinding()]
param(
    [string]$InstallRoot = "",
    [string]$PythonExe = "",
    [string]$ArchivePath = "",
    [switch]$DryRun,
    [Alias("JsonOnly")][switch]$YamlOnly
)

$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "owned-yaml.ps1")
$yamlCodecPath = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot "../python/metaclaw_core/yaml_io.py"))

$ReleaseVersion = "v0.37.0-rc1"
$OpenEmsVersion = "0.37.0rc1"
$CsxCadVersion = "0.7.0rc1"
$AssetName = "openEMS_x64_v0.37.0-rc1_msvc.zip"
$AssetUrl = "https://github.com/thliebig/openEMS-Project/releases/download/v0.37.0-rc1/$AssetName"
$AssetSize = [Int64]50137868
$AssetSha256 = "7ed0e3a271b4d1d0446cafcdaf1cb2a8e77fbf05f970e37faf620364f6556a4c"

$WheelPins = [ordered]@{
    "csxcad-0.7.0rc1-cp313-cp313-win_amd64.whl" = [ordered]@{
        size = [Int64]480055
        sha256 = "97bd57d2337eb5593275cb8acc2c389f0406862f5b4c35daa0b31daf49b5e014"
    }
    "openems-0.37.0rc1-cp313-cp313-win_amd64.whl" = [ordered]@{
        size = [Int64]185418
        sha256 = "0a2bae70e39029a5502cb2e4b96c74e785091ca09df2da12310bf615ebd86020"
    }
    "csxcad-0.7.0rc1-cp314-cp314-win_amd64.whl" = [ordered]@{
        size = [Int64]497985
        sha256 = "90c84d010418c62605e6a7c23c7ae3e9c54fcfac4a7be308e5578b401bce719d"
    }
    "openems-0.37.0rc1-cp314-cp314-win_amd64.whl" = [ordered]@{
        size = [Int64]190572
        sha256 = "08051474eb592be369661abe9a5466917f93af82c231949a13b0f003c992b4ea"
    }
}

# Critical native entry points and libraries are pinned as well as the archive.
# This makes a reused runtime fail closed if its solver binaries have changed.
$CoreRuntimePins = [ordered]@{
    "openEMS.exe" = [ordered]@{ size = [Int64]16896; sha256 = "cd1a1e90c505b2382b707ad27296013722058f5dc09afea4a0009f94de40f9fb" }
    "AppCSXCAD.exe" = [ordered]@{ size = [Int64]34816; sha256 = "ec353b8ce2d80464cf3b26956ed20105115fa3a063946ee658e88f50c06fea53" }
    "nf2ff.exe" = [ordered]@{ size = [Int64]16384; sha256 = "faca6c01f2fcf0156e6aa4ef7371d20cacf6978b16a6e9da1679c9c89a1b4389" }
    "sar_calc.exe" = [ordered]@{ size = [Int64]63488; sha256 = "5cee395e20523aaa7da2f9dc54d0dbc5280b804a25244a985f31d733c8f35229" }
    "openEMS.dll" = [ordered]@{ size = [Int64]801792; sha256 = "cddecdcf0275cd21f46279af57f28de781d6510135a946e56f1ed173e62c3c91" }
    "CSXCAD.dll" = [ordered]@{ size = [Int64]568320; sha256 = "d6972f610121b2b417a1a712915451e33cc2bee80367d08cc2be6591834de272" }
    "fparser.dll" = [ordered]@{ size = [Int64]724480; sha256 = "16dadee33c67e928aa10bf4e5c509716980616cfd9a7333cc0e596223ca7876f" }
    "nf2ff.dll" = [ordered]@{ size = [Int64]210944; sha256 = "dcbf3728b0fcec4f46e740f0da7b9e99896c4d727db173e82153010d15c2493f" }
    "hdf5.dll" = [ordered]@{ size = [Int64]4166144; sha256 = "eefe2690e77ac65a4e6c6265c4bec4929684b5b77cb371653b36ec4d38eba48c" }
    "hdf5_hl.dll" = [ordered]@{ size = [Int64]128000; sha256 = "376c75889314ef67411fa3e969329d9149628770c678ed450b429637d4715db1" }
}

# Exact versions prevent a later resolver run from silently changing the worker.
# The release wheels themselves are local, hash-checked artifacts installed below.
$DependencyPins = @(
    "numpy==2.5.2",
    "h5py==3.16.0",
    "matplotlib==3.11.1",
    "contourpy==1.3.3",
    "cycler==0.12.1",
    "fonttools==4.63.0",
    "kiwisolver==1.5.0",
    "packaging==26.3",
    "pillow==12.3.0",
    "pyparsing==3.3.2",
    "python-dateutil==2.9.0.post0",
    "six==1.17.0"
)

function Test-IsReparsePoint {
    param([System.IO.FileSystemInfo]$Item)
    return (($Item.Attributes -band [IO.FileAttributes]::ReparsePoint) -ne 0)
}

function Assert-RegularFile {
    param(
        [string]$Path,
        [string]$Label
    )
    $item = Get-Item -LiteralPath $Path -Force -ErrorAction Stop
    if ($item.PSIsContainer -or (Test-IsReparsePoint $item)) {
        throw "$Label must be a regular non-link file: $Path"
    }
    return $item
}

function Assert-RegularDirectory {
    param(
        [string]$Path,
        [string]$Label
    )
    $item = Get-Item -LiteralPath $Path -Force -ErrorAction Stop
    if (-not $item.PSIsContainer -or (Test-IsReparsePoint $item)) {
        throw "$Label must be a regular non-link directory: $Path"
    }
    return $item
}

function Get-SafeAbsolutePath {
    param(
        [string]$Path,
        [string]$Label
    )
    if ([string]::IsNullOrWhiteSpace($Path) -or -not [IO.Path]::IsPathRooted($Path)) {
        throw "$Label must be an absolute path."
    }
    $fullPath = [IO.Path]::GetFullPath($Path)
    $pathRoot = [IO.Path]::GetPathRoot($fullPath)
    if ($fullPath.TrimEnd([IO.Path]::DirectorySeparatorChar, [IO.Path]::AltDirectorySeparatorChar) -eq
        $pathRoot.TrimEnd([IO.Path]::DirectorySeparatorChar, [IO.Path]::AltDirectorySeparatorChar)) {
        throw "$Label cannot be a filesystem root."
    }
    return $fullPath
}

function Assert-ExistingAncestorsAreRegular {
    param([string]$Path)
    $cursor = [IO.Path]::GetFullPath($Path)
    while (-not (Test-Path -LiteralPath $cursor)) {
        $parent = Split-Path -Parent $cursor
        if ([string]::IsNullOrWhiteSpace($parent) -or $parent -eq $cursor) {
            throw "No existing parent directory was found for: $Path"
        }
        $cursor = $parent
    }
    while (-not [string]::IsNullOrWhiteSpace($cursor)) {
        [void](Assert-RegularDirectory -Path $cursor -Label "Existing install-root ancestor")
        $parent = Split-Path -Parent $cursor
        if ([string]::IsNullOrWhiteSpace($parent) -or $parent -eq $cursor) {
            break
        }
        $cursor = $parent
    }
}

function Assert-FilePin {
    param(
        [string]$Path,
        [Int64]$ExpectedSize,
        [string]$ExpectedSha256,
        [string]$Label
    )
    $item = Assert-RegularFile -Path $Path -Label $Label
    if ($item.Length -ne $ExpectedSize) {
        throw "$Label size mismatch: expected $ExpectedSize bytes, observed $($item.Length): $Path"
    }
    $observed = (Get-FileHash -LiteralPath $item.FullName -Algorithm SHA256).Hash.ToLowerInvariant()
    if ($observed -ne $ExpectedSha256.ToLowerInvariant()) {
        throw "$Label SHA-256 mismatch: expected $ExpectedSha256, observed ${observed}: $Path"
    }
    return $item.FullName
}

function Invoke-NativeChecked {
    param(
        [string]$FilePath,
        [string[]]$ArgumentList,
        [string]$Label
    )
    # Windows PowerShell represents a native process' stderr as non-terminating
    # NativeCommandError records. Capture those records without allowing the
    # script-wide Stop policy to abort before the actual process exit code is read.
    $savedErrorActionPreference = $ErrorActionPreference
    try {
        $ErrorActionPreference = "Continue"
        $lines = @(& $FilePath @ArgumentList 2>&1 | ForEach-Object { [string]$_ })
        $exitCode = $LASTEXITCODE
    } finally {
        $ErrorActionPreference = $savedErrorActionPreference
    }
    if (-not $YamlOnly -and $lines.Count -gt 0) {
        $lines | ForEach-Object { Write-Verbose "[$Label] $_" }
    }
    if ($exitCode -ne 0) {
        $detail = $lines -join [Environment]::NewLine
        throw "$Label failed with exit code $exitCode.$([Environment]::NewLine)$detail"
    }
    return $lines
}

function Read-YamlProbe {
    param([string[]]$Lines, [string]$Label, [string]$PythonCommand, [string[]]$PythonPrefix = @())
    $marker = [Array]::LastIndexOf($Lines, 'METACLAW_YAML_RESULT_V2')
    if ($marker -lt 0 -or $marker -ge $Lines.Count - 1) { throw "$Label did not emit its YAML result marker." }
    $text = $Lines[($marker + 1)..($Lines.Count - 1)] -join "`n"
    return ConvertFrom-MetaClawYamlDocument -Text $text -PythonCommand $PythonCommand -PythonPrefix $PythonPrefix
}

function Probe-PythonCommand {
    param(
        [string]$Command,
        [string[]]$PrefixArguments
    )
    $probeCode = @'
import os, platform, struct, sys, runpy
yaml = runpy.run_path(sys.argv[1])
print('METACLAW_YAML_RESULT_V2')
print(yaml['dumps']({
    'executable': os.path.realpath(sys.executable),
    'implementation': platform.python_implementation(),
    'major': sys.version_info.major,
    'minor': sys.version_info.minor,
    'micro': sys.version_info.micro,
    'bits': struct.calcsize('P') * 8,
    'machine': platform.machine(),
}, sort_keys=True))
'@
    try {
        $lines = @(& $Command @PrefixArguments -B -c $probeCode $yamlCodecPath 2>$null | ForEach-Object { [string]$_ })
        if ($LASTEXITCODE -ne 0) {
            return $null
        }
        return Read-YamlProbe -Lines $lines -Label "Python probe" -PythonCommand $Command -PythonPrefix $PrefixArguments
    } catch {
        return $null
    }
}

function Test-CompatiblePythonInfo {
    param($Info)
    if ($null -eq $Info) {
        return $false
    }
    return (
        $Info.implementation -eq "CPython" -and
        [int]$Info.major -eq 3 -and
        [int]$Info.minor -in @(13, 14) -and
        [int]$Info.bits -eq 64 -and
        ([string]$Info.machine).ToLowerInvariant() -in @("amd64", "x86_64")
    )
}

function Select-CompatiblePython {
    param([string]$RequestedPython)
    if (-not [string]::IsNullOrWhiteSpace($RequestedPython)) {
        $requested = Get-SafeAbsolutePath -Path $RequestedPython -Label "PythonExe"
        $requestedItem = Assert-RegularFile -Path $requested -Label "PythonExe"
        $info = Probe-PythonCommand -Command $requestedItem.FullName -PrefixArguments @()
        if (-not (Test-CompatiblePythonInfo $info)) {
            throw "PythonExe must be 64-bit CPython 3.13 or 3.14."
        }
        return $info
    }

    $pyLauncher = Get-Command py.exe -ErrorAction SilentlyContinue
    if ($pyLauncher) {
        # Prefer 3.13: this release was exercised end-to-end with its cp313 wheels.
        foreach ($selector in @("-3.13-64", "-3.14-64", "-3.13", "-3.14")) {
            $info = Probe-PythonCommand -Command $pyLauncher.Source -PrefixArguments @($selector)
            if (Test-CompatiblePythonInfo $info) {
                return $info
            }
        }
    }

    foreach ($name in @("python.exe", "python")) {
        $command = Get-Command $name -ErrorAction SilentlyContinue
        if ($command) {
            $info = Probe-PythonCommand -Command $command.Source -PrefixArguments @()
            if (Test-CompatiblePythonInfo $info) {
                return $info
            }
        }
    }
    throw "No compatible interpreter found. Install 64-bit CPython 3.13 or 3.14, or pass -PythonExe."
}

function Test-InstalledPackagePins {
    param(
        [string]$VenvPython,
        [string]$AbiTag
    )
    $expected = [ordered]@{
        CSXCAD = $CsxCadVersion
        openEMS = $OpenEmsVersion
    }
    foreach ($pin in $DependencyPins) {
        $parts = $pin -split '==', 2
        $expected[$parts[0]] = $parts[1]
    }
    $expectedArgument = ($expected.GetEnumerator() | ForEach-Object { "$($_.Key)==$($_.Value)" }) -join ";"
    $code = @'
import importlib.metadata as metadata
import sys, runpy
yaml = runpy.run_path(sys.argv[2])
expected = dict(item.split('==', 1) for item in sys.argv[1].split(';'))
observed = {}
errors = []
for package, wanted in expected.items():
    try:
        got = metadata.version(package)
    except metadata.PackageNotFoundError:
        got = None
    observed[package] = got
    if got != wanted:
        errors.append({'package': package, 'expected': wanted, 'observed': got})
print('METACLAW_YAML_RESULT_V2')
print(yaml['dumps']({'ok': not errors, 'observed': observed, 'errors': errors}, sort_keys=True))
'@
    $lines = Invoke-NativeChecked -FilePath $VenvPython -ArgumentList @("-B", "-c", $code, $expectedArgument, $yamlCodecPath) -Label "venv package audit ($AbiTag)"
    return Read-YamlProbe -Lines $lines -Label "venv package audit" -PythonCommand $VenvPython
}

if ([Environment]::OSVersion.Platform -ne [PlatformID]::Win32NT) {
    throw "This bootstrap supports Windows only."
}

if ([string]::IsNullOrWhiteSpace($InstallRoot)) {
    if ([string]::IsNullOrWhiteSpace($env:LOCALAPPDATA)) {
        throw "LOCALAPPDATA is unavailable; pass an absolute -InstallRoot in a user-writable directory."
    }
    $InstallRoot = Join-Path $env:LOCALAPPDATA "MetaClaw\solvers\openems\$ReleaseVersion"
}
$InstallRoot = Get-SafeAbsolutePath -Path $InstallRoot -Label "InstallRoot"
Assert-ExistingAncestorsAreRegular -Path $InstallRoot

$selectedPython = Select-CompatiblePython -RequestedPython $PythonExe
$basePython = (Assert-RegularFile -Path ([string]$selectedPython.executable) -Label "Selected Python").FullName
$abiTag = "cp3$([int]$selectedPython.minor)"
$runtimeRoot = Join-Path $InstallRoot "runtime"
$venvRoot = Join-Path $InstallRoot "venv-$abiTag"
$venvPython = Join-Path $venvRoot "Scripts\python.exe"

$providedArchive = -not [string]::IsNullOrWhiteSpace($ArchivePath)
if ($providedArchive) {
    $ArchivePath = Get-SafeAbsolutePath -Path $ArchivePath -Label "ArchivePath"
} else {
    $ArchivePath = Join-Path $InstallRoot $AssetName
}

$planned = [ordered]@{
    schema = "metaclaw.openems-windows-bootstrap/2.0"
    status = if ($DryRun) { "planned" } else { "installing" }
    release = $ReleaseVersion
    openems_version = $OpenEmsVersion
    csxcad_version = $CsxCadVersion
    asset = [ordered]@{
        url = $AssetUrl
        name = $AssetName
        size = $AssetSize
        sha256 = $AssetSha256
        path = $ArchivePath
        provided = $providedArchive
    }
    install_root = $InstallRoot
    runtime_root = $runtimeRoot
    venv_root = $venvRoot
    base_python = $basePython
    python_version = "$($selectedPython.major).$($selectedPython.minor).$($selectedPython.micro)"
    python_abi = $abiTag
    environment = [ordered]@{
        CSXCAD_INSTALL_PATH = $runtimeRoot
        OPENEMS_INSTALL_PATH = $runtimeRoot
        PATH_prepend = $runtimeRoot
        METACLAW_OPENEMS_PYTHON = $venvPython
        METACLAW_OPENEMS_ROOT = $runtimeRoot
    }
}

if ($DryRun) {
    if ($providedArchive) {
        [void](Assert-FilePin -Path $ArchivePath -ExpectedSize $AssetSize -ExpectedSha256 $AssetSha256 -Label "Provided openEMS archive")
        $planned.asset["verified"] = $true
    } else {
        $planned.asset["verified"] = $false
    }
    ConvertTo-MetaClawYamlDocument $planned
    exit 0
}

if (-not (Test-Path -LiteralPath $InstallRoot)) {
    New-Item -ItemType Directory -Path $InstallRoot -ErrorAction Stop | Out-Null
}
$installRootItem = Assert-RegularDirectory -Path $InstallRoot -Label "InstallRoot"
$InstallRoot = $installRootItem.FullName

$lockPath = Join-Path $InstallRoot ".install.lock"
$lockStream = $null
try {
    if (Test-Path -LiteralPath $lockPath) {
        [void](Assert-RegularFile -Path $lockPath -Label "Install lock")
    }
    $lockStream = [IO.File]::Open($lockPath, [IO.FileMode]::OpenOrCreate, [IO.FileAccess]::ReadWrite, [IO.FileShare]::None)

    if ($providedArchive) {
        [void](Assert-FilePin -Path $ArchivePath -ExpectedSize $AssetSize -ExpectedSha256 $AssetSha256 -Label "Provided openEMS archive")
    } elseif (Test-Path -LiteralPath $ArchivePath) {
        [void](Assert-FilePin -Path $ArchivePath -ExpectedSize $AssetSize -ExpectedSha256 $AssetSha256 -Label "Cached openEMS archive")
    } else {
        $downloadPath = Join-Path $InstallRoot ("$AssetName.download-{0}-{1}" -f $PID, [Guid]::NewGuid().ToString("N"))
        if (-not $YamlOnly) {
            Write-Verbose "Downloading $AssetUrl"
        }
        [Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
        Invoke-WebRequest -Uri $AssetUrl -OutFile $downloadPath -UseBasicParsing
        [void](Assert-FilePin -Path $downloadPath -ExpectedSize $AssetSize -ExpectedSha256 $AssetSha256 -Label "Downloaded openEMS archive")
        if (Test-Path -LiteralPath $ArchivePath) {
            throw "Archive destination appeared during download; refusing to overwrite it: $ArchivePath"
        }
        Move-Item -LiteralPath $downloadPath -Destination $ArchivePath -ErrorAction Stop
    }

    if (Test-Path -LiteralPath $runtimeRoot) {
        [void](Assert-RegularDirectory -Path $runtimeRoot -Label "Existing openEMS runtime")
    } else {
        $stageRoot = Join-Path $InstallRoot ("extract-{0}-{1}" -f $PID, [Guid]::NewGuid().ToString("N"))
        New-Item -ItemType Directory -Path $stageRoot -ErrorAction Stop | Out-Null
        Expand-Archive -LiteralPath $ArchivePath -DestinationPath $stageRoot -ErrorAction Stop
        $extractedRoot = Join-Path $stageRoot "openEMS"
        [void](Assert-RegularDirectory -Path $extractedRoot -Label "Extracted openEMS runtime")
        if (Test-Path -LiteralPath $runtimeRoot) {
            throw "Runtime destination appeared during extraction; refusing to overwrite it: $runtimeRoot"
        }
        Move-Item -LiteralPath $extractedRoot -Destination $runtimeRoot -ErrorAction Stop
    }

    $validatedWheels = [ordered]@{}
    foreach ($wheelName in $WheelPins.Keys) {
        $pin = $WheelPins[$wheelName]
        $wheelPath = Join-Path $runtimeRoot "python\$wheelName"
        $validatedPath = Assert-FilePin -Path $wheelPath -ExpectedSize $pin.size -ExpectedSha256 $pin.sha256 -Label "Bundled wheel $wheelName"
        $validatedWheels[$wheelName] = $validatedPath
    }

    $validatedRuntimeFiles = [ordered]@{}
    foreach ($runtimeName in $CoreRuntimePins.Keys) {
        $pin = $CoreRuntimePins[$runtimeName]
        $runtimePath = Join-Path $runtimeRoot $runtimeName
        $validatedRuntimeFiles[$runtimeName] = Assert-FilePin -Path $runtimePath -ExpectedSize $pin.size -ExpectedSha256 $pin.sha256 -Label "Core runtime file $runtimeName"
    }

    $openemsExe = $validatedRuntimeFiles["openEMS.exe"]
    $appCsxCadExe = $validatedRuntimeFiles["AppCSXCAD.exe"]
    $nf2ffExe = $validatedRuntimeFiles["nf2ff.exe"]
    $sarCalcExe = $validatedRuntimeFiles["sar_calc.exe"]

    $venvAlreadyExists = Test-Path -LiteralPath $venvRoot
    if ($venvAlreadyExists) {
        [void](Assert-RegularDirectory -Path $venvRoot -Label "Existing openEMS venv")
        [void](Assert-RegularFile -Path $venvPython -Label "Existing openEMS venv Python")
        $venvInfo = Probe-PythonCommand -Command $venvPython -PrefixArguments @()
        if (-not (Test-CompatiblePythonInfo $venvInfo) -or
            [int]$venvInfo.minor -ne [int]$selectedPython.minor) {
            throw "Existing venv is not the expected 64-bit CPython $($selectedPython.major).$($selectedPython.minor): $venvRoot"
        }
        $packageAudit = Test-InstalledPackagePins -VenvPython $venvPython -AbiTag $abiTag
        if (-not $packageAudit.ok) {
            $details = ConvertTo-MetaClawYamlDocument $packageAudit.errors
            throw "Existing venv does not match the pinned package set. It was left unchanged; choose a new -InstallRoot. Details: $details"
        }
    } else {
        $null = Invoke-NativeChecked -FilePath $basePython -ArgumentList @("-m", "venv", $venvRoot) -Label "create openEMS venv"
        [void](Assert-RegularFile -Path $venvPython -Label "New openEMS venv Python")

        $dependencyArgs = @(
            "-m", "pip", "install",
            "--disable-pip-version-check",
            "--no-input",
            "--only-binary=:all:",
            "--upgrade-strategy", "only-if-needed"
        ) + $DependencyPins
        $null = Invoke-NativeChecked -FilePath $venvPython -ArgumentList $dependencyArgs -Label "install pinned openEMS Python dependencies"

        $csxWheel = $validatedWheels["csxcad-$CsxCadVersion-$abiTag-$abiTag-win_amd64.whl"]
        $openemsWheel = $validatedWheels["openems-$OpenEmsVersion-$abiTag-$abiTag-win_amd64.whl"]
        if ([string]::IsNullOrWhiteSpace($csxWheel) -or [string]::IsNullOrWhiteSpace($openemsWheel)) {
            throw "No bundled wheels match selected ABI $abiTag."
        }
        $null = Invoke-NativeChecked -FilePath $venvPython -ArgumentList @(
            "-m", "pip", "install", "--disable-pip-version-check", "--no-input", "--no-deps", $csxWheel
        ) -Label "install pinned CSXCAD wheel"
        $null = Invoke-NativeChecked -FilePath $venvPython -ArgumentList @(
            "-m", "pip", "install", "--disable-pip-version-check", "--no-input", "--no-deps", $openemsWheel
        ) -Label "install pinned openEMS wheel"

        $packageAudit = Test-InstalledPackagePins -VenvPython $venvPython -AbiTag $abiTag
        if (-not $packageAudit.ok) {
            $details = ConvertTo-MetaClawYamlDocument $packageAudit.errors
            throw "New venv failed the pinned package audit. It was preserved for inspection. Details: $details"
        }
    }

    $savedCsx = $env:CSXCAD_INSTALL_PATH
    $savedOpenems = $env:OPENEMS_INSTALL_PATH
    $savedPath = $env:PATH
    try {
        $env:CSXCAD_INSTALL_PATH = $runtimeRoot
        $env:OPENEMS_INSTALL_PATH = $runtimeRoot
        $env:PATH = "$runtimeRoot;$savedPath"

        $importCode = @'
import sys, runpy
yaml = runpy.run_path(sys.argv[1])
import CSXCAD
import openEMS
from CSXCAD import ContinuousStructure
from openEMS import openEMS as Solver
csx = ContinuousStructure()
solver = Solver()
solver.SetCSX(csx)
print('METACLAW_YAML_RESULT_V2')
print(yaml['dumps']({
    'csxcad_version': CSXCAD.__version__,
    'openems_version': openEMS.__version__,
    'objects_created': True,
}, sort_keys=True))
'@
        $importLines = Invoke-NativeChecked -FilePath $venvPython -ArgumentList @("-B", "-c", $importCode, $yamlCodecPath) -Label "openEMS Python import health check"
        $importHealth = Read-YamlProbe -Lines $importLines -Label "openEMS Python import health check" -PythonCommand $venvPython
        if ($importHealth.csxcad_version -ne $CsxCadVersion -or
            $importHealth.openems_version -ne $OpenEmsVersion -or
            -not $importHealth.objects_created) {
            throw "openEMS Python health check returned unexpected versions or object state."
        }

        $helpLines = Invoke-NativeChecked -FilePath $openemsExe -ArgumentList @("--help") -Label "openEMS CLI health check"
        $helpText = $helpLines -join "`n"
        if ($helpText -notmatch [regex]::Escape("version $ReleaseVersion") -or
            $helpText -notmatch [regex]::Escape("CSXCAD -- Version: v0.7.0-rc1")) {
            throw "openEMS CLI health check did not report the pinned openEMS/CSXCAD versions."
        }
    } finally {
        $env:CSXCAD_INSTALL_PATH = $savedCsx
        $env:OPENEMS_INSTALL_PATH = $savedOpenems
        $env:PATH = $savedPath
    }

    $result = [ordered]@{
        schema = "metaclaw.openems-windows-bootstrap/2.0"
        status = "ready"
        release = $ReleaseVersion
        openems_version = $OpenEmsVersion
        csxcad_version = $CsxCadVersion
        install_root = $InstallRoot
        runtime_root = $runtimeRoot
        venv_root = $venvRoot
        python = [ordered]@{
            base_executable = $basePython
            worker_executable = $venvPython
            version = "$($selectedPython.major).$($selectedPython.minor).$($selectedPython.micro)"
            abi = $abiTag
        }
        asset = [ordered]@{
            path = $ArchivePath
            url = $AssetUrl
            size = $AssetSize
            sha256 = $AssetSha256
            provided = $providedArchive
            verified = $true
        }
        wheels = $WheelPins
        core_runtime_pins = $CoreRuntimePins
        executables = [ordered]@{
            openems = $openemsExe
            appcsxcad = $appCsxCadExe
            nf2ff = $nf2ffExe
            sar_calc = $sarCalcExe
        }
        environment = [ordered]@{
            CSXCAD_INSTALL_PATH = $runtimeRoot
            OPENEMS_INSTALL_PATH = $runtimeRoot
            PATH_prepend = $runtimeRoot
            METACLAW_OPENEMS_PYTHON = $venvPython
            METACLAW_OPENEMS_ROOT = $runtimeRoot
        }
        health = [ordered]@{
            archive_verified = $true
            all_bundled_wheels_verified = $true
            core_runtime_files_verified = $true
            package_pins_verified = $true
            python_import = $true
            solver_objects_created = $true
            cli_help = $true
            native_solve_executed = $false
        }
        notes = @(
            "The bootstrap does not persistently change PATH or user/system environment variables.",
            "A native simulation is deliberately outside installation health checks.",
            "The official Windows package is CPU-only; use --numThreads for multithreaded solver runs."
        )
    }
    ConvertTo-MetaClawYamlDocument $result
} finally {
    if ($null -ne $lockStream) {
        $lockStream.Dispose()
    }
}
