import fs from "node:fs";
import { loads, dumps } from '../../utils/yaml-codec.mjs';
import path from "node:path";
import os from "node:os";
import { spawnSync } from "node:child_process";
import {
  assertManagedInstallationTarget, extractFromEmbedded, extractAgentSkillsFromEmbedded,
  extractRepositoryContracts, buildInstallationVersionMetadata, createWindowsUninstallerExe,
  createDesktopShortcut, mergeEnvLines,
} from "../setup.js";
import { PYTHON_ASSETS, PYTHON_ASSET_MANIFEST, AGENT_SKILL_ASSETS, AGENT_SKILL_ASSET_MANIFEST } from "../python-assets.js";
import { registerWindowsInstallation } from "../windows-registration.js";
import { download, hashFile, plainTree } from "./download.js";
import { promoteInstallation } from "./promote.js";
import { copyPrivatePython, PRIVATE_PYTHON_PATH, selectReusablePython, validateReusePaths } from "./reuse.js";
import { parseInstallOptions } from "./options.js";
import { prepareUnifiedPython } from "../unified-python.js";
import { registerManagedHfss } from "../managed-hfss.js";
import { detectHfss } from "../detect.js";
import { renderTorchPipRequirements, selectTorchBuild } from "./torch.js";
import { runtimePins as pins } from "./installer-data.js";
import { PRIVATE_WORKBENCH_MAX_BYTES, readPrivateWorkbenchArchive, validatePrivateWorkbench } from "./private-workbench.js";
import { SUITE_DOWNLOAD_NAME, stageBundledSuiteDelivery, suiteInstallationMetadata, verifyStagedWindowsLoader } from "./suite.js";
import { GEOMETRY_WORKER_ENTRY, GeometrySetupError, stageGeometryRuntime } from "./geometry-runtime.js";
import { readWindowsCrt, stageWindowsCrt, WINDOWS_CRT_FILES } from "./windows-crt.js";
import { verifyInstalledPython } from "./verify-python.js";

const quote = (s: string): string => `'${s.replaceAll("'", "''")}'`;
function run(exe: string, args: string[], timeout = 120_000, visible = false): string {
  const env: NodeJS.ProcessEnv = { ...process.env, PYTHONDONTWRITEBYTECODE: "1" };
  for (const k of Object.keys(env)) if (/^(PYTHONHOME|PYTHONPATH|NODE_OPTIONS)$/i.test(k)) delete env[k];
  const p = spawnSync(exe, args, { env, timeout, windowsHide: true, encoding: "utf8", stdio: visible ? "inherit" : "pipe", maxBuffer: 4 * 1024 * 1024 });
  if (p.error || p.status !== 0) throw new Error(`Setup command failed (${path.basename(exe)}): ${p.error?.message ?? p.stderr ?? p.status}`, { cause: p.error });
  return p.stdout ?? "";
}
function unpack(archive: string, destination: string, maxBytes?: number, maxFiles?: number): void {
  plainTree(destination);
  fs.mkdirSync(destination, { recursive: true });
  const script = [
    "$ErrorActionPreference = 'Stop'", "Add-Type -AssemblyName System.IO.Compression.FileSystem",
    `$zip = [IO.Compression.ZipFile]::OpenRead(${quote(archive)})`,
    "try {", " $seen = [Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)",
    ...(maxBytes !== undefined ? [` if (($zip.Entries | Measure-Object -Property Length -Sum).Sum -gt ${maxBytes} -or $zip.Entries.Count -gt ${maxFiles}) { throw 'Private archive exceeds extraction bounds' }`] : []),
    " foreach ($e in $zip.Entries) {",
    "  if ($e.FullName -match '(^/|\\\\|:|(^|/)\\.\\.(/|$))' -or -not $seen.Add($e.FullName)) { throw 'Unsafe archive member' }",
    `  $out = [IO.Path]::Combine(${quote(destination)}, $e.FullName)`,
    "  if ($e.FullName.EndsWith('/')) { [IO.Directory]::CreateDirectory($out) | Out-Null; continue }",
    "  [IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($out)) | Out-Null",
    "  [IO.Compression.ZipFileExtensions]::ExtractToFile($e, $out, $false)",
    " }", "} finally { $zip.Dispose() }",
  ].join("\n");
  run("powershell.exe", ["-NoProfile", "-NonInteractive", "-EncodedCommand", Buffer.from(script, "utf16le").toString("base64")]);
}

// INST-1 pre-flight: begin
// Three refusals before the first download or the staging folder (release plan D11, D12). Each ends
// "Nothing was changed."; the probes only read, list, or open a file for writing and close it again.
// Free space: the need of a volume is the shares PY-5 b measured on it, added up, plus 1 GiB. The cu128
// figures stand for every CUDA build; cu126 and cu130 were not measured (PY-5).
const SETUP_ENVIRONMENT_BYTES = { cpu: 1_537_751_740, cuda: 5_652_835_638 }; // install volume, environment E: measured 2026-11-14T00:49:15.375Z (cpu), 2026-11-14T00:53:10.322Z (cu128), PY-5
const SETUP_BUILD_PEAK_BYTES = { cpu: 1_572_011_350, cuda: 5_687_095_344 }; // TEMP volume, environment at its peak: measured 2026-11-14T00:49:05.320Z (cpu), 2026-11-14T00:53:01.124Z (cu128), PY-5
const SETUP_WHEEL_CACHE_BYTES = { cpu: 464_237_568, cuda: 3_222_985_972 }; // cache volume, downloaded wheels C: measured 2026-11-14T00:49:17.961Z (cpu), 2026-11-14T00:53:12.929Z (cu128), PY-5
// pip 25.2 also keeps every wheel it downloads in a TEMP "unpack" folder until it exits (pip/_internal/operations/prepare.py:110, :121).
const SETUP_PIP_UNPACK_BYTES = { cpu: 451_979_600, cuda: 3_211_079_600 }; // TEMP volume while pip runs, the 130 downloaded wheels, each size rounded up: measured from PY-5's pip-install.log, pip ended 2026-11-14T00:49:05.320Z (cpu), 2026-11-14T00:53:01.120Z (cu128), PY-5
const SETUP_FREE_SPACE_MARGIN_BYTES = 1024 ** 3;
interface SetupVolume { id: string; label: string; freeBytes: number }
interface SetupPreflightProbes {
  exists(file: string): boolean;
  openForWrite(file: string): void;
  directories(folder: string): string[];
  volume(folder: string): SetupVolume;
  tmpdir(): string;
  systemRoot(): string;
}
interface SetupPreflightTarget { directory: string; cache: string; torchBuild: string; bundledCrt?: boolean; pipWillRun: () => boolean }
function setupPreflightProbes(): SetupPreflightProbes {
  return {
    exists: (file) => fs.existsSync(file),
    openForWrite: (file) => fs.closeSync(fs.openSync(file, "r+")),
    directories: (folder) => fs.existsSync(folder)
      ? fs.readdirSync(folder, { withFileTypes: true }).filter((entry) => entry.isDirectory()).map((entry) => entry.name) : [],
    volume: (folder) => {
      let at = path.resolve(folder);
      while (!fs.existsSync(at) && path.dirname(at) !== at) at = path.dirname(at);
      const free = fs.statfsSync(at);
      return { id: String(fs.statSync(at).dev), label: path.parse(at).root.replace(/[\\/]+$/, "") || at, freeBytes: Number(free.bavail) * Number(free.bsize) };
    },
    tmpdir: () => os.tmpdir(),
    systemRoot: () => process.env.SystemRoot ?? process.env.windir ?? "C:\\Windows",
  };
}
function setupPreflight(target: SetupPreflightTarget, probes: SetupPreflightProbes = setupPreflightProbes()): void {
  const refuse = (sentence: string): never => { throw new Error(sentence); };
  // a. promote.ts renames the installation folder as the last step, which fails when a file below it is in use.
  const runtimes = path.join(target.directory, "python-runtime");
  const images = [path.join(target.directory, "metaclaw-suite", "bin", "metaclaw-studio-runtime.exe"), path.join(target.directory, "metaclaw.exe"),
    ...probes.directories(runtimes).map((name) => path.join(runtimes, name, "python.exe"))];
  for (const image of images) {
    if (!probes.exists(image)) continue;
    try { probes.openForWrite(image); } catch (error) {
      if (["EBUSY", "EPERM", "EACCES"].includes((error as NodeJS.ErrnoException).code ?? "")) {
        refuse(`MetaClaw is running from ${target.directory}. Quit it from the MetaClaw tray icon, wait a few seconds, then run this installer again. Nothing was changed.`);
      }
    }
  }
  // b. Only the pip branch builds a new environment; dependency reuse skips this check.
  if (target.pipWillRun()) {
    const build = target.torchBuild === "cpu" ? "cpu" : "cuda";
    const install = path.dirname(target.directory), temp = probes.tmpdir();
    // The two moments that hold the most at once: while pip runs (TEMP: the environment and pip's unpack
    // folder; cache: the wheels), and while cpSync copies the environment (TEMP: the environment; install
    // volume: its copy; cache: the wheels). Each volume needs the larger of its two sums, plus 1 GiB.
    const moments: [string, number][][] = [
      [[temp, SETUP_BUILD_PEAK_BYTES[build] + SETUP_PIP_UNPACK_BYTES[build]], [target.cache, SETUP_WHEEL_CACHE_BYTES[build]]],
      [[install, SETUP_ENVIRONMENT_BYTES[build]], [temp, SETUP_BUILD_PEAK_BYTES[build]], [target.cache, SETUP_WHEEL_CACHE_BYTES[build]]],
    ];
    const volumes = new Map<string, SetupVolume>();
    const needs = new Map<string, { volume: SetupVolume; bytes: number }>();
    for (const folder of [install, temp, target.cache]) volumes.set(folder, probes.volume(folder));
    for (const moment of moments) {
      const sums = new Map<string, { volume: SetupVolume; bytes: number }>();
      for (const [folder, bytes] of moment) {
        const volume = volumes.get(folder) as SetupVolume;
        const sum = sums.get(volume.id) ?? { volume, bytes: SETUP_FREE_SPACE_MARGIN_BYTES };
        sum.bytes += bytes;
        sums.set(volume.id, sum);
      }
      for (const [id, sum] of sums) if ((needs.get(id)?.bytes ?? 0) < sum.bytes) needs.set(id, sum);
    }
    for (const { volume, bytes } of needs.values()) {
      if (volume.freeBytes < bytes) {
        refuse(`Setup needs about ${Math.ceil(bytes / 1e8) / 10} GB free on ${volume.label} and only ${Math.floor(volume.freeBytes / 1e8) / 10} GB is free. Free some space and run this installer again. Nothing was changed.`);
      }
    }
  }
  // An installer using the system prerequisite checks all required libraries before staging.
  if (!target.bundledCrt && !WINDOWS_CRT_FILES.every(name =>
      probes.exists(path.join(probes.systemRoot(), "System32", name)))) {
    refuse("MetaClaw needs the Microsoft Visual C++ 2015-2022 Redistributable (x64). Install it from https://aka.ms/vs/17/release/vc_redist.x64.exe and run this installer again. Nothing was changed.");
  }
}
// Will the pip branch run? The answer of the same selection as at [3/5], with the same arguments; the lock's
// manifest digest is the extracted lock's hash (extraction verifies it). Offline never runs pip. If the
// selection refuses (an explicit source that does not match), b is skipped and that call refuses below.
function setupPipWillRun(directory: string, cache: string, torchBuildId: string, options: { offline: boolean; reuseDependenciesFrom?: string }): boolean {
  if (options.offline) return false;
  const lockPath = `simulation/locks/${torchBuildId === "cpu" ? "requirements-win-py311.lock" : `requirements-win-py311-${torchBuildId}.lock`}`;
  const lockRecord = PYTHON_ASSET_MANIFEST.files.find((file) => file.path === lockPath);
  if (!lockRecord) return true;
  try {
    return selectReusablePython(directory, lockRecord.sha256, pins, { offline: options.offline, source: options.reuseDependenciesFrom, cache }) === null;
  } catch {
    return false;
  }
}
// INST-1 pre-flight: end

export async function installOnline(args: string[]): Promise<void> {
  if (process.platform !== "win32" || process.arch !== "x64") throw new Error("Windows x64 is required");
  const options = parseInstallOptions(args);
  const externalWorkbench = options.privateWorkbench === undefined ? undefined : readPrivateWorkbenchArchive(options.privateWorkbench);
  const directory = path.resolve(options.directory ?? path.join(process.env.LOCALAPPDATA ?? os.homedir(), "MetaClaw"));
  const cache = path.resolve(options.cache ?? path.join(process.env.LOCALAPPDATA ?? os.homedir(), "MetaClawDownloads"));
  if (options.reuseDependenciesFrom !== undefined) validateReusePaths(options.reuseDependenciesFrom, directory, cache);
  assertManagedInstallationTarget(directory);
  const torchBuild = selectTorchBuild(options.torch ?? "auto");
  // INST-1: refuse before the first download or the staging folder.
  const windowsCrt = readWindowsCrt();
  setupPreflight({ directory, cache, torchBuild: torchBuild.id, bundledCrt: windowsCrt !== undefined,
    pipWillRun: () => setupPipWillRun(directory, cache, torchBuild.id, options) });
  // Prepare a complete new installation beside the destination. No partial
  // environment or failed network request is promoted to an installed runtime.
  const parent = path.dirname(directory);
  plainTree(parent);
  fs.mkdirSync(parent, { recursive: true });
  const stage = fs.mkdtempSync(path.join(parent, ".metaclaw-online-"));
  const bundle = path.resolve(__dirname);
  console.log("MetaClaw setup: one Python environment includes the application, PyAEDT, WiTwin and PyTorch.");
  console.log(`PyTorch: ${torchBuild.reason}`);
  try {
    console.log("[1/5] Extracting application code and reference links...");
    extractFromEmbedded(stage, PYTHON_ASSETS, PYTHON_ASSET_MANIFEST);
    extractAgentSkillsFromEmbedded(stage, AGENT_SKILL_ASSETS, AGENT_SKILL_ASSET_MANIFEST);
    extractRepositoryContracts(stage);
    fs.mkdirSync(path.join(stage, "application"));
    if (windowsCrt) {
      fs.writeFileSync(path.join(stage, "application/Microsoft-Visual-Cpp-Runtime.txt"), [
        "Microsoft Visual C++ Runtime 2015-2022 (x64)",
        "Copyright Microsoft Corporation. All rights reserved.",
        "MetaClaw includes unmodified msvcp140.dll, vcruntime140.dll and vcruntime140_1.dll.",
        "Microsoft license terms: https://visualstudio.microsoft.com/license-terms/vs2022-cruntime/",
        "Redistribution information: https://learn.microsoft.com/en-us/visualstudio/releases/2022/redistribution",
        "",
      ].join("\r\n"), { flag: "wx" });
    }
    fs.copyFileSync(path.join(bundle, "app.cjs"), path.join(stage, "application/app.cjs"));
    fs.copyFileSync(path.join(bundle, "torch-builds.yaml"), path.join(stage, "application/gpu-compatibility.yaml"));
    fs.copyFileSync(path.join(bundle, "launcher.exe"), path.join(stage, "metaclaw.exe"));
    fs.copyFileSync(path.join(bundle, "icon.ico"), path.join(stage, "metaclaw.ico"));
    fs.mkdirSync(path.join(stage, "imgs"));
    fs.copyFileSync(path.join(bundle, "icon.ico"), path.join(stage, "imgs/Logo_NoText.ico"));
    fs.mkdirSync(path.join(stage, "papers"));
    fs.copyFileSync(path.join(bundle, "references.yaml"), path.join(stage, "papers/references.yaml"));
    fs.copyFileSync(path.join(bundle, "whatsapp_helper_bundled.cjs"), path.join(stage, "python/simulation/whatsapp_helper_bundled.cjs"));
    const privateArchive = path.join(bundle, "private-workbench.zip");
    let privateWorkbench;
    if (externalWorkbench !== undefined || fs.existsSync(privateArchive)) {
      if (externalWorkbench !== undefined && fs.existsSync(privateArchive)) throw new Error("Choose one private workbench archive source");
      const archiveBytes = externalWorkbench ?? readPrivateWorkbenchArchive(privateArchive);
      const transactionArchive = path.join(stage, "private-workbench.zip");
      fs.writeFileSync(transactionArchive, archiveBytes, { flag: "wx" });
      const workbench = path.join(stage, "application/private-workbench");
      unpack(transactionArchive, workbench, PRIVATE_WORKBENCH_MAX_BYTES + 256 * 1024, 2049);
      privateWorkbench = validatePrivateWorkbench(workbench, options.privateWorkbenchPackageId);
      fs.unlinkSync(transactionArchive);
    }
    // Optional bundled suite (embedded archive or download descriptor): checked
    // completely and staged before promotion. Without either, nothing changes.
    if (fs.existsSync(path.join(bundle, SUITE_DOWNLOAD_NAME))) {
      console.log(options.offline ? "Using the cached MetaClaw suite download; network disabled..." : "Downloading the verified MetaClaw suite...");
    }
    const suite = await stageBundledSuiteDelivery(bundle, { stageRoot: stage, finalRoot: directory, cache, offline: options.offline });
    if (suite?.staticWindowsCrt) {
      verifyStagedWindowsLoader(suite.slot, setupPreflightProbes().systemRoot());
    }
    if (suite && !suite.staticWindowsCrt && windowsCrt) {
      const probes = setupPreflightProbes();
      if (!probes.exists(path.join(probes.systemRoot(), "System32", "vcruntime140.dll"))) {
        throw new Error("This older MetaClaw suite requires the Microsoft Visual C++ 2015-2022 Redistributable (x64). Install it from https://aka.ms/vs/17/release/vc_redist.x64.exe and retry.");
      }
    }
    if (suite) console.log(`MetaClaw suite ${suite.version} staged (${suite.enabled ? "accepted" : "inactive until accepted"}).`);
    const wantsGeometry = suite?.enabled && suite.resources.includes(GEOMETRY_WORKER_ENTRY);
    const managedGeometry = wantsGeometry && !options.offline
      ? await stageGeometryRuntime(stage, suite.slot, cache, unpack, windowsCrt) : undefined;
    if (wantsGeometry && options.offline) console.log("Geometry Setup requires online MetaClaw Setup. Geometry will be unavailable in this offline install.");
    fs.mkdirSync(path.join(stage, "node"));
    const lockName = torchBuild.id === "cpu" ? "requirements-win-py311.lock" : `requirements-win-py311-${torchBuild.id}.lock`;
    const lock = path.join(stage, "python/simulation/locks", lockName);
    const lockHash = hashFile(lock);
    const envRoot = path.join(stage, "python-runtime", lockHash.slice(0, 16));
    const reuse = selectReusablePython(directory, lockHash, pins,
      { offline: options.offline, source: options.reuseDependenciesFrom, cache });
    const previousPython = reuse?.root;
    console.log(options.offline ? "[2/5] Using pinned cached Node.js; network disabled..." : "[2/5] Downloading verified Node.js and Python...");
    const node = await download(pins.node, cache, { offline: options.offline });
    fs.copyFileSync(node, path.join(stage, "node/node.exe"));
    if (previousPython) {
      console.log("[3/5] Reusing the unchanged verified Python dependencies; no pip installation or wheel downloads.");
      copyPrivatePython(previousPython, envRoot);
      stageWindowsCrt(envRoot, windowsCrt);
    } else {
    // Defense in depth: no installer branch may invoke pip in offline mode.
    if (options.offline) throw new Error("Offline installation cannot provision Python with pip");
    const [pythonZip, pipWheel] = await Promise.all([
      download(pins.python, cache, { offline: options.offline }), download(pins.pip, cache, { offline: options.offline })]);
    // pip 25.2 joins wheel record paths with '..', which is incompatible with
    // Windows extended-path prefixes. Build in a short private temporary root;
    // Node's long-path-capable copy then relocates it to the selected install dir.
    plainTree(os.tmpdir());
    const buildRoot = fs.mkdtempSync(path.join(os.tmpdir(), "mcp-"));
    if (buildRoot.length > 70) throw new Error("The Windows TEMP path is too long for pinned wheel installation. Choose a shorter TEMP directory before setup.");
    try {
      unpack(pythonZip, buildRoot);
      stageWindowsCrt(buildRoot, windowsCrt);
      unpack(pipWheel, path.join(buildRoot, "Lib/site-packages"));
      fs.writeFileSync(path.join(buildRoot, "python311._pth"), "python311.zip\n.\nLib/site-packages\nimport site\n");
      const builder = path.join(buildRoot, "python.exe");
      run(builder, ["-I", "-B", "-c", "import sys; assert sys.version_info[:3] == (3,11,7)"]);
      console.log(`[3/5] Installing shared dependencies, PyAEDT and PyTorch (${torchBuild.id})...`);
      const pipLock = path.join(buildRoot, "metaclaw-install-requirements.lock");
      fs.writeFileSync(pipLock, renderTorchPipRequirements(fs.readFileSync(lock, "utf8"), torchBuild));
      run(builder, ["-I", "-B", "-m", "pip", "--isolated", "install", "--index-url", "https://pypi.org/simple", "--disable-pip-version-check", "--no-compile", "--no-warn-script-location", "--require-hashes", "--only-binary=:all:", "--cache-dir", path.join(cache, "pip"), "-r", pipLock], 1_800_000, true);
      fs.unlinkSync(pipLock);
      run(builder, ["-I", "-B", "-m", "pip", "--isolated", "check"]);
      // pip is setup tooling, not an extra unrecorded package in the runtime.
      run(builder, ["-I", "-B", "-m", "pip", "--isolated", "uninstall", "--yes", "pip"]);
      // Generated console scripts contain the temporary interpreter path;
      // MetaClaw uses its private interpreter and '-m' entrypoints exclusively.
      const scripts = path.join(buildRoot, "Scripts");
      if (fs.existsSync(scripts)) { plainTree(scripts); fs.rmSync(scripts, { recursive: true }); }
      fs.writeFileSync(path.join(buildRoot, "python311._pth"), PRIVATE_PYTHON_PATH);
      fs.cpSync(buildRoot, envRoot, { recursive: true, errorOnExist: true, force: false });
    } finally {
      if (path.dirname(buildRoot) === path.resolve(os.tmpdir()) && path.basename(buildRoot).startsWith("mcp-")) {
        plainTree(buildRoot); fs.rmSync(buildRoot, { recursive: true });
      }
    }
    }
    const python = path.join(envRoot, "python.exe");
    console.log("[4/5] Checking the installed application and dependencies...");
    const release = loads(fs.readFileSync(path.join(stage, "python/simulation/runtime-release.yaml"), "utf8")) as { version: string; featureRequirements: Record<string, string[]> };
    await verifyInstalledPython(python, release, Boolean(windowsCrt));
    run(path.join(stage, "node/node.exe"), [path.join(stage, "application/app.cjs"), "--help"]);
    const metadata = buildInstallationVersionMetadata("dev-source", {
      source: "embedded", verified: true, schema: PYTHON_ASSET_MANIFEST.schema,
      aggregateSha256: PYTHON_ASSET_MANIFEST.aggregateSha256,
      policySha256: PYTHON_ASSET_MANIFEST.policySha256, fileCount: PYTHON_ASSET_MANIFEST.fileCount,
    });
    Object.assign(metadata, { distribution: "online-exe", releaseVersion: release.version, managedPython: {
      version: "3.11.7", dependencyLockSha256: lockHash, verified: true,
      relativeExecutable: path.relative(stage, python).replaceAll("\\", "/"),
      provisioning: previousPython ? "reused" : "downloaded",
      ...(reuse ? { dependencySourceInstallation: reuse.sourceInstallation } : {}),
      torchBuild: torchBuild.id,
    }, onlineDownloads: pins, installationNetworkPolicy: options.offline ? "offline" : "online" });
    if (privateWorkbench) Object.assign(metadata, { privateWorkbench });
    if (suite) Object.assign(metadata, { suite: suiteInstallationMetadata(suite) });
    if (managedGeometry) Object.assign(metadata, { managedGeometry });
    fs.writeFileSync(path.join(stage, "version.yaml"), dumps(metadata));
    fs.mkdirSync(path.join(stage, ".metaclaw"), { recursive: true });
    const finalPython = path.join(directory, path.relative(stage, python));
    const config = [
      `METACLAW_PYTHON=${finalPython.replaceAll("\\", "/")}`,
      `METACLAW_INSTALL_DIR=${directory.replaceAll("\\", "/")}`,
      "METACLAW_CONDA_ENV=", "METACLAW_CONFIGURATOR_ORIGINS=https://metahz.ai",
      "METACLAW_CONFIGURATOR_AUTO_PAIR_ORIGINS=https://metahz.ai",
    ];
    // Keep pre-existing user data in its original directory during promotion.
    // Preparation above has not modified it or terminated any runtime.
    let existing = "";
    const envFile = path.join(directory, ".env");
    if (fs.existsSync(envFile)) {
      if (fs.lstatSync(envFile).isSymbolicLink()) throw new Error("Linked configuration file");
      existing = fs.readFileSync(envFile, "utf8");
    }
    fs.writeFileSync(path.join(stage, ".env"), mergeEnvLines(existing, config));
    const hfss = detectHfss();
    console.log("[4/5] Preparing dependency records without scanning package contents...");
    const sharedDescriptor = prepareUnifiedPython(stage, python, hfss.found && hfss.exactRuntime ? hfss.path : undefined, lock, "wheel-records");
    Object.assign(metadata, { managedHfss: {
      pythonVersion: "3.11.7", pyaedtVersion: "1.0.1", sharedPython: true,
      relativeProfile: path.relative(stage, sharedDescriptor.profile_root).replaceAll("\\", "/"),
      profileManifestSha256: sharedDescriptor.profile_manifest_sha256,
      registration: ".metaclaw/hfss/runtime-registration.yaml", verified: false, verification: "wheel-records", nativeReady: false,
    } });
    fs.writeFileSync(path.join(stage, "version.yaml"), dumps(metadata));
    console.log("[5/5] Installing launchers...");
    // Bind the generated uninstaller to the final target, not its staging path.
    if (!createWindowsUninstallerExe(directory, path.join(stage, "metaclaw-uninstall.exe"))) throw new Error("Could not build the uninstaller");
    const backup = promoteInstallation(stage, directory);
    sharedDescriptor.profile_root = path.join(directory, path.relative(stage, sharedDescriptor.profile_root));
    registerManagedHfss(directory, sharedDescriptor);
    if (!options.noRegister) registerWindowsInstallation(directory, metadata.version);
    if (!options.noDesktopShortcut && !createDesktopShortcut(directory, path.join(directory, "metaclaw.exe"))) {
      throw new Error(`MetaClaw was installed, but its Desktop shortcut could not be created. Run ${path.join(directory, "metaclaw.exe")} directly or retry setup after restoring access to the user Desktop folder.`);
    }
    console.log(`Installed MetaClaw: ${directory}\nRun metaclaw.exe to start. PyAEDT, WiTwin, Torch and Torchvision are included in the shared Python environment. Ansys itself is installed separately.`);
    if (backup) console.log(`Previous application retained for recovery: ${backup}`);
  } catch (error) {
    console.error(`Installation did not complete. Diagnostic staging directory: ${stage}`);
    throw error;
  }
}

installOnline(process.argv.slice(2)).catch((error: unknown) => {
  console.error(error instanceof Error ? error.message : String(error));
  process.exitCode = error instanceof GeometrySetupError ? 3 : 1;
});
