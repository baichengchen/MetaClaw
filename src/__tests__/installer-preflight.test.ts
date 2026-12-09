import { afterEach, describe, expect, it } from "vitest";
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import vm from "node:vm";
import { transformSync } from "esbuild";
import { dumps } from "../utils/yaml-codec.mjs";
import { PRIVATE_PYTHON_PATH, selectReusablePython } from "../installer/online/reuse.js";
import { runtimePins } from "../installer/online/installer-data.js";
import { WINDOWS_CRT_FILES } from "../installer/online/windows-crt.js";

// INST-1 (release plan revision 2, section 4): the online installer's three early refusals. The pre-flight
// block lives in install.ts (no new bundle source input), so it is cut out of the source between its markers,
// type-stripped and run with injected paths and probes. No real process, download or installation is used.
const installer = fs.readFileSync(new URL("../installer/online/install.ts", import.meta.url), "utf8");
const BEGIN = "// INST-1 pre-flight: begin", END = "// INST-1 pre-flight: end";

interface Volume { id: string; label: string; freeBytes: number }
interface Probes {
  exists(file: string): boolean; openForWrite(file: string): void; directories(folder: string): string[];
  volume(folder: string): Volume; tmpdir(): string; systemRoot(): string;
}
interface Target { directory: string; cache: string; torchBuild: string; bundledCrt?: boolean; pipWillRun: () => boolean }
interface Preflight {
  setupPreflight(target: Target, probes?: Probes): void; setupPreflightProbes(): Probes;
  setupPipWillRun(directory: string, cache: string, torchBuildId: string, options: { offline: boolean; reuseDependenciesFrom?: string }): boolean;
}

// The block's free names that come from install.ts's imports (PYTHON_ASSET_MANIFEST, selectReusablePython,
// pins) are supplied by the caller; the reuse decision tests pass the real selection of reuse.ts.
function loadPreflight(imports: Record<string, unknown> = {}): Preflight {
  const start = installer.indexOf(BEGIN), end = installer.indexOf(END);
  if (start < 0 || end < start || installer.split(BEGIN).length !== 2) throw new Error("INST-1 pre-flight boundary changed; review the test binding");
  const { code } = transformSync(installer.slice(start, end), { loader: "ts", format: "cjs" });
  return vm.runInNewContext(`${code}\n;({ setupPreflight, setupPreflightProbes, setupPipWillRun })`, { fs, os, path, process, WINDOWS_CRT_FILES, ...imports }) as Preflight;
}
const { setupPreflight, setupPreflightProbes } = loadPreflight();

const RUNNING = "MetaClaw is running from %DIR%. Quit it from the MetaClaw tray icon, wait a few seconds, then run this installer again. Nothing was changed.";
const VCRT = "MetaClaw needs the Microsoft Visual C++ 2015-2022 Redistributable (x64). Install it from https://aka.ms/vs/17/release/vc_redist.x64.exe and run this installer again. Nothing was changed.";
const GiB = 1024 ** 3;
// The measured shares (PY-5 b) the installer source must carry; sums below are recomputed from them. unpack is
// pip's TEMP unpack folder while pip runs (repair of review finding 3: the sum of PY-5's 130 download sizes).
const CUDA = { environment: 5_652_835_638, peak: 5_687_095_344, cache: 3_222_985_972, unpack: 3_211_079_600 };
const CPU = { environment: 1_537_751_740, peak: 1_572_011_350, cache: 464_237_568, unpack: 451_979_600 };

const roots: string[] = [];
afterEach(() => { for (const root of roots.splice(0)) fs.rmSync(root, { recursive: true, force: true }); });
function layout(): { parent: string; directory: string; cache: string; files: string[] } {
  const parent = fs.mkdtempSync(path.join(os.tmpdir(), "inst1-preflight-"));
  roots.push(parent);
  const directory = path.join(parent, "MetaClaw"), cache = path.join(parent, "MetaClawDownloads");
  const files = [path.join(directory, "metaclaw-suite", "bin", "metaclaw-studio-runtime.exe"), path.join(directory, "metaclaw.exe"),
    path.join(directory, "python-runtime", "0123456789abcdef", "python.exe")];
  for (const file of files) { fs.mkdirSync(path.dirname(file), { recursive: true }); fs.writeFileSync(file, "MZ fixture"); }
  return { parent, directory, cache, files };
}
function tree(root: string): string[] {
  return fs.readdirSync(root, { recursive: true, withFileTypes: true })
    .map((entry) => `${path.relative(root, path.join(entry.parentPath, entry.name))}:${entry.isDirectory() ? "d" : fs.statSync(path.join(entry.parentPath, entry.name)).size}`).sort();
}
function errno(code: string): Error { return Object.assign(new Error(`${code}: resource busy or locked, open`), { code }); }
// Injected probes over a real fixture tree: file presence and listing are real; open, volumes, TEMP and the
// Windows folder are injected. All three conditions are satisfied unless a test overrides one.
function probes(overrides: Partial<Probes> = {}, opened: string[] = []): Probes {
  return {
    exists: (file) => fs.existsSync(file) || WINDOWS_CRT_FILES.some(name =>
      file === path.join("W:\\Windows", "System32", name)),
    openForWrite: (file) => { opened.push(file); },
    directories: (folder) => fs.existsSync(folder) ? fs.readdirSync(folder, { withFileTypes: true }).filter((e) => e.isDirectory()).map((e) => e.name) : [],
    volume: () => ({ id: "one", label: "C:", freeBytes: 100 * GiB }),
    tmpdir: () => "T:\\Temp",
    systemRoot: () => "W:\\Windows",
    ...overrides,
  };
}

describe("online installer pre-flight (INST-1, no install)", () => {
  it("refuses with sentence a when an image below the target is held open, and creates nothing", () => {
    for (const code of ["EBUSY", "EPERM", "EACCES"]) {
      const fixture = layout(), before = tree(fixture.parent);
      const held = fixture.files[2];
      const check = () => setupPreflight({ directory: fixture.directory, cache: fixture.cache, torchBuild: "cu128", pipWillRun: () => true },
        probes({ openForWrite: (file) => { if (file === held) throw errno(code); } }));
      expect(check).toThrow(RUNNING.replace("%DIR%", fixture.directory));
      expect(check).toThrow(/ Nothing was changed\.$/);
      expect(tree(fixture.parent)).toEqual(before);
      expect(fs.readdirSync(fixture.parent).filter((name) => name.startsWith(".metaclaw-online-"))).toEqual([]);
    }
  });

  it("probes the runtime, the launcher and every managed interpreter, and ignores other open errors", () => {
    const fixture = layout(), opened: string[] = [];
    fs.mkdirSync(path.join(fixture.directory, "python-runtime", "fedcba9876543210"));
    fs.writeFileSync(path.join(fixture.directory, "python-runtime", "fedcba9876543210", "python.exe"), "MZ second");
    setupPreflight({ directory: fixture.directory, cache: fixture.cache, torchBuild: "cpu", pipWillRun: () => true }, probes({}, opened));
    expect(opened.sort()).toEqual([...fixture.files, path.join(fixture.directory, "python-runtime", "fedcba9876543210", "python.exe")].sort());
    expect(() => setupPreflight({ directory: fixture.directory, cache: fixture.cache, torchBuild: "cpu", pipWillRun: () => true },
      probes({ openForWrite: () => { throw errno("ENOENT"); } }))).not.toThrow();
    const fresh = path.join(fixture.parent, "NotInstalled"), none: string[] = [];
    setupPreflight({ directory: fresh, cache: fixture.cache, torchBuild: "cpu", pipWillRun: () => true }, probes({}, none));
    expect(none).toEqual([]);
  });

  it("refuses with sentence b and both numbers when free space is below the measured need; shares on one volume add up", () => {
    const fixture = layout(), before = tree(fixture.parent);
    const need = CUDA.environment + CUDA.peak + CUDA.cache + GiB;
    expect(need).toBe(15_636_658_778);
    const check = (freeBytes: number) => () => setupPreflight({ directory: fixture.directory, cache: fixture.cache, torchBuild: "cu128", pipWillRun: () => true },
      probes({ volume: () => ({ id: "one", label: "C:", freeBytes }) }));
    expect(check(10_000_000_000)).toThrow("Setup needs about 15.7 GB free on C: and only 10 GB is free. Free some space and run this installer again. Nothing was changed.");
    expect(check(need - 1)).toThrow("Setup needs about 15.7 GB free on C: and only 15.6 GB is free.");
    expect(check(need)).not.toThrow();
    // Each share alone fits on one volume, but not all three together.
    expect(check(CUDA.peak + GiB)).toThrow(/^Setup needs about 15\.7 GB free on C: and only 6\.7 GB is free\./);
    expect(tree(fixture.parent)).toEqual(before);
  });

  it("checks each volume against its own shares, CUDA builds with the cu128 figures and CPU with the CPU figures", () => {
    const fixture = layout();
    const free: Record<string, number> = {};
    const volume = (folder: string): Volume => {
      const id = folder === path.dirname(fixture.directory) ? "install" : folder === "T:\\Temp" ? "temp" : "cache";
      return { id, label: { install: "D:", temp: "T:", cache: "E:" }[id] as string, freeBytes: free[id] };
    };
    const run = (torchBuild: string) => () => setupPreflight({ directory: fixture.directory, cache: fixture.cache, torchBuild, pipWillRun: () => true }, probes({ volume }));
    // TEMP alone holds the peak environment and pip's unpack folder while pip runs (review finding 3).
    Object.assign(free, { install: CUDA.environment + GiB, temp: CUDA.peak + CUDA.unpack + GiB, cache: CUDA.cache + GiB });
    expect(run("cu128")()).toBeUndefined();
    expect(run("cu126")()).toBeUndefined();
    Object.assign(free, { cache: CUDA.cache + GiB - 1 });
    expect(run("cu130")).toThrow("Setup needs about 4.3 GB free on E: and only 4.2 GB is free.");
    Object.assign(free, { cache: CUDA.cache + GiB, install: CUDA.environment + GiB - 1 });
    expect(run("cu128")).toThrow("Setup needs about 6.8 GB free on D: and only 6.7 GB is free.");
    Object.assign(free, { install: CUDA.environment + GiB, temp: CUDA.peak + CUDA.unpack + GiB - 1 });
    expect(run("cu128")).toThrow("Setup needs about 10 GB free on T: and only 9.9 GB is free.");
    // The reviewer's case: TEMP on its own drive with room for the environment only, or with 7.0 GB.
    Object.assign(free, { temp: CUDA.peak + GiB });
    expect(run("cu128")).toThrow("Setup needs about 10 GB free on T: and only 6.7 GB is free.");
    Object.assign(free, { temp: 7_000_000_000 });
    expect(run("cu128")).toThrow("Setup needs about 10 GB free on T: and only 7 GB is free.");
    Object.assign(free, { install: CPU.environment + GiB, temp: CPU.peak + CPU.unpack + GiB, cache: CPU.cache + GiB });
    expect(run("cpu")()).toBeUndefined();
    Object.assign(free, { temp: CPU.peak + CPU.unpack + GiB - 1 });
    expect(run("cpu")).toThrow("Setup needs about 3.1 GB free on T: and only 3 GB is free.");
    Object.assign(free, { temp: CPU.peak + GiB });
    expect(run("cpu")).toThrow(/^Setup needs about 3\.1 GB free on T: /);
  });

  it("takes the larger of the two moments on each volume: pip running and the copy of the environment", () => {
    const fixture = layout();
    const free: Record<string, number> = {};
    const shared = (folder: string): Volume => {
      const id = folder === path.dirname(fixture.directory) ? "install" : "work";
      return { id, label: id === "install" ? "D:" : "T:", freeBytes: free[id] };
    };
    const run = (torchBuild: string) => () => setupPreflight({ directory: fixture.directory, cache: fixture.cache, torchBuild, pipWillRun: () => true }, probes({ volume: shared }));
    // TEMP and the cache share a drive: while pip runs it holds the environment, the unpack folder and the wheels.
    const pipMoment = CUDA.peak + CUDA.unpack + CUDA.cache + GiB;
    expect(pipMoment).toBe(13_194_902_740);
    Object.assign(free, { install: CUDA.environment + GiB, work: pipMoment });
    expect(run("cu128")()).toBeUndefined();
    Object.assign(free, { work: pipMoment - 1 });
    expect(run("cu128")).toThrow("Setup needs about 13.2 GB free on T: and only 13.1 GB is free.");
    // One drive for everything: the copy moment is the larger one, so the need stays environment + peak + cache.
    const oneVolume = (freeBytes: number) => () => setupPreflight({ directory: fixture.directory, cache: fixture.cache, torchBuild: "cu128", pipWillRun: () => true },
      probes({ volume: () => ({ id: "one", label: "C:", freeBytes }) }));
    expect(CUDA.environment + CUDA.peak + CUDA.cache).toBeGreaterThan(CUDA.peak + CUDA.unpack + CUDA.cache);
    expect(oneVolume(15_636_658_778)()).toBeUndefined();
    expect(oneVolume(15_636_658_777)).toThrow("Setup needs about 15.7 GB free on C: and only 15.6 GB is free.");
  });

  it("skips the free-space check for a reuse installation", () => {
    const fixture = layout();
    let volumes = 0;
    expect(setupPreflight({ directory: fixture.directory, cache: fixture.cache, torchBuild: "cu128", pipWillRun: () => false },
      probes({ volume: () => { volumes += 1; return { id: "one", label: "C:", freeBytes: 0 }; } }))).toBeUndefined();
    expect(volumes).toBe(0);
  });

  it("refuses with sentence c when the Visual C++ runtime is missing, and creates nothing", () => {
    const fixture = layout(), before = tree(fixture.parent);
    expect(() => setupPreflight({ directory: fixture.directory, cache: fixture.cache, torchBuild: "cpu", pipWillRun: () => false },
      probes({ systemRoot: () => "X:\\NoWindows" }))).toThrow(VCRT);
    expect(tree(fixture.parent)).toEqual(before);
  });

  it("returns with all three satisfied and leaves the fixture unchanged", () => {
    const fixture = layout(), before = tree(fixture.parent);
    expect(setupPreflight({ directory: fixture.directory, cache: fixture.cache, torchBuild: "cu128", pipWillRun: () => true }, probes())).toBeUndefined();
    expect(tree(fixture.parent)).toEqual(before);
  });

  it("admits the packaged private CRT on a machine without a global redistributable", () => {
    const fixture = layout();
    setupPreflight({ directory: fixture.directory, cache: fixture.cache, torchBuild: "cpu", bundledCrt: true,
      pipWillRun: () => false }, probes({ systemRoot: () => "X:\\NoWindows" }));
  });

  it.each(WINDOWS_CRT_FILES)("recognizes a missing %s when the installer uses the system CRT", missing => {
    const fixture = layout(), available = probes();
    expect(() => setupPreflight({ directory: fixture.directory, cache: fixture.cache, torchBuild: "cpu",
      pipWillRun: () => false }, probes({ exists: file => !file.endsWith(missing) && available.exists(file) }))).toThrow(VCRT);
  });

  it("reads real volumes without creating anything (the default probes)", () => {
    const fixture = layout(), before = tree(fixture.parent);
    const real = setupPreflightProbes();
    const missing = path.join(fixture.parent, "absent", "deeper");
    const volume = real.volume(missing);
    expect(volume.freeBytes).toBeGreaterThan(0);
    expect(volume.id).toBe(real.volume(fixture.parent).id);
    expect(volume.label).toBe(path.parse(fixture.parent).root.replace(/[\\/]+$/, ""));
    expect(real.directories(path.join(fixture.directory, "python-runtime"))).toEqual(["0123456789abcdef"]);
    expect(real.directories(missing)).toEqual([]);
    real.openForWrite(fixture.files[1]);
    expect(fs.readFileSync(fixture.files[1], "utf8")).toBe("MZ fixture");
    expect(fs.existsSync(missing)).toBe(false);
    expect(tree(fixture.parent)).toEqual(before);
  });

  it("carries the measured shares and runs before the first download and the staging folder", () => {
    for (const bytes of [...Object.values(CUDA), ...Object.values(CPU)]) {
      expect(installer.replaceAll("_", "")).toContain(String(bytes));
    }
    expect(installer).toMatch(/SETUP_ENVIRONMENT_BYTES = .*measured .*2026-11-14T00:53:10\.322Z \(cu128\), PY-5/);
    expect(installer).toMatch(/SETUP_BUILD_PEAK_BYTES = .*measured .*2026-11-14T00:53:01\.124Z \(cu128\), PY-5/);
    expect(installer).toMatch(/SETUP_WHEEL_CACHE_BYTES = .*measured .*2026-11-14T00:53:12\.929Z \(cu128\), PY-5/);
    expect(installer).toMatch(/SETUP_PIP_UNPACK_BYTES = .*measured .*2026-11-14T00:53:01\.120Z \(cu128\), PY-5/);
    // Each sentence is written whole in the source, so the bundle carries it (PY-4 checks the bundle).
    expect(installer).toContain(VCRT);
    expect(installer).toContain("Quit it from the MetaClaw tray icon, wait a few seconds, then run this installer again. Nothing was changed.`");
    expect(installer).toContain("GB is free. Free some space and run this installer again. Nothing was changed.`");
    expect(installer.match(/refuse\(/g)?.length).toBe(3);
    const body = installer.slice(installer.indexOf("export async function installOnline("));
    const call = body.indexOf("setupPreflight({ directory, cache, torchBuild: torchBuild.id,");
    expect(body.split("setupPreflight(").length - 1).toBe(1);
    expect(call).toBeGreaterThan(body.indexOf("parseInstallOptions(args)"));
    expect(call).toBeGreaterThan(body.indexOf("assertManagedInstallationTarget(directory)"));
    expect(call).toBeGreaterThan(body.indexOf("const torchBuild = selectTorchBuild("));
    for (const later of ["fs.mkdirSync(parent, { recursive: true })", 'fs.mkdtempSync(path.join(parent, ".metaclaw-online-"))',
      "stageBundledSuiteDelivery(", "await download(", "extractFromEmbedded(stage"]) {
      expect(body.indexOf(later)).toBeGreaterThan(call);
    }
    // The reuse answer comes from the installer's own selection, with the same arguments as the existing call;
    // the decision itself is exercised below (setupPipWillRun).
    expect(installer).toContain("selectReusablePython(directory, lockRecord.sha256, pins, { offline: options.offline, source: options.reuseDependenciesFrom, cache })");
    expect(body).toContain("pipWillRun: () => setupPipWillRun(directory, cache, torchBuild.id, options) });");
    expect(body).toContain("const reuse = selectReusablePython(directory, lockHash, pins,\n      { offline: options.offline, source: options.reuseDependenciesFrom, cache });");
  });
});

// Review finding 2: the decision that turns check b on or off, run as written in install.ts with the real
// selection of reuse.ts over fixture installations. Lock digests are fixture values, not real lock hashes.
describe("online installer pre-flight: will the pip branch run (INST-1 b)", () => {
  const CPU_LOCK = "a".repeat(64), CU128_LOCK = "c".repeat(64);
  const manifest = { files: [
    { path: "simulation/locks/requirements-win-py311.lock", sha256: CPU_LOCK },
    { path: "simulation/locks/requirements-win-py311-cu128.lock", sha256: CU128_LOCK },
  ] };
  function decision(files = manifest.files) {
    const calls: unknown[][] = [];
    const counted = (...args: Parameters<typeof selectReusablePython>) => { calls.push(args); return selectReusablePython(...args); };
    const { setupPipWillRun } = loadPreflight({ PYTHON_ASSET_MANIFEST: { files }, selectReusablePython: counted, pins: runtimePins });
    return { setupPipWillRun, calls };
  }
  function temporary(): string {
    const root = fs.mkdtempSync(path.join(os.tmpdir(), "inst1-reuse-"));
    roots.push(root);
    return root;
  }
  // An installation as install.ts writes it: version.yaml with the managed Python record and the private interpreter.
  function installation(lockHash: string): string {
    const root = path.join(temporary(), "MetaClaw");
    const env = path.join(root, "python-runtime", lockHash.slice(0, 16));
    fs.mkdirSync(env, { recursive: true });
    fs.writeFileSync(path.join(env, "python.exe"), "MZ fixture interpreter");
    fs.writeFileSync(path.join(env, "python311._pth"), PRIVATE_PYTHON_PATH);
    fs.writeFileSync(path.join(root, "version.yaml"), dumps({ schema: "metaclaw.installation.v2", distribution: "online-exe",
      managedPython: { version: "3.11.7", dependencyLockSha256: lockHash, verified: true,
        relativeExecutable: `python-runtime/${lockHash.slice(0, 16)}/python.exe`, provisioning: "downloaded", torchBuild: "cu128" },
      onlineDownloads: runtimePins }));
    return root;
  }
  const online = { offline: false };

  it("runs pip for a fresh target, with the selection called as at [3/5] on the selected lock's digest", () => {
    const { setupPipWillRun, calls } = decision();
    const directory = path.join(temporary(), "MetaClaw"), cache = path.join(temporary(), "MetaClawDownloads");
    expect(setupPipWillRun(directory, cache, "cu128", online)).toBe(true);
    expect(calls).toEqual([[directory, CU128_LOCK, runtimePins, { offline: false, source: undefined, cache }]]);
    expect(setupPipWillRun(directory, cache, "cpu", online)).toBe(true);
    expect(calls[1][1]).toBe(CPU_LOCK);
    expect(fs.existsSync(directory)).toBe(false);
  });

  it("skips pip when the target's environment matches the selected lock, and runs it when the lock differs", () => {
    const { setupPipWillRun } = decision();
    const directory = installation(CU128_LOCK), cache = path.join(temporary(), "cache");
    expect(setupPipWillRun(directory, cache, "cu128", online)).toBe(false);
    expect(setupPipWillRun(directory, cache, "cpu", online)).toBe(true);
    expect(setupPipWillRun(installation(CPU_LOCK), cache, "cu128", online)).toBe(true);
  });

  it("runs pip when the installed record does not match (pins, unverified, other interpreter path)", () => {
    const { setupPipWillRun } = decision();
    const cache = path.join(temporary(), "cache");
    const pinned = installation(CU128_LOCK);
    const record = fs.readFileSync(path.join(pinned, "version.yaml"), "utf8");
    fs.writeFileSync(path.join(pinned, "version.yaml"), record.replace("verified: true", "verified: false"));
    expect(setupPipWillRun(pinned, cache, "cu128", online)).toBe(true);
    const moved = installation(CU128_LOCK);
    fs.rmSync(path.join(moved, "python-runtime", CU128_LOCK.slice(0, 16), "python.exe"));
    expect(setupPipWillRun(moved, cache, "cu128", online)).toBe(true);
  });

  it("never runs pip offline and does not consult the selection", () => {
    const { setupPipWillRun, calls } = decision();
    const fresh = path.join(temporary(), "MetaClaw"), cache = path.join(temporary(), "cache");
    expect(setupPipWillRun(fresh, cache, "cu128", { offline: true })).toBe(false);
    expect(setupPipWillRun(installation(CU128_LOCK), cache, "cu128", { offline: true })).toBe(false);
    expect(calls).toEqual([]);
  });

  it("with an explicit source: a matching source skips pip; a non-matching one skips b and leaves the refusal to [3/5]", () => {
    const { setupPipWillRun, calls } = decision();
    const destination = path.join(temporary(), "MetaClaw"), cache = path.join(temporary(), "cache");
    const source = installation(CU128_LOCK);
    expect(setupPipWillRun(destination, cache, "cu128", { offline: false, reuseDependenciesFrom: source })).toBe(false);
    expect(calls[0]).toEqual([destination, CU128_LOCK, runtimePins, { offline: false, source, cache }]);
    const other = installation(CPU_LOCK);
    expect(() => selectReusablePython(destination, CU128_LOCK, runtimePins, { offline: false, source: other, cache }))
      .toThrow("Explicit dependency source does not match");
    expect(setupPipWillRun(destination, cache, "cu128", { offline: false, reuseDependenciesFrom: other })).toBe(false);
    expect(fs.existsSync(destination)).toBe(false);
  });

  it("runs pip when the embedded manifest has no record of the selected lock, without consulting the selection", () => {
    const { setupPipWillRun, calls } = decision(manifest.files.filter((file) => !file.path.endsWith("-cu128.lock")));
    expect(setupPipWillRun(installation(CU128_LOCK), path.join(temporary(), "cache"), "cu128", online)).toBe(true);
    expect(calls).toEqual([]);
  });

  it("drives check b: a matching reuse installation passes with no free space, a fresh target is checked", () => {
    const { setupPipWillRun } = decision();
    const cache = path.join(temporary(), "cache"), reused = installation(CU128_LOCK), fresh = path.join(temporary(), "MetaClaw");
    const full = probes({ volume: () => ({ id: "one", label: "C:", freeBytes: 0 }) });
    const target = (directory: string) => ({ directory, cache, torchBuild: "cu128", pipWillRun: () => setupPipWillRun(directory, cache, "cu128", online) });
    expect(setupPreflight(target(reused), full)).toBeUndefined();
    expect(() => setupPreflight(target(fresh), full)).toThrow("Setup needs about 15.7 GB free on C: and only 0 GB is free.");
  });
});
