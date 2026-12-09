import { afterEach, describe, expect, it, vi } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { createHash } from "node:crypto";
import { download } from "../installer/online/download.js";
import { promoteInstallation } from "../installer/online/promote.js";
import { copyPrivatePython, PRIVATE_PYTHON_PATH, reusablePython, selectReusablePython, validateReusePaths } from "../installer/online/reuse.js";
import { parseInstallOptions } from "../installer/online/options.js";

const parent = path.resolve("tmp/online-installer-tests");
fs.mkdirSync(parent, { recursive: true });
const owned: string[] = [];
function temporary(): string { const p = fs.mkdtempSync(path.join(parent, "test-")); owned.push(p); return p; }
afterEach(() => {
  vi.unstubAllGlobals(); vi.restoreAllMocks();
  for (const p of owned.splice(0)) {
    if (path.dirname(path.resolve(p)) !== parent) throw Error("Unsafe test cleanup");
    fs.rmSync(p, { recursive: true, force: true });
  }
});
const bytes = Buffer.from("verified public runtime download");
const digest = createHash("sha256").update(bytes).digest("hex");
const pin = { url: "https://nodejs.org/test-runtime", sha256: digest, maxBytes: 1000 };

describe("online installer downloads", () => {
  it("verifies new downloads and reuses only a hash-verified cache", async () => {
    const fetcher = vi.fn().mockResolvedValue(new Response(bytes)); vi.stubGlobal("fetch", fetcher);
    const p = temporary(); const file = await download(pin, p);
    expect(fs.readFileSync(file)).toEqual(bytes);
    expect(await download(pin, p)).toBe(file); expect(fetcher).toHaveBeenCalledTimes(1);
    expect(fetcher.mock.calls[0][1].redirect).toBe("error");
  });
  it("rejects tampered cache without executing or overwriting it", async () => {
    const p = temporary(); fs.writeFileSync(path.join(p, digest), "corrupt");
    await expect(download(pin, p)).rejects.toThrow("integrity");
    expect(fs.readFileSync(path.join(p, digest), "utf8")).toBe("corrupt");
  });
  it("rejects hash mismatch and removes the partial download", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response("corrupt")));
    const p = temporary(); await expect(download(pin, p)).rejects.toThrow("SHA-256");
    expect(fs.readdirSync(p)).toEqual([]);
  });
  it("enforces the streamed size limit even without Content-Length", async () => {
    vi.stubGlobal("fetch", vi.fn().mockResolvedValue(new Response(bytes)));
    const p = temporary(); await expect(download({ ...pin, maxBytes: 2 }, p)).rejects.toThrow("size bound");
    expect(fs.readdirSync(p)).toEqual([]);
  });
  it("rejects non-HTTPS URLs before contacting the network", async () => {
    const fetcher = vi.fn(); vi.stubGlobal("fetch", fetcher);
    await expect(download({ ...pin, url: "http://example.org/runtime" }, temporary())).rejects.toThrow("pin");
    expect(fetcher).not.toHaveBeenCalled();
  });
  it("uses an existing pinned cache offline without a network request", async () => {
    const fetcher = vi.fn(); vi.stubGlobal("fetch", fetcher);
    const root = temporary(); const cached = path.join(root, digest); fs.writeFileSync(cached, bytes);
    expect(await download(pin, root, { offline: true })).toBe(cached);
    expect(fetcher).not.toHaveBeenCalled();
    expect(fs.readdirSync(root)).toEqual([digest]);
  });
  it("rejects offline cache miss without creating a directory, partial file or network request", async () => {
    const fetcher = vi.fn(); vi.stubGlobal("fetch", fetcher);
    const root = path.join(temporary(), "missing-cache");
    await expect(download(pin, root, { offline: true })).rejects.toThrow("Offline installation requires");
    expect(fetcher).not.toHaveBeenCalled(); expect(fs.existsSync(root)).toBe(false);
  });
  it("rejects a corrupt offline cache and never repairs it from the network", async () => {
    const fetcher = vi.fn(); vi.stubGlobal("fetch", fetcher);
    const root = temporary(); fs.writeFileSync(path.join(root, digest), "not the pinned bytes");
    await expect(download(pin, root, { offline: true })).rejects.toThrow("integrity");
    expect(fetcher).not.toHaveBeenCalled();
    expect(fs.readFileSync(path.join(root, digest), "utf8")).toBe("not the pinned bytes");
  });
  it("does not treat a malformed offline policy as permission to download", async () => {
    const fetcher = vi.fn(); vi.stubGlobal("fetch", fetcher);
    await expect(download(pin, temporary(), { offline: "false" as unknown as boolean })).rejects.toThrow("policy");
    expect(fetcher).not.toHaveBeenCalled();
  });
});

describe("online installer option contract", () => {
  it("defaults to ordinary online setup and admits explicit offline external reuse", () => {
    expect(parseInstallOptions([])).toEqual({ offline: false, silent: false, noRegister: false, noDesktopShortcut: false });
    expect(parseInstallOptions(["--offline", "--reuse-dependencies-from", "C:/qualified", "--dir", "D:/fresh",
      "--cache", "C:/cache", "--torch", "cu128", "--silent", "--no-register", "--no-desktop-shortcut"]))
      .toEqual({ offline: true, reuseDependenciesFrom: "C:/qualified", directory: "D:/fresh", cache: "C:/cache",
        torch: "cu128", silent: true, noRegister: true, noDesktopShortcut: true });
  });
  it.each([["--offline", "false"], ["--offline", "--offline"], ["--reuse-dependencies-from"],
    ["--reuse-dependencies-from", "--offline"], ["--reuse-dependencies-from", "bad\npath"],
    ["--dir", "first", "--dir", "second"], ["--skip-validation"]].map(args => ({ args })))("rejects malformed installer arguments $args", ({ args }) => {
      expect(() => parseInstallOptions(args)).toThrow();
    });
  it("places both production offline gates before their network fallback", () => {
    const bootstrap = fs.readFileSync(new URL("../installer/online/Bootstrap.cs", import.meta.url), "utf8");
    expect(bootstrap).toContain('if (offline) throw new IOException("Offline installation requires pinned Node.js');
    expect(bootstrap.indexOf('if (offline) throw new IOException("Offline installation requires pinned Node.js'))
      .toBeLessThan(bootstrap.indexOf("WebRequest.Create(NodeUrl)"));
    expect(bootstrap).toContain('Value(args, "--reuse-dependencies-from")');
    const install = fs.readFileSync(new URL("../installer/online/install.ts", import.meta.url), "utf8");
    expect(install).toContain("const reuse = selectReusablePython(");
    expect(install).toContain('if (options.offline) throw new Error("Offline installation cannot provision Python with pip")');
    expect(install.indexOf("const reuse = selectReusablePython(")).toBeLessThan(install.indexOf("await download(pins.node"));
    expect(install).toContain('download(pins.node, cache, { offline: options.offline })');
    expect(install.indexOf('if (options.offline) throw new Error("Offline installation cannot provision Python with pip")'))
      .toBeLessThan(install.indexOf('"pip", "--isolated", "install"'));
    expect(install).toContain("copyPrivatePython(previousPython, envRoot)");
  });
});

function installation(root: string, label: string): void {
  fs.mkdirSync(root, { recursive: true }); fs.writeFileSync(path.join(root, "metaclaw.exe"), label);
  fs.writeFileSync(path.join(root, "version.json"), JSON.stringify({ schema: "metaclaw.installation.v2" }));
}
describe("online installer promotion", () => {
  it("upgrades application files while preserving user files and retaining old files for rollback", () => {
    const p = temporary(), dst = path.join(p, "runtime"), stage = path.join(p, ".metaclaw-online-prepared");
    installation(dst, "old"); installation(stage, "new");
    fs.mkdirSync(path.join(dst, ".metaclaw")); fs.writeFileSync(path.join(dst, ".metaclaw", "user.txt"), "keep");
    fs.mkdirSync(path.join(stage, ".metaclaw")); fs.writeFileSync(path.join(dst, "user-notes.txt"), "user notes");
    const settingsNames = ["provider-settings", "remote-llm-presets", "runtime-setup"];
    for (const root of [dst, stage]) fs.mkdirSync(path.join(root, ".metaclaw", "runtime"));
    for (const name of settingsNames) {
      fs.writeFileSync(path.join(dst, ".metaclaw", "runtime", `${name}.yaml`), `fixture: retained ${name}\n`);
      fs.writeFileSync(path.join(dst, ".metaclaw", "runtime", `${name}.json`), '{"fixture":"legacy original"}');
      fs.writeFileSync(path.join(stage, ".metaclaw", "runtime", `${name}.yaml`), 'fixture: staged default\n');
    }
    fs.mkdirSync(path.join(dst, "skills")); fs.mkdirSync(path.join(stage, "skills"));
    fs.writeFileSync(path.join(dst, "skills", "custom.txt"), "custom skill");
    fs.writeFileSync(path.join(dst, "skills", "packaged.txt"), "old skill");
    fs.writeFileSync(path.join(stage, "skills", "packaged.txt"), "new skill");
    const backup = promoteInstallation(stage, dst)!;
    expect(fs.readFileSync(path.join(dst, "metaclaw.exe"), "utf8")).toBe("new");
    expect(fs.readFileSync(path.join(backup, "metaclaw.exe"), "utf8")).toBe("old");
    expect(fs.readFileSync(path.join(dst, ".metaclaw", "user.txt"), "utf8")).toBe("keep");
    for (const name of settingsNames) {
      expect(fs.readFileSync(path.join(dst, ".metaclaw", "runtime", `${name}.yaml`), "utf8"))
        .toBe(`fixture: retained ${name}\n`);
      expect(fs.readFileSync(path.join(dst, ".metaclaw", "runtime", `${name}.json`), "utf8"))
        .toBe('{"fixture":"legacy original"}');
    }
    expect(fs.readFileSync(path.join(dst, "user-notes.txt"), "utf8")).toBe("user notes");
    expect(fs.readFileSync(path.join(dst, "skills", "custom.txt"), "utf8")).toBe("custom skill");
    expect(fs.readFileSync(path.join(dst, "skills", "packaged.txt"), "utf8")).toBe("new skill");
  });
  it("rolls back when final promotion fails", () => {
    const p = temporary(), dst = path.join(p, "runtime"), stage = path.join(p, ".metaclaw-online-prepared");
    installation(dst, "old"); installation(stage, "new");
    fs.writeFileSync(path.join(dst, "user.txt"), "keep");
    const rename = fs.renameSync;
    vi.spyOn(fs, "renameSync").mockImplementation((from, to) => {
      if (from === stage && to === dst) throw Error("simulated locked directory");
      return rename(from, to);
    });
    expect(() => promoteInstallation(stage, dst)).toThrow("locked directory");
    expect(fs.readFileSync(path.join(dst, "metaclaw.exe"), "utf8")).toBe("old");
    expect(fs.readFileSync(path.join(dst, "user.txt"), "utf8")).toBe("keep");
  });
  it("refuses unrelated user folders before moving anything", () => {
    const p = temporary(), dst = path.join(p, "documents"), stage = path.join(p, ".metaclaw-online-prepared");
    installation(stage, "new"); fs.mkdirSync(dst); fs.writeFileSync(path.join(dst, "notes.txt"), "keep");
    expect(() => promoteInstallation(stage, dst)).toThrow("not an installed");
    expect(fs.readFileSync(path.join(dst, "notes.txt"), "utf8")).toBe("keep");
  });
});

describe("online dependency reuse", () => {
  const lockHash = "b".repeat(64);
  const pins = { schema: "pins/1", node: pin, python: pin, pip: pin };
  function installed() {
    const root = temporary();
    const env = path.join(root, "python-runtime", lockHash.slice(0, 16));
    fs.mkdirSync(env, { recursive: true });
    fs.writeFileSync(path.join(env, "python.exe"), "unchanged private interpreter");
    fs.writeFileSync(path.join(env, "python311._pth"), PRIVATE_PYTHON_PATH);
    fs.writeFileSync(path.join(env, "dependency.pyd"), "unchanged dependency bytes");
    const metadata = { schema: "metaclaw.installation.v2", distribution: "online-exe", onlineDownloads: pins,
      managedPython: { version: "3.11.7", verified: true, dependencyLockSha256: lockHash,
        relativeExecutable: `python-runtime/${lockHash.slice(0, 16)}/python.exe` } };
    fs.writeFileSync(path.join(root, "version.json"), JSON.stringify(metadata));
    return { root, env, metadata };
  }
  it("reuses exact installed pins and dependency lock without changing the original environment", () => {
    const { root, env } = installed();
    expect(reusablePython(root, lockHash, pins)).toBe(env);
    const destination = path.join(temporary(), "prepared-runtime");
    copyPrivatePython(env, destination);
    expect(fs.readFileSync(path.join(destination, "dependency.pyd"), "utf8")).toBe("unchanged dependency bytes");
    fs.writeFileSync(path.join(destination, "dependency.pyd"), "preparation only");
    expect(fs.readFileSync(path.join(env, "dependency.pyd"), "utf8")).toBe("unchanged dependency bytes");
  });
  it("omits only unmanifested generated bytecode while preserving declared files and the original", () => {
    const { env } = installed();
    const cache = "Lib/site-packages/example/__pycache__";
    fs.mkdirSync(path.join(env, cache), { recursive: true });
    for (const name of ["declared.pyc", "generated.pyc", "unexpected.txt"]) {
      fs.writeFileSync(path.join(env, cache, name), name);
    }
    const manifest = JSON.stringify({ schema: "metaclaw.hfss-managed-python-profile/1",
      files: { "dependency.pyd": {}, [`${cache}/declared.pyc`]: {} } });
    fs.writeFileSync(path.join(env, "metaclaw-hfss-profile.json"), manifest);
    const destination = path.join(temporary(), "prepared-runtime");
    copyPrivatePython(env, destination);
    expect(fs.existsSync(path.join(destination, cache, "generated.pyc"))).toBe(false);
    expect(fs.readFileSync(path.join(env, cache, "generated.pyc"), "utf8")).toBe("generated.pyc");
    expect(fs.readFileSync(path.join(destination, cache, "declared.pyc"), "utf8")).toBe("declared.pyc");
    // Unexpected non-cache files remain visible to the normal closed-tree gate.
    expect(fs.existsSync(path.join(destination, cache, "unexpected.txt"))).toBe(true);
    expect(fs.readFileSync(path.join(destination, "metaclaw-hfss-profile.json"), "utf8")).toBe(manifest);
  });
  it("does not infer an undeclared cache without a valid bound inventory", () => {
    const { env } = installed();
    const cache = path.join(env, "Lib/site-packages/example/__pycache__/kept.pyc");
    fs.mkdirSync(path.dirname(cache), { recursive: true }); fs.writeFileSync(cache, "keep");
    const destination = path.join(temporary(), "prepared-runtime");
    copyPrivatePython(env, destination);
    expect(fs.readFileSync(path.join(destination, path.relative(env, cache)), "utf8")).toBe("keep");
    fs.writeFileSync(path.join(env, "metaclaw-hfss-profile.json"), JSON.stringify({ files: [] }));
    const rejected = path.join(temporary(), "rejected-runtime");
    expect(() => copyPrivatePython(env, rejected)).toThrow("Invalid reused Python profile inventory");
    expect(fs.existsSync(rejected)).toBe(false);
  });
  it("requires rebuilding if dependency lock, interpreter pins or qualification changed", () => {
    const { root, metadata } = installed();
    expect(reusablePython(root, "c".repeat(64), pins)).toBeNull();
    expect(reusablePython(root, lockHash, { ...pins, pip: { ...pin, sha256: "d".repeat(64) } })).toBeNull();
    metadata.managedPython.verified = false;
    fs.writeFileSync(path.join(root, "version.json"), JSON.stringify(metadata));
    expect(reusablePython(root, lockHash, pins)).toBeNull();
  });
  it("rejects escaped interpreter paths and global Python activation", () => {
    const { root, env, metadata } = installed();
    metadata.managedPython.relativeExecutable = "../elsewhere/python.exe";
    fs.writeFileSync(path.join(root, "version.json"), JSON.stringify(metadata));
    expect(reusablePython(root, lockHash, pins)).toBeNull();
    metadata.managedPython.relativeExecutable = `python-runtime/${lockHash.slice(0, 16)}/python.exe`;
    fs.writeFileSync(path.join(root, "version.json"), JSON.stringify(metadata));
    fs.writeFileSync(path.join(env, "python311._pth"), PRIVATE_PYTHON_PATH + "C:/external\n");
    expect(reusablePython(root, lockHash, pins)).toBeNull();
  });
  it("does not overwrite an existing private preparation", () => {
    const { env } = installed();
    const destination = temporary();
    fs.writeFileSync(path.join(destination, "keep.txt"), "retain");
    expect(() => copyPrivatePython(env, destination)).toThrow("already exists");
    expect(fs.readFileSync(path.join(destination, "keep.txt"), "utf8")).toBe("retain");
  });
  it("copies only qualified dependency packages from an explicit source into a fresh application stage", () => {
    const { root, env } = installed();
    for (const name of [".metaclaw", "projects", "pdk"]) {
      fs.mkdirSync(path.join(root, name)); fs.writeFileSync(path.join(root, name, "not-copied.txt"), "synthetic excluded user data");
    }
    fs.writeFileSync(path.join(root, ".env"), "SYNTHETIC_SETTINGS=not-copied\n");
    const base = temporary(), destination = path.join(base, "fresh"), cache = path.join(base, "cache");
    const selected = selectReusablePython(destination, lockHash, pins, { offline: true, source: root, cache });
    expect(selected).toEqual({ root: env, sourceInstallation: root });
    const stage = path.join(base, "prepared-python"); copyPrivatePython(selected!.root, stage);
    expect(fs.readdirSync(stage).sort()).toEqual(["dependency.pyd", "python.exe", "python311._pth"].sort());
    expect(fs.existsSync(destination)).toBe(false);
    for (const name of [".metaclaw", "projects", "pdk"]) expect(fs.existsSync(path.join(stage, name))).toBe(false);
    expect(fs.readFileSync(path.join(root, ".env"), "utf8")).toBe("SYNTHETIC_SETTINGS=not-copied\n");
  });
  it.each([true, false])("explicit invalid reuse never silently falls back (offline=%s)", offline => {
    const { root, metadata } = installed(); const destination = path.join(temporary(), "fresh");
    metadata.managedPython.verified = false;
    fs.writeFileSync(path.join(root, "version.json"), JSON.stringify(metadata));
    expect(() => selectReusablePython(destination, lockHash, pins,
      { offline, source: root, cache: path.join(temporary(), "cache") })).toThrow("Explicit dependency source");
    expect(fs.existsSync(destination)).toBe(false);
  });
  it("retains existing offline upgrade reuse but refuses a fresh offline destination without a source", () => {
    const { root, env } = installed(); const cache = temporary();
    expect(selectReusablePython(root, lockHash, pins, { offline: true, cache })?.root).toBe(env);
    const destination = path.join(temporary(), "fresh");
    expect(() => selectReusablePython(destination, lockHash, pins, { offline: true, cache })).toThrow("pip and network fallback are disabled");
    expect(selectReusablePython(destination, lockHash, pins, { offline: false, cache })).toBeNull();
  });
  it.each(["lock", "pins", "path-config"])('rejects an incompatible explicit reuse source: %s', defect => {
    const { root, env } = installed(); const destination = path.join(temporary(), "fresh");
    if (defect === "path-config") fs.writeFileSync(path.join(env, "python311._pth"), PRIVATE_PYTHON_PATH + "C:/external\n");
    expect(() => selectReusablePython(destination, defect === "lock" ? "c".repeat(64) : lockHash,
      defect === "pins" ? { ...pins, extra: "changed" } : pins,
      { offline: true, source: root, cache: temporary() })).toThrow("Explicit dependency source");
    expect(fs.existsSync(destination)).toBe(false);
  });
  it.each(["same", "source-child", "source-parent", "cache-child", "cache-parent", "relative", "missing", "file"])(
    'rejects unsafe external reuse paths before writing: %s', defect => {
      const { root } = installed(); let destination = path.join(temporary(), "fresh"), cache = temporary(), source = root;
      if (defect === "same") destination = root;
      if (defect === "source-child") destination = path.join(root, "new-child");
      if (defect === "source-parent") destination = path.dirname(root);
      if (defect === "cache-child") cache = path.join(root, "cache");
      if (defect === "cache-parent") cache = path.dirname(root);
      if (defect === "relative") source = "relative-install";
      if (defect === "missing") source = path.join(temporary(), "missing");
      if (defect === "file") { source = path.join(temporary(), "file"); fs.writeFileSync(source, "not a directory"); }
      const before = fs.readdirSync(root);
      expect(() => validateReusePaths(source, destination, cache)).toThrow();
      expect(fs.readdirSync(root)).toEqual(before);
    });
  it("rejects a linked external source even when its target has compatible metadata", () => {
    const { root } = installed(); const junction = path.join(temporary(), "source-link");
    fs.symlinkSync(root, junction, process.platform === "win32" ? "junction" : "dir");
    expect(() => selectReusablePython(path.join(temporary(), "fresh"), lockHash, pins,
      { offline: true, source: junction, cache: temporary() })).toThrow("Linked");
  });
});
