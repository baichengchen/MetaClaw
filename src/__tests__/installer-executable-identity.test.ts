import { afterEach, describe, expect, it, vi } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { preserveUnchangedSuiteExecutableIdentity } from "../installer/online/executable-identity.js";
import { promoteInstallation } from "../installer/online/promote.js";

const parent = path.resolve("tmp/installer-executable-identity-tests");
fs.mkdirSync(parent, { recursive: true });
const roots: string[] = [];
const host = "bin/metaclaw-studio-runtime.exe", worker = "bin/metaclaw-hfss-native.exe";
const payload = Buffer.from("MZ\0unchanged Windows image\0");
function fixture() {
  const root = fs.mkdtempSync(path.join(parent, "case-")); roots.push(root);
  const stage = path.join(root, ".metaclaw-online-prepared"), destination = path.join(root, "installed");
  for (const dir of [stage, destination]) {
    fs.mkdirSync(path.join(dir, "metaclaw-suite", "bin"), { recursive: true });
    fs.writeFileSync(path.join(dir, "metaclaw.exe"), "MZ launcher");
    fs.writeFileSync(path.join(dir, "version.json"), JSON.stringify({ schema: "metaclaw.installation.v2" }));
    for (const name of [host, worker]) fs.writeFileSync(path.join(dir, "metaclaw-suite", name), payload);
  }
  const slot = path.join(stage, "metaclaw-suite");
  fs.mkdirSync(path.join(slot, "bindings"));
  const bindings = JSON.stringify({ hfss_profile: { worker: `@package/${worker}` } });
  fs.writeFileSync(path.join(slot, "bindings/suite-services.json"), bindings);
  fs.writeFileSync(path.join(slot, "SUITE_PACKAGE.json"), JSON.stringify({
    schema: "metaclaw.suite-package/1", product: "MetaClaw", version: "suite-fixture", activation: "accepted",
    profiles: [], allow_local: false, allow_remote: false, executables: [host, worker], resources: [], learning: null,
    source_identity: "receipts/SOURCE_IDENTITY.json", acceptance: "receipts/ACCEPTANCE.json",
    files: [{ path: host, bytes: payload.length }, { path: worker, bytes: payload.length },
      { path: "bindings/suite-services.json", bytes: Buffer.byteLength(bindings) }],
  }));
  const old = path.join(destination, "metaclaw-suite", worker), fresh = path.join(stage, "metaclaw-suite", worker);
  fs.utimesSync(old, 1700000000.1234567, 1700000000.1234567);
  fs.utimesSync(fresh, 1700000100.7654321, 1700000100.7654321);
  const oldTime = fs.statSync(old, { bigint: true }).mtimeNs, newTime = fs.statSync(fresh, { bigint: true }).mtimeNs;
  expect(oldTime % 1000000n).not.toBe(0n); expect(newTime).not.toBe(oldTime);
  return { root, stage, destination, old, fresh, oldTime, newTime };
}
afterEach(() => {
  vi.restoreAllMocks();
  for (const root of roots.splice(0)) {
    if (path.dirname(root) !== parent) throw Error("Unsafe fixture cleanup");
    fs.rmSync(root, { recursive: true, force: true });
  }
});

describe.skipIf(process.platform !== "win32")("Windows unchanged suite executable identity", () => {
  it("preserves exact sub-millisecond FILETIME and every byte without touching the old image", () => {
    const f = fixture(), oldStat = fs.statSync(f.old, { bigint: true });
    expect(preserveUnchangedSuiteExecutableIdentity(f.stage, f.destination)).toContain(worker);
    expect(fs.readFileSync(f.fresh)).toEqual(payload);
    expect(fs.statSync(f.fresh, { bigint: true }).mtimeNs).toBe(f.oldTime);
    expect(fs.statSync(f.old, { bigint: true }).mtimeNs).toBe(oldStat.mtimeNs);
    expect(fs.statSync(f.old, { bigint: true }).ctimeNs).toBe(oldStat.ctimeNs);
  });
  it("leaves changed MZ bytes and new timestamp alone, including a same-size change", () => {
    const f = fixture(), changed = Buffer.from(payload); changed[4] ^= 1;
    fs.writeFileSync(f.fresh, changed); fs.utimesSync(f.fresh, 1700000100.7654321, 1700000100.7654321);
    const before = fs.statSync(f.fresh, { bigint: true });
    expect(preserveUnchangedSuiteExecutableIdentity(f.stage, f.destination)).not.toContain(worker);
    expect(fs.readFileSync(f.fresh)).toEqual(changed);
    expect(fs.statSync(f.fresh, { bigint: true }).mtimeNs).toBe(before.mtimeNs);
  });
  it("does not apply old metadata to receipts or arbitrary package files", () => {
    const f = fixture(), receipt = path.join(f.stage, "metaclaw-suite", "SUITE_PACKAGE.json");
    const before = fs.statSync(receipt, { bigint: true });
    preserveUnchangedSuiteExecutableIdentity(f.stage, f.destination);
    expect(fs.statSync(receipt, { bigint: true }).mtimeNs).toBe(before.mtimeNs);
  });
  it("admits first installation and an executable absent from the old suite", () => {
    const f = fixture(); fs.unlinkSync(f.old);
    expect(preserveUnchangedSuiteExecutableIdentity(f.stage, f.destination)).not.toContain(worker);
    expect(fs.statSync(f.fresh, { bigint: true }).mtimeNs).toBe(f.newTime);
    fs.rmSync(path.join(f.destination, "metaclaw-suite"), { recursive: true });
    expect(preserveUnchangedSuiteExecutableIdentity(f.stage, f.destination)).toEqual([]);
  });
  it.each(["old", "staged"])("refuses a real %s image hardlink before promotion", which => {
    const f = fixture(), file = which === "old" ? f.old : f.fresh;
    fs.linkSync(file, path.join(f.root, "alias.exe"));
    expect(() => promoteInstallation(f.stage, f.destination)).toThrow(/single-link/);
    expect(fs.existsSync(f.destination)).toBe(true); expect(fs.existsSync(f.stage)).toBe(true);
    expect(fs.readdirSync(f.root).some(name => name.startsWith(".metaclaw-previous-"))).toBe(false);
  });
  it("refuses an actual directory junction", () => {
    const f = fixture(), bin = path.dirname(f.old), actual = path.join(f.root, "actual-bin");
    fs.renameSync(bin, actual); fs.symlinkSync(actual, bin, "junction");
    expect(() => preserveUnchangedSuiteExecutableIdentity(f.stage, f.destination)).toThrow(/Linked/);
  });
  it("refuses a changed source even when CopyFile copied the replacement bytes", () => {
    const f = fixture(), copy = fs.copyFileSync;
    vi.spyOn(fs, "copyFileSync").mockImplementation((source, target, flags) => {
      if (String(source) === f.old) fs.appendFileSync(f.old, "changed");
      copy(source, target, flags);
    });
    expect(() => promoteInstallation(f.stage, f.destination)).toThrow(/source changed/);
    expect(fs.existsSync(f.destination)).toBe(true); expect(fs.existsSync(f.stage)).toBe(true);
    expect(fs.readdirSync(f.root).some(name => name.startsWith(".metaclaw-previous-"))).toBe(false);
  });
  it("refuses a copy that loses exact metadata, without Date-based repair", () => {
    const f = fixture(), copy = fs.copyFileSync;
    vi.spyOn(fs, "copyFileSync").mockImplementation((source, target, flags) => {
      copy(source, target, flags);
      if (String(source) === f.old) fs.utimesSync(target, 1700000200, 1700000200);
    });
    expect(() => preserveUnchangedSuiteExecutableIdentity(f.stage, f.destination)).toThrow(/exact bytes and mtimeNs/);
    expect(fs.statSync(f.old, { bigint: true }).mtimeNs).toBe(f.oldTime);
  });
  it("refuses undeclared image sizes and noncanonical executable rosters", () => {
    const f = fixture(); fs.appendFileSync(f.fresh, "wrong size");
    expect(() => preserveUnchangedSuiteExecutableIdentity(f.stage, f.destination)).toThrow(/declared size/);
    fs.writeFileSync(f.fresh, payload);
    const manifest = path.join(f.stage, "metaclaw-suite", "SUITE_PACKAGE.json");
    const value = JSON.parse(fs.readFileSync(manifest, "utf8")); value.executables.push("bin/foreign.exe");
    fs.writeFileSync(manifest, JSON.stringify(value));
    expect(() => preserveUnchangedSuiteExecutableIdentity(f.stage, f.destination)).toThrow(/roster differs/);
  });
  it("promotes with exact old image identity while retaining unchanged old backup and user data", () => {
    const f = fixture(); fs.writeFileSync(path.join(f.destination, "user.txt"), "saved");
    const backup = promoteInstallation(f.stage, f.destination)!;
    expect(fs.statSync(path.join(f.destination, "metaclaw-suite", worker), { bigint: true }).mtimeNs).toBe(f.oldTime);
    expect(fs.statSync(path.join(backup, "metaclaw-suite", worker), { bigint: true }).mtimeNs).toBe(f.oldTime);
    expect(fs.readFileSync(path.join(backup, "metaclaw-suite", worker))).toEqual(payload);
    expect(fs.readFileSync(path.join(f.destination, "user.txt"), "utf8")).toBe("saved");
  });
  it("restores the old destination and exact timestamp after a final rename failure", () => {
    const f = fixture(), rename = fs.renameSync;
    vi.spyOn(fs, "renameSync").mockImplementation((from, to) => {
      if (from === f.stage && to === f.destination) throw Error("injected final promotion failure");
      rename(from, to);
    });
    expect(() => promoteInstallation(f.stage, f.destination)).toThrow(/final promotion failure/);
    expect(fs.statSync(f.old, { bigint: true }).mtimeNs).toBe(f.oldTime);
    expect(fs.readFileSync(f.old)).toEqual(payload); expect(fs.existsSync(f.stage)).toBe(true);
  });
});
