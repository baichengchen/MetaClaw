import fs from "node:fs";
import path from "node:path";
import { afterEach, describe, expect, it } from "vitest";
import { windowsUninstallKey } from "../installer/windows-registration.js";
import { assertManagedInstallationTarget } from "../installer/setup.js";

const directories: string[] = [];
function fixture(): { directory: string } {
  fs.mkdirSync("tmp", { recursive: true });
  const directory = fs.mkdtempSync(path.resolve("tmp/installer-private-python-"));
  directories.push(directory);
  for (const name of ["python.exe", "python311.dll", "python311.zip", "python311._pth"]) {
    fs.writeFileSync(path.join(directory, name), `fixture:${name}`);
  }
  return { directory };
}
// Links are pushed after their targets; remove them first so no dangling junction is left behind.
afterEach(() => { for (const dir of directories.splice(0).reverse()) fs.rmSync(dir, { recursive: true, force: true }); });

describe("installation target admission", () => {
  it("accepts a fresh or recognized upgrade target and rejects unrelated user folders", () => {
    const { directory } = fixture();
    expect(() => assertManagedInstallationTarget(directory)).toThrow("contains other files");
    const empty = path.join(directory, "new-install");
    expect(() => assertManagedInstallationTarget(empty)).not.toThrow();
    fs.mkdirSync(empty);
    expect(() => assertManagedInstallationTarget(empty)).not.toThrow();
    fs.writeFileSync(path.join(directory, "version.json"), '{"version":"0.0.1"}');
    fs.writeFileSync(path.join(directory, "metaclaw.exe"), "old installed launcher");
    expect(() => assertManagedInstallationTarget(directory)).not.toThrow();
    expect(() => assertManagedInstallationTarget(path.parse(directory).root)).toThrow("dedicated");
    const linked = `${directory}-alias`;
    directories.push(linked);
    fs.symlinkSync(directory, linked, "junction");
    expect(() => assertManagedInstallationTarget(linked)).toThrow("linked");
  });
  it("isolates Installed apps registration by exact installation directory", () => {
    const a = path.resolve("tmp/one/MetaClaw");
    const b = path.resolve("tmp/two/MetaClaw");
    expect(windowsUninstallKey(a)).not.toBe(windowsUninstallKey(b));
    expect(windowsUninstallKey(a)).toBe(windowsUninstallKey(a.toUpperCase()));
    expect(windowsUninstallKey(a)).toMatch(/^MetaClaw-[a-f0-9]{16}$/);
  });
});
