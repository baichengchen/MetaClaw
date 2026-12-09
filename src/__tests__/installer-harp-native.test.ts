import { describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { UNIFIED_PYTHON_PATH } from "../installer/unified-python.js";

const packager = fs.readFileSync(new URL("../../scripts/package-online-installer.mjs", import.meta.url), "utf8");
const installer = fs.readFileSync(new URL("../installer/online/install.ts", import.meta.url), "utf8");
const retiredMembers = ["harp_antenna_float32.dll", "harp_antenna_float64.dll", "harp_cpu_placement.dll", "vcomp140.dll", "harp-native-build.json"];

// HARP-033: Rust is the only HARP solver and ships in the separately packaged
// suite. The archived Python solver's CPU DLLs are neither built nor staged.
describe("online installer without the archived Python HARP native payload (no install or native execution)", () => {
  it("does not build or package Python HARP CPU libraries", () => {
    expect(packager).not.toContain("build-harp-windows-runtime.py");
    expect(packager).not.toContain("harp-native");
    for (const member of retiredMembers) expect(packager).not.toContain(member);
    const members = packager.match(/^const members = (\[[^\]]*\]);$/m)?.[1];
    if (!members) throw new Error("Online payload member boundary changed; review the test binding");
    expect(JSON.parse(members.replaceAll("'", '"'))).toEqual(
      ["install.cjs", "app.cjs", "launcher.exe", "icon.ico", "whatsapp_helper_bundled.cjs", "references.yaml", "torch-builds.yaml"]);
  });

  it("stages no Python HARP native directory before promotion", () => {
    expect(installer).not.toContain("metaclaw_solvers/harp");
    expect(installer).not.toContain("harpNative");
    for (const member of retiredMembers) expect(installer).not.toContain(member);
  });

  it("makes child imports installation-relative without user site or PYTHONPATH", () => {
    const install = path.resolve("tmp/other-computer/MetaClaw");
    const interpreter = path.join(install, "python-runtime", "private-profile");
    const entries = UNIFIED_PYTHON_PATH.trim().split("\n");
    expect(entries).not.toContain("import site");
    expect(entries.map(entry => path.resolve(interpreter, entry))).toContain(path.join(install, "python"));
    expect(entries.map(entry => path.resolve(interpreter, entry))).toContain(path.join(install, "python/simulation"));
    expect(entries.every(entry => !path.isAbsolute(entry))).toBe(true);
  });
});
