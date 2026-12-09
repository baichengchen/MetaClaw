import { describe, expect, it } from "vitest";
import fs from "node:fs";

// RS-S5: the Dashboard install pane's upgrade paragraph (sites/metahz/runtime-setup.html) names what the
// online installer enforces. This cross-check reads the installer sources, so it lives in the repository's
// suite: the frozen release tree carries the site and its runtime-setup test, not src/installer/online.
// The pane's literal figures are asserted by sites/metahz/tests/runtime-setup.test.mjs; here the free-space
// and download figures are recomputed from install.ts's measured constants (INST-1, PY-5) and rounded up,
// so a changed constant, refusal sentence or backup folder name fails until the pane is updated with it.
const read = (relative: string) => fs.readFileSync(new URL(`../../${relative}`, import.meta.url), "utf8");
const install = read("src/installer/online/install.ts");
const promote = read("src/installer/online/promote.ts");
const template = read("sites/metahz/runtime-setup.html");

const constant = (name: string) => {
  const found = install.match(new RegExp(`const ${name} = \\{ cpu: ([\\d_]+), cuda: ([\\d_]+) \\};`));
  expect(found, name).not.toBeNull();
  return { cpu: Number(found![1].replaceAll("_", "")), cuda: Number(found![2].replaceAll("_", "")) };
};

describe("install pane upgrade paragraph against the online installer", () => {
  const paragraphs = template.match(/<p class="note" id="runtime-upgrade-requirements">[\s\S]*?<\/p>/g) ?? [];
  const text = (paragraphs[0] ?? "").replace(/<[^>]+>/g, "").replace(/\s+/g, " ");

  it("has exactly one upgrade paragraph in the template", () => {
    expect(paragraphs).toHaveLength(1);
  });

  it("names the refusals and the backup folder the installer uses", () => {
    expect(install).toMatch(/MetaClaw needs the Microsoft Visual C\+\+ 2015-2022 Redistributable \(x64\)\. Install it from https:\/\/aka\.ms\/vs\/17\/release\/vc_redist\.x64\.exe /);
    expect(paragraphs[0]).toMatch(/<a href="https:\/\/aka\.ms\/vs\/17\/release\/vc_redist\.x64\.exe">Microsoft Visual C\+\+ 2015-2022 Redistributable \(x64\)<\/a>/);
    expect(text.endsWith("MetaClaw needs the Microsoft Visual C++ 2015-2022 Redistributable (x64).")).toBe(true);
    expect(install).toMatch(/MetaClaw is running from .*Quit it from the MetaClaw tray icon/);
    expect(text).toMatch(/^Upgrading: quit MetaClaw from its tray icon first\. /);
    expect(promote).toMatch(/`\.metaclaw-previous-\$\{randomUUID\(\)\}`/);
    expect(text).toContain("Setup keeps the previous application in a folder named .metaclaw-previous-... beside the new one; delete it when the new version works.");
  });

  it("states the free space and download bytes the installer's constants give, rounded up", () => {
    const environment = constant("SETUP_ENVIRONMENT_BYTES"), peak = constant("SETUP_BUILD_PEAK_BYTES");
    const cache = constant("SETUP_WHEEL_CACHE_BYTES"), unpack = constant("SETUP_PIP_UNPACK_BYTES");
    expect(install).toMatch(/const SETUP_FREE_SPACE_MARGIN_BYTES = 1024 \*\* 3;/);
    type Build = "cpu" | "cuda";
    // One drive: the larger of the pip moment and the copy moment, plus the margin (install.ts setupPreflight).
    const oneDrive = (build: Build) => Math.max(peak[build] + unpack[build] + cache[build], environment[build] + peak[build] + cache[build]) + 1024 ** 3;
    const wholeGB = (bytes: number) => Math.ceil(bytes / 1e9), tenthGB = (bytes: number) => (Math.ceil(bytes / 1e8) / 10).toFixed(1);
    expect(wholeGB(oneDrive("cuda"))).toBe(16);
    expect(wholeGB(oneDrive("cpu"))).toBe(5);
    expect(text).toContain(`This version rebuilds its Python environment: allow about 5 minutes and ${wholeGB(oneDrive("cuda"))} GB of free disk space.`);
    expect(text).toContain(`With an NVIDIA GPU that step downloads about ${tenthGB(cache.cuda)} GB; in CPU mode it downloads about ${tenthGB(cache.cpu)} GB and needs about 4 minutes and ${wholeGB(oneDrive("cpu"))} GB.`);
  });
});
