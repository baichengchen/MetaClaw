import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { deflateRawSync } from "node:zlib";
import { describe, expect, it } from "vitest";
import { readWindowsCrt, stageWindowsCrt } from "../installer/online/windows-crt.js";

const names = ["msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll"];
function fixture(machine = 0x8664) {
  const image = Buffer.alloc(128);
  image.writeUInt16LE(0x5a4d);
  image.writeUInt32LE(64, 60);
  image.writeUInt32LE(0x4550, 64);
  image.writeUInt16LE(machine, 68);
  image.writeUInt16LE(0x2000, 86);
  return { image, packed: names.map(name => ({ name, data: deflateRawSync(image).toString("base64") })) };
}

describe("installer-private Windows C++ libraries", () => {
  it("preserves a reused source file when replacing a staged library", () => {
    const root = fs.mkdtempSync(path.join(os.tmpdir(), "metaclaw-crt-"));
    try {
      const staged = path.join(root, "private-python");
      fs.mkdirSync(staged);
      const prior = path.join(root, "original.dll");
      fs.writeFileSync(prior, "original");
      fs.linkSync(prior, path.join(staged, names[1]));
      const { image, packed } = fixture();
      stageWindowsCrt(staged, readWindowsCrt(packed));
      expect(fs.readFileSync(prior, "utf8")).toBe("original");
      for (const name of names) expect(fs.readFileSync(path.join(staged, name))).toEqual(image);
    } finally {
      fs.rmSync(root, { recursive: true, force: true });
    }
  });

  it("retains the legacy mode and rejects malformed or incomplete release inputs", () => {
    expect(readWindowsCrt()).toBeUndefined();
    const { packed } = fixture();
    expect(() => readWindowsCrt(packed.slice(1))).toThrow("incomplete");
    expect(() => readWindowsCrt([packed[0], packed[0], packed[2]])).toThrow("incomplete");
    expect(() => readWindowsCrt(fixture(0x14c).packed)).toThrow("Invalid Windows x64");
  });
});
