import fs from "node:fs";
import path from "node:path";
import { inflateRawSync } from "node:zlib";

type PackedLibrary = { name: string; data: string };
declare const METACLAW_WINDOWS_X64_CRT: readonly PackedLibrary[];
export const WINDOWS_CRT_FILES = ["msvcp140.dll", "vcruntime140.dll", "vcruntime140_1.dll"] as const;
export type WindowsCrt = ReadonlyArray<{ name: string; bytes: Buffer }>;

/** Append after the normal PyTorch import to confirm which DLLs the Windows loader selected. */
export const CHECK_LOADED_WINDOWS_CRT = `
import ctypes, pathlib, sys
kernel = ctypes.WinDLL('kernel32', use_last_error=True)
module = kernel.GetModuleHandleW
module.argtypes = [ctypes.c_wchar_p]
module.restype = ctypes.c_void_p
filename = kernel.GetModuleFileNameW
filename.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p, ctypes.c_uint32]
filename.restype = ctypes.c_uint32
for name in ${JSON.stringify(WINDOWS_CRT_FILES)}:
    loaded = module(name)
    actual = ctypes.create_unicode_buffer(32768)
    if not loaded or not filename(loaded, actual, len(actual)):
        raise RuntimeError('Windows did not load ' + name)
    if pathlib.Path(actual.value).resolve() != pathlib.Path(sys.executable).resolve().parent / name:
        raise RuntimeError('Private Python did not use its application-local ' + name)
`;

/** Only the Windows packagers supply this compile-time value. Older bundles use the system prerequisite. */
export function readWindowsCrt(
  packed = typeof METACLAW_WINDOWS_X64_CRT === "undefined" ? undefined : METACLAW_WINDOWS_X64_CRT,
): WindowsCrt | undefined {
  if (packed === undefined) return undefined;
  if (!Array.isArray(packed) || packed.length !== WINDOWS_CRT_FILES.length ||
      !WINDOWS_CRT_FILES.every(name => packed.some(file => file.name === name))) {
    throw new Error("Installer contains an incomplete Windows x64 C++ runtime");
  }
  return packed.map(({ name, data }) => {
    const bytes = inflateRawSync(Buffer.from(data, "base64"), { maxOutputLength: 2 * 1024 * 1024 });
    const pe = bytes.length >= 64 ? bytes.readUInt32LE(60) : 0;
    if (pe < 64 || pe + 24 > bytes.length || bytes.readUInt16LE(0) !== 0x5a4d ||
        bytes.readUInt32LE(pe) !== 0x4550 || bytes.readUInt16LE(pe + 4) !== 0x8664 ||
        !(bytes.readUInt16LE(pe + 22) & 0x2000)) {
      throw new Error(`Invalid Windows x64 runtime library: ${name}`);
    }
    return { name, bytes };
  });
}

/** Write only to a private Python directory in this Setup transaction. */
export function stageWindowsCrt(directory: string, files: WindowsCrt | undefined): void {
  for (const file of files ?? []) {
    const dest = path.join(directory, file.name);
    const prior = fs.lstatSync(dest, { throwIfNoEntry: false });
    if (prior) {
      if (!prior.isFile()) throw new Error(`Private runtime member is not a file: ${file.name}`);
      fs.unlinkSync(dest);
    }
    fs.writeFileSync(dest, file.bytes, { flag: "wx" });
  }
}
