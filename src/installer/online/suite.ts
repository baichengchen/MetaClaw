/** Optional MetaClaw suite payload. It is checked completely, extracted into a
 * new child of the installation stage and bound to its final slot; the normal
 * promotion keeps the previous installation, launcher and user settings. */
import fs from "node:fs";
import path from "node:path";
import zlib from "node:zlib";
import { spawnSync, type SpawnSyncOptionsWithStringEncoding, type SpawnSyncReturns } from "node:child_process";
import { download, plainTree } from "./download.js";
import geometryWorkerFiles from "./geometry-worker-files.json" with { type: "json" };

export const SUITE_ARCHIVE_NAME = "metaclaw-suite.zip";
/** Small bundled alternative to the embedded archive (never both). */
export const SUITE_DOWNLOAD_NAME = "suite-download.json";
export const SUITE_DOWNLOAD_SCHEMA = "metaclaw.suite-download/1";
/** The only admitted origin; chunks live at /runtime-suite/<version>/. */
export const SUITE_DOWNLOAD_ORIGIN = "https://metahz.ai";
/** Below the Cloudflare static asset cap of 25 MiB per file. */
export const SUITE_CHUNK_MAX_BYTES = 8 * 1024 * 1024;
const SUITE_CHUNK_MIN_BYTES = 1024;
const SUITE_MAX_CHUNKS = 256;
const DOWNLOAD_MAX = 64 * 1024;
const DOWNLOAD_WORK = ".suite-download";
/** Distinct from the launcher's default user data root (<install>/Suite). */
export const SUITE_SLOT = "metaclaw-suite";
export const SUITE_PACKAGE_SCHEMA = "metaclaw.suite-package/1";
export const SUITE_INSTALL_SCHEMA = "metaclaw.suite-install/1";
export const SUITE_ARCHIVE_MAX_BYTES = 200 * 1024 * 1024;
export const SUITE_FILE_MAX_BYTES = 256 * 1024 * 1024;
export const SUITE_TOTAL_MAX_BYTES = 768 * 1024 * 1024;
export const SUITE_MAX_FILES = 2048;
const RECEIPT_MAX = 65536; // start_suite.ps1 and the runtime read SUITE_INSTALL.json within this bound.
const PACKAGE_MAX = 256 * 1024;
const BINDINGS_MAX = 65536;
const EVIDENCE_MAX = 256 * 1024;

const LOADER_USAGE = "usage: metaclaw-studio-runtime CONFIG.json";
const LOADER_TIMEOUT_MS = 15_000;
const LOADER_RETRY_TIMEOUT_MS = 60_000;
type StagedLoaderProbe = (file: string, args: readonly string[], options: SpawnSyncOptionsWithStringEncoding) =>
  Pick<SpawnSyncReturns<string>, "error" | "signal" | "status" | "stderr">;

export function verifyStagedWindowsLoader(slot: string, windows: string, spawn: StagedLoaderProbe = spawnSync,
  log: (message: string) => void = console.log): void {
  const file = path.join(slot, "bin/metaclaw-studio-runtime.exe");
  const options = {
    cwd: slot, env: { SystemRoot: windows, WINDIR: windows, PATH: path.join(windows, "System32") },
    windowsHide: true, encoding: "utf8" as const,
  };
  const probe = (timeout: number) => spawn(file, [], { ...options, timeout });
  let result = probe(LOADER_TIMEOUT_MS);
  const retried = (result.error as NodeJS.ErrnoException | undefined)?.code === "ETIMEDOUT";
  if (retried) {
    // The synchronous probe waits for the timed-out process to close before it returns.
    log(`The staged Windows runtime loader probe timed out after ${LOADER_TIMEOUT_MS / 1000}s. Retrying once for up to ${LOADER_RETRY_TIMEOUT_MS / 1000}s.`);
    result = probe(LOADER_RETRY_TIMEOUT_MS);
  }
  const usage = result.stderr?.trimEnd();
  if (!result.error && result.status === 1 && (usage === LOADER_USAGE || usage === `Error: "${LOADER_USAGE}"`)) {
    if (retried) log("The staged Windows runtime passed its loader probe on retry.");
    return;
  }
  const detail = result.error?.message ?? (result.signal ? `signal ${result.signal}`
    : `exit ${result.status ?? "unknown"}${result.status === 1 ? ", expected usage output missing" : ""}`);
  throw new Error(`The staged Windows runtime could not start (${detail}${retried ? " after one retry" : ""}). Setup stopped before installing the suite.`,
    { cause: result.error });
}

const PROFILES = ["frozen_copper", "general_pec_direct", "general_pec_modes"];
const FROZEN = ["D0", "C01", "C07", "C03", "C12", "C18"].map(id => `profiles/${id}.json`);
const PACKAGE = "SUITE_PACKAGE.json";
const RECEIPT = "SUITE_INSTALL.json";
const HOST = "bin/metaclaw-studio-runtime.exe";
const HARP_POSTPROCESSING_TOOLS = ["bin/metaclaw-network-tool.exe", "bin/metaclaw-port-resample.exe"];
const LAUNCHER = "start_suite.ps1";
const BINDINGS = "bindings/suite-services.json";
const SOURCE_IDENTITY = "receipts/SOURCE_IDENTITY.json";
const ACCEPTANCE = "receipts/ACCEPTANCE.json";
const WEB = ["web/index.html", "web/bootstrap.js", "web/studio.css", "web/pkg/metaclaw_studio.js", "web/pkg/metaclaw_studio_bg.wasm"];
const KERNEL = "kernels/metaclaw_harp_device.ptx";
const MODE_KERNELS = ["kernels/metaclaw_harp_local.ptx", "kernels/metaclaw_harp_hybrid.ptx"];
/** Optional GPU setup companion of the local general-scene workers; older packages omit it. */
const SETUP_KERNEL = "kernels/metaclaw_harp_setup.fatbin";
/** The unit-cell worker's own PTX module, packaged exactly when that worker is bound. */
const UNIT_CELL_WORKER = "bin/metaclaw-unit-cell-worker.exe";
const UNIT_CELL_KERNEL = "kernels/metaclaw_unit_cell.ptx";
const ROOTS = new Set(["bin", "kernels", "profiles", "receipts", "bindings", "notices", "web"]);
const WEB_TYPES = new Set([".html", ".js", ".mjs", ".css", ".wasm", ".json", ".yaml", ".yml", ".svg", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".ico", ".woff", ".woff2", ".ttf", ".txt", ".glb", ".webmanifest", ".npz", ".csv", ".stl", ".zip", ".step", ".3mf"]);
const STATIC_EXPORT = "web/STATIC_EXPORT.json";
/** start_suite.ps1 accepts exactly these packaged service settings. */
const BINDING_KEYS = new Set(["lens_worker", "lens_source_binding", "lens_archive_root", "lens_model", "hfss_profile", "discovery_profile",
  "circuit_profile",
  "layout_em_profile",
  "unit_cell_harp_profile",
  "rfic_profile", "filter_profile", "flexible_profile", "suite_circuits", "suite_prepared_families", "whole_device_profile", "amplifier_profile", "amplifier_browser_origin", "t1_profile", "t1_browser_origin", "designer_profile",
  "board_profile", "geometry_profile"]);
/** Actual Cargo worker binaries, each admitted only at its exact binding field. */
const SERVICE_EXECUTABLES = new Map([
  ["circuit_profile.worker_executable", ["bin/metaclaw-circuit.exe"]],
  ["layout_em_profile.worker_executable", ["bin/metaclaw-layout-em-worker.exe"]],
  ["unit_cell_harp_profile.worker_executable", [UNIT_CELL_WORKER]],
  ["lens_worker", ["bin/metaclaw-lens-worker.exe"]],
  ["hfss_profile.worker", ["bin/metaclaw-hfss-native.exe"]],
  ["flexible_profile.worker_executable", ["bin/metaclaw-flexible-worker.exe"]],
  ["suite_circuits.t1_worker", ["bin/metaclaw-t1-worker.exe"]],
  ["suite_circuits.amplifier_worker", ["bin/metaclaw-amplifier-worker.exe"]],
  ["suite_prepared_families.worker", ["bin/metaclaw-whole-device-worker.exe"]],
  ["suite_prepared_families.finite_window_worker", ["bin/metaclaw-finite-window-worker.exe"]],
  ["suite_prepared_families.finite_window_native_worker", ["bin/metaclaw-finite-window-native-worker.exe"]],
  ["suite_prepared_families.finite_window_family_worker", ["bin/metaclaw-finite-window-family-worker.exe"]],
  ["suite_prepared_families.finite_window_family_cuda.worker", ["bin/metaclaw-finite-window-cuda-worker.exe"]],
  ["t1_profile.native.worker_executable", ["bin/metaclaw-t1-worker.exe"]],
  ["amplifier_profile.worker_executable", ["bin/metaclaw-amplifier-worker.exe"]],
  ["whole_device_profile.worker", ["bin/metaclaw-whole-device-worker.exe"]],
  ["whole_device_profile.finite_window_worker", ["bin/metaclaw-finite-window-worker.exe", "bin/metaclaw-finite-window-native-worker.exe"]],
  ["whole_device_profile.finite_window_family_worker", ["bin/metaclaw-finite-window-family-worker.exe"]],
  ["whole_device_profile.finite_window_family_cuda.worker", ["bin/metaclaw-finite-window-cuda-worker.exe"]],
]);
/** Fields whose service cannot start without its packaged executable. */
const REQUIRED_FIELDS = new Set(["lens_worker", "hfss_profile.worker", "t1_profile.native.worker_executable",
  "circuit_profile.worker_executable",
  "layout_em_profile.worker_executable",
  "unit_cell_harp_profile.worker_executable",
  "flexible_profile.worker_executable",
  "amplifier_profile.worker_executable", "whole_device_profile.worker", "suite_circuits.t1_worker", "suite_circuits.amplifier_worker", "suite_prepared_families.worker"]);
/** Explicitly declared runtime resources, admitted only for a bound service. */
const RESOURCE_ROOTS = new Map([["learning", ""], ["lens", "lens_source_binding"], ["hfss", "hfss_profile"], ["t1", "t1_profile"],
  ["amplifier", "amplifier_profile"], ["whole-device", "whole_device_profile"], ["ado", "discovery_profile"], ["rfic", "rfic_profile"], ["circuit-sources", "suite_circuits"], ["designer", "designer_profile"],
  ["board", "board_profile"], ["geometry", "geometry_profile"]]);
const LEARNING_CATALOG = "learning/catalog.json";
/** The launcher binds suite_learning exactly so when the catalog is installed. */
const LEARNING_BINDING = { resource_root: "@package/learning", paper_root: null };
const REFUSED_RESOURCE = /\.(safetensors|pt|pth|ckpt|onnx|gguf|h5|bin|pem|key|pfx|p12|ppk|env|pdf|map)$/i;
// The board resource root holds Python source only; executable images stay in the exact bin/ roster.
const REFUSED_BOARD_RESOURCE = /^board\/.*\.(exe|dll|pyd|com|bat|cmd|ps1|msi|scr)$/i;
const CREDENTIAL_KEY = /^(password|passphrase|secret|client_secret|token|access_token|refresh_token|api_?key|private_key|identity_file|known_hosts|preset_id|preset_store|remote_slot|cookie|authorization|credentials?|ssh(_key|_config)?)$/i;

type Profile = "frozen_copper" | "general_pec_direct" | "general_pec_modes";
export type SuitePackage = {
  schema: string; product: string; version: string; activation: "accepted" | "inactive"; profiles: Profile[];
  allow_local: boolean; allow_remote: boolean; executables: string[]; resources: string[];
  learning: typeof LEARNING_BINDING | null; source_identity: string; acceptance: string; files: { path: string; bytes: number }[];
};
/** Activation is not an installer choice: only an explicitly accepted package is enabled. */
export type SuiteStageOptions = { stageRoot: string; finalRoot: string; installedAt?: Date; expectedVersion?: string };
export type SuiteStaged = {
  staticWindowsCrt?: boolean;
  slot: string; finalSlot: string; relativeSlot: string; receipt: string; version: string; profiles: Profile[];
  allowLocal: boolean; allowRemote: boolean; enabled: boolean; executables: string[]; resources: string[]; files: number; bytes: number;
  delivery?: "embedded" | "download";
};
export type SuiteChunk = { name: string; url: string; bytes: number; sha256: string };
export type SuiteDownload = {
  schema: string; product: string; version: string; archive: { name: string; bytes: number }; chunk_bytes: number; chunks: SuiteChunk[];
};
/** Download delivery uses the installer's cache and explicit network policy. */
export type SuiteDeliveryOptions = SuiteStageOptions & { cache: string; offline: boolean };
type Entry = { name: string; method: number; crc: number; compressed: number; size: number; data: number };

const isRecord = (value: unknown): value is Record<string, unknown> => !!value && typeof value === "object" && !Array.isArray(value);
/** Same package-relative grammar as the runtime and launcher, without hidden,
 * dot-trailing or Windows device segments. */
export function suiteRelative(name: unknown): name is string {
  return typeof name === "string" && name.length <= 512 && /^[A-Za-z0-9_.-]+(\/[A-Za-z0-9_.-]+)*$/.test(name)
    && name.split("/").every(part => !part.startsWith(".") && !part.endsWith(".") && !/^(con|prn|aux|nul|com\d|lpt\d)(\.|$)/i.test(part));
}
const CRC_TABLE = (() => {
  const table = new Int32Array(256);
  for (let n = 0; n < 256; n++) { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; table[n] = c; }
  return table;
})();
function crc32(bytes: Uint8Array): number {
  let c = -1;
  for (let i = 0; i < bytes.length; i++) c = CRC_TABLE[(c ^ bytes[i]) & 0xff] ^ (c >>> 8);
  return (c ^ -1) >>> 0;
}

/** Snapshot an explicitly selected archive; an empty file means no suite. */
export function readSuiteArchive(archive: string): Buffer {
  if (!path.isAbsolute(archive)) throw Error("Suite archive requires an absolute path");
  plainTree(path.dirname(archive));
  const before = fs.lstatSync(archive);
  if (!before.isFile() || before.isSymbolicLink() || before.size > SUITE_ARCHIVE_MAX_BYTES) throw Error("Invalid suite archive");
  const bytes = fs.readFileSync(archive), after = fs.lstatSync(archive);
  if (!after.isFile() || before.ino !== after.ino || before.size !== after.size || before.mtimeMs !== after.mtimeMs
      || bytes.length !== before.size) throw Error("Suite archive changed during capture");
  return bytes;
}

/** Plain ZIP only: one trailing central directory, contiguous members, no
 * extra fields, comments, attributes, encryption or data descriptors. */
function entries(zip: Buffer): Map<string, Entry> {
  if (zip.length < 22 || zip.length > SUITE_ARCHIVE_MAX_BYTES) throw Error("Suite archive size is outside bounds");
  const end = zip.length - 22;
  if (zip.readUInt32LE(end) !== 0x06054b50 || zip.readUInt16LE(end + 4) || zip.readUInt16LE(end + 6) || zip.readUInt16LE(end + 20)) {
    throw Error("Suite archive must end with one plain central directory");
  }
  const count = zip.readUInt16LE(end + 10), offset = zip.readUInt32LE(end + 16);
  if (count !== zip.readUInt16LE(end + 8) || !count || count > SUITE_MAX_FILES + 1 || offset + zip.readUInt32LE(end + 12) !== end) {
    throw Error("Suite archive directory is outside bounds");
  }
  const result = new Map<string, Entry>(), folded = new Set<string>();
  let cursor = offset, next = 0, total = 0;
  for (let index = 0; index < count; index++) {
    if (cursor + 46 > end || zip.readUInt32LE(cursor) !== 0x02014b50) throw Error("Malformed suite archive directory");
    const flags = zip.readUInt16LE(cursor + 8), method = zip.readUInt16LE(cursor + 10), crc = zip.readUInt32LE(cursor + 16);
    const compressed = zip.readUInt32LE(cursor + 20), size = zip.readUInt32LE(cursor + 24), length = zip.readUInt16LE(cursor + 28);
    const local = zip.readUInt32LE(cursor + 42);
    if (cursor + 46 + length > end) throw Error("Malformed suite archive directory");
    const name = zip.toString("latin1", cursor + 46, cursor + 46 + length);
    const plain = !flags && !zip.readUInt16LE(cursor + 30) && !zip.readUInt16LE(cursor + 32) && !zip.readUInt16LE(cursor + 34)
      && !zip.readUInt16LE(cursor + 36) && !zip.readUInt32LE(cursor + 38) && (method === 0 || method === 8);
    cursor += 46 + length;
    if (!plain) throw Error(`Unsupported suite archive member: ${name}`);
    if (!suiteRelative(name) || folded.has(name.toLowerCase())) throw Error(`Unsafe or repeated suite archive member: ${name}`);
    folded.add(name.toLowerCase());
    if (size > SUITE_FILE_MAX_BYTES || (total += size) > SUITE_TOTAL_MAX_BYTES || (method === 0 && compressed !== size)) {
      throw Error(`Suite archive member exceeds bounds: ${name}`);
    }
    // Members follow each other in directory order: no gaps, overlaps or hidden bytes.
    if (local !== next || local + 30 + length > offset || zip.readUInt32LE(local) !== 0x04034b50 || zip.readUInt16LE(local + 6) !== flags
        || zip.readUInt16LE(local + 8) !== method || zip.readUInt32LE(local + 14) !== crc || zip.readUInt32LE(local + 18) !== compressed
        || zip.readUInt32LE(local + 22) !== size || zip.readUInt16LE(local + 26) !== length || zip.readUInt16LE(local + 28)
        || zip.toString("latin1", local + 30, local + 30 + length) !== name) throw Error(`Suite archive member header differs: ${name}`);
    const data = local + 30 + length;
    next = data + compressed;
    if (next > offset) throw Error(`Suite archive member exceeds archive: ${name}`);
    result.set(name, { name, method, crc, compressed, size, data });
  }
  if (next !== offset || cursor !== end) throw Error("Suite archive contains unlisted bytes");
  return result;
}
function content(zip: Buffer, entry: Entry): Buffer {
  const raw = zip.subarray(entry.data, entry.data + entry.compressed);
  let bytes: Buffer;
  try { bytes = entry.method === 0 ? raw : zlib.inflateRawSync(raw, { maxOutputLength: Math.max(1, entry.size) }); } catch {
    throw Error(`Suite archive member is corrupt or exceeds its size: ${entry.name}`);
  }
  if (bytes.length !== entry.size || crc32(bytes) !== entry.crc) throw Error(`Suite archive member failed integrity: ${entry.name}`);
  return bytes;
}
function json(bytes: Buffer, label: string, max: number): Record<string, unknown> {
  if (bytes.length > max) throw Error(`${label} exceeds bound`);
  let value: unknown;
  try { value = JSON.parse(bytes.toString("utf8").replace(/^﻿/, "")); } catch { throw Error(`${label} is malformed`); }
  if (!isRecord(value)) throw Error(`${label} must be an object`);
  return value;
}

export function checkSuitePackage(value: unknown): SuitePackage {
  const keys = "acceptance,activation,allow_local,allow_remote,executables,files,learning,product,profiles,resources,schema,source_identity,version";
  if (!isRecord(value) || Object.keys(value).sort().join() !== keys) throw Error("Suite package declaration fields differ");
  const v = value as SuitePackage;
  if (v.schema !== SUITE_PACKAGE_SCHEMA || v.product !== "MetaClaw" || typeof v.version !== "string"
      || !/^[A-Za-z0-9][A-Za-z0-9._+-]{0,79}$/.test(v.version)) throw Error("Suite package identity differs");
  if (v.activation !== "accepted" && v.activation !== "inactive") throw Error("Suite activation must be accepted or inactive");
  if (!Array.isArray(v.resources) || !v.resources.every(r => typeof r === "string")) throw Error("Suite resources must be declared");
  if (v.learning !== null && JSON.stringify(v.learning) !== JSON.stringify(LEARNING_BINDING)) throw Error("Suite learning binding differs");
  if (!Array.isArray(v.profiles) || v.profiles.length > 3 || new Set(v.profiles).size !== v.profiles.length
      || !v.profiles.every(p => PROFILES.includes(p))) throw Error("Unknown or repeated numerical profile");
  if (typeof v.allow_local !== "boolean" || typeof v.allow_remote !== "boolean"
      || (v.profiles.length ? !(v.allow_local || v.allow_remote) : v.allow_local || v.allow_remote)) {
    throw Error("Numerical profiles and execution routes are incompatible");
  }
  if (v.source_identity !== SOURCE_IDENTITY || v.acceptance !== ACCEPTANCE) throw Error("Source identity and acceptance must be distinct package receipts");
  if (!Array.isArray(v.executables) || !v.executables.every(e => typeof e === "string")) throw Error("Suite executables must be declared");
  if (!Array.isArray(v.files) || !v.files.length || v.files.length > SUITE_MAX_FILES) throw Error("Suite package file roster is outside bounds");
  const folded = new Set<string>();
  let total = 0;
  for (const file of v.files as unknown[]) {
    if (!isRecord(file) || Object.keys(file).sort().join() !== "bytes,path" || !suiteRelative(file.path) || file.path === PACKAGE
        || file.path === RECEIPT || folded.has(file.path.toLowerCase()) || !Number.isSafeInteger(file.bytes)
        || (file.bytes as number) < 0 || (file.bytes as number) > SUITE_FILE_MAX_BYTES) {
      throw Error(`Invalid suite package member: ${isRecord(file) ? String(file.path) : "?"}`);
    }
    folded.add(file.path.toLowerCase());
    total += file.bytes as number;
  }
  if (total > SUITE_TOTAL_MAX_BYTES) throw Error("Suite package exceeds its size bound");
  return v;
}

/** Packaged service settings: launch targets are package-owned, data stays in
 * the user data root, and machine paths or remote credentials are refused. */
export function checkSuiteBindings(value: unknown, roster: ReadonlySet<string>): string[] {
  if (!isRecord(value)) throw Error("Suite service bindings must be an object");
  for (const key of Object.keys(value)) if (!BINDING_KEYS.has(key)) throw Error(`Unknown packaged service setting: ${key}`);
  let nodes = 0;
  const visit = (item: unknown, at: string, depth: number): void => {
    if (++nodes > 4096 || depth > 16) throw Error("Suite service bindings exceed bounds");
    if (Array.isArray(item)) { item.forEach((child, i) => visit(child, `${at}[${i}]`, depth + 1)); return; }
    if (isRecord(item)) {
      for (const [key, child] of Object.entries(item)) {
        if (CREDENTIAL_KEY.test(key)) throw Error(`Suite service bindings must not carry credentials or remote routes: ${at ? `${at}.` : ""}${key}`);
        visit(child, at ? `${at}.${key}` : key, depth + 1);
      }
      return;
    }
    if (item === null || typeof item === "boolean" || typeof item === "number") return;
    if (typeof item !== "string" || item.length > 4096 || /[\x00-\x1f\x7f]/.test(item)) throw Error(`Unsupported suite binding value: ${at}`);
    if (item.startsWith("@")) {
      if (item === "@origin") return;
      const match = /^@(package|data)\/(.*)$/.exec(item);
      if (!match || !suiteRelative(match[2])) throw Error(`Unsafe suite binding path: ${at}`);
      if (match[1] === "data") return;
      const target = match[2], top = target.split("/")[0];
      if (target.startsWith("receipts/") || target === PACKAGE) throw Error(`Package evidence is not a runtime input: ${at}`);
      if (target.startsWith("bin/") && !SERVICE_EXECUTABLES.get(at)?.includes(target)) throw Error(`Package executable is not admitted at ${at}`);
      // A resource directory may be bound when it holds declared files; nothing else may be absent.
      const directory = RESOURCE_ROOTS.has(top) && [...roster].some(file => file.startsWith(`${target}/`));
      if (!roster.has(target) && !directory) throw Error(`Service binding references undeclared package content: ${target}`);
      return;
    }
    if (/^[A-Za-z]:[\\/]|^[\\/]{2}|^file:/i.test(item)) throw Error(`Suite bindings must not name machine paths; use @package/ or @data/: ${at}`);
    if (/^[a-z][a-z0-9+.-]*:\/\/[^/?#]*@/i.test(item) || /-----BEGIN|^(sk|ghp|gho|ghs|xox[abprs])[-_][A-Za-z0-9]/.test(item)) {
      throw Error(`Suite service bindings must not carry credentials: ${at}`);
    }
  };
  visit(value, "", 0);
  // The board worker runs on the installation's managed Python: no bound interpreter, packaged or user data.
  if ("board_profile" in value && !(isRecord(value.board_profile) && value.board_profile.python === null)) {
    throw Error("Service binding board_profile.python must be null; the board worker runs on the managed Python");
  }
  if ("geometry_profile" in value) {
    const geometry = value.geometry_profile;
    if (!isRecord(geometry) || Object.keys(geometry).sort().join() !== "python,python_package_root,root"
        || geometry.root !== "@data/geometry" || geometry.python_package_root !== "@package/geometry/python"
        || geometry.python !== null) throw Error("Geometry requires its declared worker and registered CAD runtime");
  }
  const selected: string[] = [];
  for (const [field, files] of SERVICE_EXECUTABLES) {
    const [top, ...rest] = field.split(".");
    if (!(top in value)) continue;
    let cursor: unknown = value[top];
    for (const key of rest) cursor = isRecord(cursor) ? cursor[key] : undefined;
    if (cursor === undefined || cursor === null) {
      if (REQUIRED_FIELDS.has(field)) throw Error(`Service binding ${top} must launch its package-owned executable ${files.join(" or ")}`);
      continue;
    }
    const file = typeof cursor === "string" ? cursor.replace(/^@package\//, "") : "";
    if (!files.includes(file) || cursor !== `@package/${file}`) throw Error(`Service binding ${field} must launch a package-owned ${files.join(" or ")}`);
    selected.push(file);
  }
  if (isRecord(value.designer_profile) && value.designer_profile.filter_designer != null) {
    selected.push("bin/metaclaw-two-port-worker.exe");
  }
  return selected;
}

/** Executables follow from profiles, routes, service bindings and the declared pair of standalone HARP tools. */
export function requiredSuiteExecutables(pkg: Pick<SuitePackage, "profiles" | "allow_local" | "allow_remote" | "executables">, services: string[]): string[] {
  const files = new Set([HOST, ...services]);
  if (HARP_POSTPROCESSING_TOOLS.some(file => pkg.executables.includes(file))) {
    for (const file of HARP_POSTPROCESSING_TOOLS) files.add(file);
  }
  for (const profile of pkg.profiles) {
    if (pkg.allow_local) {
      files.add(profile === "frozen_copper" ? "bin/metaclaw-harp-worker.exe" : "bin/metaclaw-scene-worker.exe");
      if (profile !== "frozen_copper") files.add("bin/metaclaw-harp-generic-worker.exe");
    }
    if (pkg.allow_remote) files.add("bin/metaclaw-remote.exe");
  }
  return [...files].sort();
}
function checkRoster(pkg: SuitePackage, services: string[], bound: ReadonlySet<string>): string[] {
  const files = pkg.files.map(file => file.path), present = new Set(files);
  const executables = requiredSuiteExecutables(pkg, services);
  const exact = (prefix: string, wanted: string[], label: string): void => {
    if (files.filter(file => file.startsWith(prefix)).sort().join("\n") !== [...wanted].sort().join("\n")) {
      throw Error(`${label} payload differs from the declared profiles and bindings; expected: ${wanted.join(", ") || "none"}`);
    }
  };
  if ([...pkg.executables].sort().join("\n") !== executables.join("\n")) throw Error("Declared executables differ from the exact profile and service bindings");
  exact("bin/", executables, "Executable");
  const kernels = pkg.profiles.length ? [KERNEL, ...(pkg.profiles.includes("general_pec_modes") ? MODE_KERNELS : [])] : [];
  if (present.has(SETUP_KERNEL) && pkg.allow_local && pkg.profiles.some(profile => profile !== "frozen_copper")) kernels.push(SETUP_KERNEL);
  if (services.includes(UNIT_CELL_WORKER)) kernels.push(UNIT_CELL_KERNEL);
  exact("kernels/", kernels, "Kernel");
  exact("profiles/", pkg.profiles.includes("frozen_copper") ? FROZEN : [], "Frozen profile");
  exact("receipts/", [SOURCE_IDENTITY, ACCEPTANCE], "Receipt");
  if (files.some(file => file.startsWith("bindings/") && file !== BINDINGS)) throw Error("Only the declared service binding file is admitted");
  for (const file of [LAUNCHER, ...(present.has(STATIC_EXPORT) ? ["web/index.html", STATIC_EXPORT] : WEB)]) if (!present.has(file)) throw Error(`Required suite payload missing: ${file}`);
  const notices = files.filter(file => file.startsWith("notices/"));
  if (!notices.length || !notices.every(file => /^notices\/[A-Za-z0-9_-][A-Za-z0-9_.-]*\.(txt|md)$/.test(file))) {
    throw Error("Third-party notices are required as flat text files");
  }
  // Declared resources are exactly the files under resource roots, each for a bound service.
  const resources = files.filter(file => RESOURCE_ROOTS.has(file.split("/")[0])).sort();
  if ([...pkg.resources].sort().join("\n") !== resources.join("\n")) throw Error("Declared suite resources differ from the packaged resource roster");
  for (const file of resources) {
    const owner = RESOURCE_ROOTS.get(file.split("/")[0])!;
    if (owner && !bound.has(owner) && !(owner === "whole_device_profile" && bound.has("suite_prepared_families"))) throw Error(`Suite resource has no bound service: ${file}`);
    if (REFUSED_RESOURCE.test(file) || REFUSED_BOARD_RESOURCE.test(file)) throw Error(`Suite resource type is not admitted: ${file}`);
  }
  if (bound.has("geometry_profile")) {
    const actual = resources.filter(file => file.startsWith("geometry/"));
    const expected = geometryWorkerFiles.map(file => `geometry/python/${file}`).sort();
    if (actual.join("\n") !== expected.join("\n")) throw Error("Geometry worker file roster differs");
  }
  const learning = resources.filter(file => file.startsWith("learning/"));
  if (learning.length && learning.join() !== LEARNING_CATALOG) throw Error(`Learning resources must be exactly ${LEARNING_CATALOG}`);
  if ((pkg.learning !== null) !== (learning.length > 0)) throw Error("Suite learning binding and catalog differ");
  for (const file of files) {
    const top = file.includes("/") ? file.slice(0, file.indexOf("/")) : "";
    if (top ? !ROOTS.has(top) && !RESOURCE_ROOTS.has(top) : file !== LAUNCHER) throw Error(`Suite payload location is not admitted: ${file}`);
    if (top === "web" && !WEB_TYPES.has(path.posix.extname(file).toLowerCase())) throw Error(`Suite web asset type is not admitted: ${file}`);
  }
  return executables;
}
/** The original static frontend is additive; old WASM packages keep their exact contract. */
export function checkSuiteStaticExport(value: unknown, roster: ReadonlySet<string>): void {
  if (!isRecord(value) || Object.keys(value).sort().join() !== "files,routes,schema" || value.schema !== "metaclaw.static-export/1"
      || !Array.isArray(value.files) || !value.files.length || value.files.length > 2048 || !isRecord(value.routes)) throw Error("Static export declaration differs");
  const files = new Set<string>();
  for (const name of value.files) {
    if (!suiteRelative(name) || name === "STATIC_EXPORT.json" || !WEB_TYPES.has(path.posix.extname(name)) || files.has(name) || !roster.has(`web/${name}`)) throw Error("Static export file invalid or absent");
    files.add(name);
  }
  const actual = [...roster].filter(name => name.startsWith("web/") && name !== STATIC_EXPORT);
  if (files.size !== actual.length || actual.some(name => !files.has(name.slice(4)))) throw Error("Static export roster differs");
  if (value.routes["/"] !== "index.html" || Object.keys(value.routes).length > 4096) throw Error("Static export root differs");
  for (const [route, file] of Object.entries(value.routes)) {
    const segment = route.slice(1).replace(/\/$/, "");
    if (!route.startsWith("/") || (segment && !suiteRelative(segment)) || route === "/api" || route.startsWith("/api/")
        || typeof file !== "string" || !file.endsWith(".html") || !files.has(file)) throw Error("Static export route invalid or absent");
  }
}
function roots(options: SuiteStageOptions): { stageRoot: string; finalRoot: string } {
  if (!isRecord(options) || "enabled" in options) throw Error("Suite activation comes only from the package acceptance receipt");
  if (typeof options.stageRoot !== "string" || typeof options.finalRoot !== "string" || !path.isAbsolute(options.stageRoot)
      || !path.isAbsolute(options.finalRoot)) throw Error("Suite staging and final roots must be absolute");
  if (options.installedAt !== undefined && !(options.installedAt instanceof Date && Number.isFinite(options.installedAt.getTime()))) {
    throw Error("Invalid suite installation time");
  }
  const stageRoot = path.resolve(options.stageRoot), finalRoot = path.resolve(options.finalRoot);
  const within = (child: string, parent: string): boolean => {
    const relative = path.relative(parent, child);
    return !relative || (relative !== ".." && !relative.startsWith(`..${path.sep}`) && !path.isAbsolute(relative));
  };
  if (within(stageRoot, finalRoot) || within(finalRoot, stageRoot)) throw Error("Suite staging root must be separate from the final installation");
  plainTree(stageRoot); plainTree(path.dirname(finalRoot));
  if (!fs.existsSync(stageRoot) || !fs.lstatSync(stageRoot).isDirectory()) throw Error("Suite staging root must be an existing directory");
  return { stageRoot, finalRoot };
}
function verifyTree(slot: string, expected: ReadonlyMap<string, number>): void {
  let seen = 0;
  const visit = (relative: string): void => {
    for (const name of fs.readdirSync(relative ? path.join(slot, ...relative.split("/")) : slot)) {
      const member = relative ? `${relative}/${name}` : name, info = fs.lstatSync(path.join(slot, ...member.split("/")));
      if (info.isSymbolicLink()) throw Error(`Linked suite member: ${member}`);
      if (info.isDirectory()) visit(member);
      else if (info.isFile() && expected.get(member) === info.size) seen++;
      else throw Error(`Unlisted or altered suite member: ${member}`);
    }
  };
  visit("");
  if (seen !== expected.size) throw Error("Suite payload roster differs after extraction");
}

/**
 * Installer hook, called before promotion. Without a package (or with an empty
 * one) nothing is touched and the previous behavior is unchanged. Otherwise the
 * complete package is checked before a new `<stage>/metaclaw-suite` is created;
 * any later failure removes only that new child.
 */
export function stageSuitePackage(archive: Buffer | undefined, options: SuiteStageOptions): SuiteStaged | null {
  if (archive === undefined || archive.length === 0) return null;
  const { stageRoot, finalRoot } = roots(options);
  const zip = entries(archive);
  const declaration = zip.get(PACKAGE);
  if (!declaration) throw Error(`Suite archive lacks ${PACKAGE}`);
  const pkg = checkSuitePackage(json(content(archive, declaration), "Suite package declaration", PACKAGE_MAX));
  if (options.expectedVersion !== undefined && pkg.version !== options.expectedVersion) {
    throw Error(`Suite package version ${pkg.version} differs from the expected ${options.expectedVersion}`);
  }
  const expected = new Map(pkg.files.map(file => [file.path, file.bytes]));
  if (zip.size !== expected.size + 1) throw Error("Suite archive roster differs from its declaration");
  for (const [name, entry] of zip) {
    if (name !== PACKAGE && expected.get(name) !== entry.size) throw Error(`Suite archive member is undeclared or has different bytes: ${name}`);
  }
  const roster = new Set(expected.keys());
  const staticExport = zip.get(STATIC_EXPORT);
  if (staticExport) checkSuiteStaticExport(json(content(archive, staticExport), "Static export", 1024 * 1024), roster);
  const bindings = zip.get(BINDINGS);
  const bindingValue = bindings ? json(content(archive, bindings), "Suite service bindings", BINDINGS_MAX) : {};
  const services = bindings ? checkSuiteBindings(bindingValue, roster) : [];
  const executables = checkRoster(pkg, services, new Set(Object.keys(bindingValue)));
  if ("geometry_profile" in bindingValue && "board_profile" in bindingValue) {
    const catalogue = "python/metaclaw_core/materials/catalogue.json";
    const board = zip.get(`board/${catalogue}`);
    const geometry = zip.get(`geometry/${catalogue}`)!;
    if (!board || board.size > BINDINGS_MAX || geometry.size > BINDINGS_MAX
        || !content(archive, board).equals(content(archive, geometry))) {
      throw Error("Packaged Board and Geometry must use the same material catalogue");
    }
  }
  const source = json(content(archive, zip.get(SOURCE_IDENTITY)!), "Source identity", EVIDENCE_MAX);
  const acceptance = json(content(archive, zip.get(ACCEPTANCE)!), "Acceptance receipt", EVIDENCE_MAX);
  if (typeof source.schema !== "string" || typeof acceptance.schema !== "string" || !source.schema || source.schema === acceptance.schema) {
    throw Error("Source identity and acceptance receipts must be distinct documents");
  }
  const enabled = pkg.activation === "accepted";
  if (enabled && (acceptance.accepted !== true || acceptance.version !== pkg.version)) {
    throw Error("Suite activation requires an acceptance receipt that explicitly accepts this version");
  }
  expected.set(PACKAGE, declaration.size);
  const slot = path.join(stageRoot, SUITE_SLOT), finalSlot = path.join(finalRoot, SUITE_SLOT);
  fs.mkdirSync(slot); // New child only: an existing entry, including a link, refuses here.
  try {
    const made = new Set<string>();
    let bytes = 0;
    for (const [name, entry] of zip) {
      const parts = name.split("/");
      for (let depth = 1; depth < parts.length; depth++) {
        const directory = parts.slice(0, depth).join("/");
        if (!made.has(directory)) { fs.mkdirSync(path.join(slot, ...parts.slice(0, depth))); made.add(directory); }
      }
      fs.writeFileSync(path.join(slot, ...parts), content(archive, entry), { flag: "wx" });
      bytes += entry.size;
    }
    verifyTree(slot, expected);
    const receipt = {
      schema: SUITE_INSTALL_SCHEMA, product: "MetaClaw", version: pkg.version,
      installed_at_utc: (options.installedAt ?? new Date()).toISOString(), slot: finalSlot, enabled,
      profiles: pkg.profiles, allow_local: pkg.allow_local, allow_remote: pkg.allow_remote, payload: [...expected.keys()].sort(),
    };
    const encoded = Buffer.from(`${JSON.stringify(receipt, null, 2)}\n`, "utf8");
    if (encoded.length > RECEIPT_MAX) throw Error("Suite installation receipt exceeds the launcher bound");
    fs.writeFileSync(path.join(slot, RECEIPT), encoded, { flag: "wx" });
    return { slot, finalSlot, relativeSlot: SUITE_SLOT, receipt: path.join(slot, RECEIPT), version: pkg.version, profiles: pkg.profiles,
      staticWindowsCrt: isRecord(source.windows_linkage) && source.windows_linkage.target === "x86_64-pc-windows-msvc" && source.windows_linkage.crt === "static",
      allowLocal: pkg.allow_local, allowRemote: pkg.allow_remote, enabled, executables, resources: [...pkg.resources].sort(),
      files: expected.size, bytes };
  } catch (error) {
    plainTree(slot);
    fs.rmSync(slot, { recursive: true, force: true });
    throw error;
  }
}

/** Bundled form used by the online installer; an absent archive is no suite. */
export function stageBundledSuite(bundle: string, options: SuiteStageOptions): SuiteStaged | null {
  const archive = path.join(path.resolve(bundle), SUITE_ARCHIVE_NAME);
  if (!fs.existsSync(archive)) return null;
  return stageSuitePackage(readSuiteArchive(archive), options);
}

/** Version-bound chunk roster: exact names, lengths, pins and URLs under
 * https://metahz.ai/runtime-suite/<version>/; no other origin, path or field. */
export function checkSuiteDownload(value: unknown): SuiteDownload {
  if (!isRecord(value) || Object.keys(value).sort().join() !== "archive,chunk_bytes,chunks,product,schema,version") {
    throw Error("Suite download descriptor fields differ");
  }
  const v = value as SuiteDownload;
  if (v.schema !== SUITE_DOWNLOAD_SCHEMA || v.product !== "MetaClaw" || typeof v.version !== "string"
      || !/^[A-Za-z0-9][A-Za-z0-9._-]{0,79}$/.test(v.version)) throw Error("Suite download identity differs");
  const archive = v.archive as unknown;
  if (!isRecord(archive) || Object.keys(archive).sort().join() !== "bytes,name" || archive.name !== SUITE_ARCHIVE_NAME
      || !Number.isSafeInteger(archive.bytes) || (archive.bytes as number) < 22 || (archive.bytes as number) > SUITE_ARCHIVE_MAX_BYTES) {
    throw Error("Suite download archive declaration differs");
  }
  if (!Number.isSafeInteger(v.chunk_bytes) || v.chunk_bytes < SUITE_CHUNK_MIN_BYTES || v.chunk_bytes > SUITE_CHUNK_MAX_BYTES) {
    throw Error("Suite chunk size must be between 1 KiB and 8 MiB");
  }
  const count = Math.ceil(v.archive.bytes / v.chunk_bytes);
  if (!Array.isArray(v.chunks) || count > SUITE_MAX_CHUNKS || v.chunks.length !== count) throw Error("Suite chunk roster differs from the archive length");
  const base = `${SUITE_DOWNLOAD_ORIGIN}/runtime-suite/${v.version}/`, names = new Set<string>();
  let total = 0;
  (v.chunks as unknown[]).forEach((chunk, index) => {
    if (!isRecord(chunk) || Object.keys(chunk).sort().join() !== "bytes,name,sha256,url") throw Error(`Suite chunk ${index} fields differ`);
    if (typeof chunk.name !== "string" || names.has(chunk.name.toLowerCase())) throw Error(`Duplicate or invalid suite chunk name: ${String(chunk.name)}`);
    names.add(chunk.name.toLowerCase());
    const name = `${SUITE_ARCHIVE_NAME}.part-${String(index).padStart(3, "0")}`;
    if (chunk.name !== name) throw Error(`Suite chunk ${index} must be named ${name}`);
    if (chunk.bytes !== (index < count - 1 ? v.chunk_bytes : v.archive.bytes - v.chunk_bytes * (count - 1))) throw Error(`Suite chunk length differs: ${name}`);
    if (typeof chunk.sha256 !== "string" || !/^[a-f0-9]{64}$/.test(chunk.sha256)) throw Error(`Suite chunk pin is invalid: ${name}`);
    if (chunk.url !== base + name) throw Error(`Suite chunk must be served from ${base}: ${name}`);
    const url = new URL(chunk.url);
    if (url.href !== chunk.url || url.origin !== SUITE_DOWNLOAD_ORIGIN || url.username || url.password || url.port || url.search || url.hash) {
      throw Error(`Suite chunk must be served from ${base}: ${name}`);
    }
    total += chunk.bytes as number;
  });
  if (total !== v.archive.bytes) throw Error("Suite chunk lengths differ from the archive length");
  return v;
}
export function readSuiteDownload(file: string): SuiteDownload {
  if (!path.isAbsolute(file)) throw Error("Suite download descriptor requires an absolute path");
  plainTree(path.dirname(file));
  const info = fs.lstatSync(file);
  if (!info.isFile() || info.isSymbolicLink() || !info.size || info.size > DOWNLOAD_MAX) throw Error("Invalid suite download descriptor");
  return checkSuiteDownload(json(fs.readFileSync(file), "Suite download descriptor", DOWNLOAD_MAX));
}

/**
 * Installer entry for every suite source. No bundled source keeps the old
 * behavior; an embedded archive uses the existing path; a descriptor downloads
 * each pinned chunk through the existing download helper (HTTPS, cache by
 * SHA-256, byte bound, offline policy), reassembles the archive in a new
 * `<stage>/.suite-download` and stages it only after the complete archive,
 * package, acceptance and exact version checks pass. Success removes that
 * assembly; failure keeps it with `suite-download.log`. A declared download
 * that cannot be completed refuses installation; it never falls back.
 */
export async function stageBundledSuiteDelivery(bundle: string, options: SuiteDeliveryOptions): Promise<SuiteStaged | null> {
  const { cache, offline, ...stageOptions } = options;
  const root = path.resolve(bundle), descriptorFile = path.join(root, SUITE_DOWNLOAD_NAME);
  const embedded = fs.existsSync(path.join(root, SUITE_ARCHIVE_NAME));
  if (!fs.existsSync(descriptorFile)) {
    const staged = stageBundledSuite(root, stageOptions);
    return staged ? { ...staged, delivery: "embedded" as const } : null;
  }
  if (embedded) throw Error("Choose one suite source: the embedded archive or the download descriptor");
  if (typeof offline !== "boolean" || typeof cache !== "string" || !path.isAbsolute(cache)) {
    throw Error("Suite download requires an absolute download cache and an explicit network policy");
  }
  const descriptor = readSuiteDownload(descriptorFile);
  const { stageRoot } = roots(stageOptions);
  const work = path.join(stageRoot, DOWNLOAD_WORK);
  fs.mkdirSync(work); // New child only; an earlier attempt's assembly is never reused.
  const logFile = path.join(work, "suite-download.log");
  const log = (entry: Record<string, unknown>): void => fs.appendFileSync(logFile, `${JSON.stringify({ at: new Date().toISOString(), ...entry })}\n`);
  let current: string | null = null;
  try {
    log({ event: "start", version: descriptor.version, chunks: descriptor.chunks.length, bytes: descriptor.archive.bytes, offline });
    const assembled = path.join(work, SUITE_ARCHIVE_NAME);
    const fd = fs.openSync(assembled, "wx");
    try {
      for (const chunk of descriptor.chunks) {
        current = chunk.name;
        const cached = fs.existsSync(path.join(cache, chunk.sha256));
        let file: string;
        try {
          file = await download({ url: chunk.url, sha256: chunk.sha256, maxBytes: chunk.bytes }, cache, { offline });
        } catch (error) {
          throw Error(`Suite chunk ${chunk.name} unavailable: ${error instanceof Error ? error.message : String(error)}`);
        }
        const bytes = fs.readFileSync(file);
        if (bytes.length !== chunk.bytes) throw Error(`Suite chunk length differs: ${chunk.name}`);
        fs.writeFileSync(fd, bytes);
        log({ event: "chunk", name: chunk.name, bytes: chunk.bytes, source: cached ? "cache" : "network" });
      }
    } finally {
      fs.closeSync(fd);
    }
    current = null;
    const archive = readSuiteArchive(assembled);
    if (archive.length !== descriptor.archive.bytes) throw Error("Reassembled suite archive length differs from its descriptor");
    const staged = stageSuitePackage(archive, { ...stageOptions, expectedVersion: descriptor.version });
    if (!staged) throw Error("Suite download produced no package");
    plainTree(work);
    fs.rmSync(work, { recursive: true, force: true });
    return { ...staged, delivery: "download" as const };
  } catch (error) {
    try { log({ event: "failed", chunk: current, error: error instanceof Error ? error.message : String(error) }); } catch { /* keep the original error */ }
    throw error;
  }
}

/** Installed metadata (version.yaml `suite`). `entryReady` is the signal the
 * product entry uses: an accepted suite is installed at `launcher`; otherwise
 * the existing default entry remains the only product route. */
export function suiteInstallationMetadata(staged: SuiteStaged) {
  return {
    schema: SUITE_INSTALL_SCHEMA, version: staged.version, relativeSlot: staged.relativeSlot,
    receipt: `${staged.relativeSlot}/${RECEIPT}`, launcher: `${staged.relativeSlot}/${LAUNCHER}`,
    enabled: staged.enabled, activation: staged.enabled ? "accepted" : "inactive_acceptance_testing_only",
    entryReady: staged.enabled, delivery: staged.delivery ?? "embedded",
    profiles: staged.profiles, allowLocal: staged.allowLocal, allowRemote: staged.allowRemote,
    executables: staged.executables, resources: staged.resources, files: staged.files, bytes: staged.bytes,
  };
}
