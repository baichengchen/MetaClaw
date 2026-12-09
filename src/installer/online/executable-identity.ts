/** Preserve Windows service identity only for unchanged, package-owned images. */
import fs from "node:fs";
import path from "node:path";
import { plainTree } from "./download.js";
import { checkSuiteBindings, checkSuitePackage, requiredSuiteExecutables, SUITE_FILE_MAX_BYTES, SUITE_SLOT } from "./suite.js";

const PACKAGE_MAX = 256 * 1024;
const BINDINGS_MAX = 65536;
const CHUNK_BYTES = 64 * 1024;

function regular(file: string, maximum: number): fs.BigIntStats {
  plainTree(path.dirname(file));
  const stat = fs.lstatSync(file, { bigint: true });
  if (!stat.isFile() || stat.isSymbolicLink() || stat.nlink !== 1n || stat.size < 0n || stat.size > BigInt(maximum)) {
    throw Error(`Suite executable identity requires a bounded plain single-link file: ${file}`);
  }
  return stat;
}

function sameIdentity(a: fs.BigIntStats, b: fs.BigIntStats): boolean {
  return a.dev === b.dev && a.ino === b.ino && a.size === b.size && a.nlink === b.nlink
    && a.mtimeNs === b.mtimeNs && a.ctimeNs === b.ctimeNs;
}

function unchanged(file: string, before: fs.BigIntStats, maximum: number): void {
  if (!sameIdentity(before, regular(file, maximum))) throw Error(`Suite executable identity source changed: ${file}`);
}

function json(file: string, maximum: number): unknown {
  const before = regular(file, maximum), bytes = fs.readFileSync(file);
  unchanged(file, before, maximum);
  if (BigInt(bytes.length) !== before.size) throw Error("Suite identity metadata changed during capture");
  return JSON.parse(bytes.toString("utf8")) as unknown;
}

/** Complete bounded comparison; descriptors and path identities must stay fixed. */
function equalBytes(a: string, b: string, sa: fs.BigIntStats, sb: fs.BigIntStats): boolean {
  const fa = fs.openSync(a, "r");
  let fb: number | undefined;
  try {
    fb = fs.openSync(b, "r");
    if (!sameIdentity(sa, fs.fstatSync(fa, { bigint: true })) || !sameIdentity(sb, fs.fstatSync(fb, { bigint: true }))) {
      throw Error("Suite executable identity changed before comparison");
    }
    let equal = sa.size === sb.size;
    if (equal) {
      const left = Buffer.alloc(CHUNK_BYTES), right = Buffer.alloc(CHUNK_BYTES);
      for (let offset = 0; offset < Number(sa.size); offset += CHUNK_BYTES) {
        const count = Math.min(CHUNK_BYTES, Number(sa.size) - offset);
        if (fs.readSync(fa, left, 0, count, offset) !== count || fs.readSync(fb, right, 0, count, offset) !== count) {
          throw Error("Suite executable identity comparison was truncated");
        }
        if (!left.subarray(0, count).equals(right.subarray(0, count))) equal = false;
      }
    }
    if (!sameIdentity(sa, fs.fstatSync(fa, { bigint: true })) || !sameIdentity(sb, fs.fstatSync(fb, { bigint: true }))) {
      throw Error("Suite executable identity changed during comparison");
    }
    unchanged(a, sa, SUITE_FILE_MAX_BYTES); unchanged(b, sb, SUITE_FILE_MAX_BYTES);
    return equal;
  } finally { if (fb !== undefined) fs.closeSync(fb); fs.closeSync(fa); }
}

/** Called before any installation rename. CopyFile preserves exact FILETIME;
 * Date/utimes conversion cannot preserve its sub-millisecond identity. */
export function preserveUnchangedSuiteExecutableIdentity(stage: string, destination: string): string[] {
  if (process.platform !== "win32") return [];
  const proposed = path.join(stage, SUITE_SLOT), prior = path.join(destination, SUITE_SLOT);
  if (!fs.existsSync(proposed) || !fs.existsSync(prior)) return [];
  plainTree(proposed); plainTree(prior);
  const pkg = checkSuitePackage(json(path.join(proposed, "SUITE_PACKAGE.json"), PACKAGE_MAX));
  const roster = new Map(pkg.files.map(file => [file.path, file.bytes]));
  const bindingFile = "bindings/suite-services.json";
  const services = checkSuiteBindings(roster.has(bindingFile) ? json(path.join(proposed, bindingFile), BINDINGS_MAX) : {}, new Set(roster.keys()));
  const executables = requiredSuiteExecutables(pkg, services);
  if ([...pkg.executables].sort().join("\n") !== executables.join("\n")) throw Error("Suite executable identity roster differs");
  const preserved: string[] = [];
  for (const relative of executables) {
    if (!/^bin\/[A-Za-z0-9_-]+\.exe$/.test(relative) || !roster.has(relative)) throw Error("Suite executable identity is not package-owned");
    const source = path.join(prior, relative), target = path.join(proposed, relative);
    const staged = regular(target, SUITE_FILE_MAX_BYTES);
    if (staged.size <= 0n || staged.size !== BigInt(roster.get(relative)!)) throw Error("Suite executable identity declared size differs");
    // Only ENOENT is absence; access errors and linked/dangling entries refuse.
    let installed: fs.BigIntStats;
    try { installed = regular(source, SUITE_FILE_MAX_BYTES); }
    catch (error) { if ((error as NodeJS.ErrnoException).code === "ENOENT") continue; throw error; }
    if (!equalBytes(source, target, installed, staged)) continue;
    fs.copyFileSync(source, target);
    unchanged(source, installed, SUITE_FILE_MAX_BYTES);
    const copied = regular(target, SUITE_FILE_MAX_BYTES);
    if (copied.mtimeNs !== installed.mtimeNs || !equalBytes(source, target, installed, copied)) {
      throw Error("Suite executable identity copy did not preserve exact bytes and mtimeNs");
    }
    preserved.push(relative);
  }
  return preserved;
}
