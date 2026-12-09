import fs from "node:fs";
import { isDeepStrictEqual } from "node:util";
import { ownedMetadataExists, ownedMetadataPath, readOwnedMetadata } from "../owned-metadata.js";
import path from "node:path";
import { plainTree } from "./download.js";
import { UNIFIED_PYTHON_PATH } from "../unified-python.js";

export const PRIVATE_PYTHON_PATH = UNIFIED_PYTHON_PATH;

function overlaps(left: string, right: string): boolean {
  const relative = path.relative(path.resolve(left), path.resolve(right));
  return relative === "" || (!path.isAbsolute(relative) && relative !== ".." && !relative.startsWith(".." + path.sep));
}

/** External reuse never makes the source a staging, destination or cache tree. */
export function validateReusePaths(source: string, destination: string, cache: string): string {
  if (!source || !path.isAbsolute(source) || /[\0\r\n]/.test(source)) throw new Error("Dependency reuse requires an absolute installation directory");
  const root = path.resolve(source);
  for (const target of [destination, cache]) {
    if (overlaps(root, target) || overlaps(target, root)) throw new Error("Dependency source overlaps installation destination or download cache");
  }
  plainTree(root);
  if (!fs.existsSync(root) || !fs.lstatSync(root).isDirectory()) throw new Error("Dependency source installation is missing");
  return root;
}

/** Resolve the production reuse branch before any runtime download or pip call. */
export function selectReusablePython(destination: string, lockHash: string, pins: unknown,
  options: { offline: boolean; source?: string; cache: string }): { root: string; sourceInstallation: string } | null {
  if (typeof options.offline !== "boolean") throw new Error("Explicit offline policy required");
  const source = options.source === undefined ? path.resolve(destination)
    : validateReusePaths(options.source, destination, options.cache);
  const root = reusablePython(source, lockHash, pins);
  if (!root && options.source !== undefined) throw new Error("Explicit dependency source does not match the qualified interpreter, selected dependency lock and runtime pins");
  if (!root && options.offline) throw new Error("Offline installation requires a qualified reusable Python environment; pip and network fallback are disabled");
  return root ? { root, sourceInstallation: source } : null;
}

/** Reuse only an installed private environment with the exact unchanged inputs. */
export function reusablePython(directory: string, lockHash: string, pins: unknown): string | null {
  if (!/^[a-f0-9]{64}$/.test(lockHash)) throw new Error("Invalid dependency lock hash");
  plainTree(directory);
  const marker = ownedMetadataPath(directory, "version");
  if (!ownedMetadataExists(marker)) return null;
  const stat = fs.lstatSync(marker);
  if (stat.isSymbolicLink() || !stat.isFile() || stat.size > 65536) throw new Error("Invalid installed version metadata");
  const metadata = readOwnedMetadata(marker) as { schema?: string; distribution?: string; managedPython?: Record<string, unknown>; onlineDownloads?: unknown };
  const expected = `python-runtime/${lockHash.slice(0, 16)}/python.exe`;
  if (metadata.schema !== "metaclaw.installation.v2" || metadata.distribution !== "online-exe"
    || metadata.managedPython?.version !== "3.11.7" || metadata.managedPython?.verified !== true
    || metadata.managedPython?.dependencyLockSha256 !== lockHash
    || metadata.managedPython?.relativeExecutable !== expected
    || !isDeepStrictEqual(metadata.onlineDownloads, pins)) return null;
  const root = path.join(directory, path.dirname(expected));
  plainTree(root);
  for (const name of ["python.exe", "python311._pth"]) {
    const file = path.join(root, name);
    if (!fs.existsSync(file)) return null;
    const item = fs.lstatSync(file);
    if (item.isSymbolicLink() || !item.isFile()) throw new Error("Linked private Python runtime");
  }
  if (fs.readFileSync(path.join(root, "python311._pth"), "utf8").replaceAll("\r\n", "\n") !== PRIVATE_PYTHON_PATH) return null;
  return root;
}

/** Copy immutable packages into preparation; never run pip against the old tree. */
export function copyPrivatePython(source: string, destination: string): void {
  plainTree(source); plainTree(path.dirname(destination));
  if (fs.existsSync(destination)) throw new Error("Private Python preparation already exists");
  // A previous unflagged Python probe may have added disposable caches after
  // qualification. Keep the bound manifest unchanged and retain declared files.
  const manifest = ownedMetadataPath(source, "metaclaw-hfss-profile");
  let declaredFiles: Set<string> | undefined;
  if (ownedMetadataExists(manifest)) {
    const stat = fs.lstatSync(manifest);
    if (!stat.isFile() || stat.isSymbolicLink() || stat.size > 64 * 1024 * 1024) throw new Error("Invalid reused Python profile manifest");
    const profile = readOwnedMetadata(manifest, 64 * 1024 * 1024);
    if (profile.schema !== (manifest.endsWith(".yaml") ? "metaclaw.hfss-managed-python-profile/2" : "metaclaw.hfss-managed-python-profile/1") || !profile.files
      || typeof profile.files !== "object" || Array.isArray(profile.files)
      || !Object.keys(profile.files).length || Object.keys(profile.files).length > 100000) {
      throw new Error("Invalid reused Python profile inventory");
    }
    declaredFiles = new Set(Object.keys(profile.files));
  }
  fs.cpSync(source, destination, {
    recursive: true, force: false, errorOnExist: true,
    filter: file => {
      const stat = fs.lstatSync(file);
      if (stat.isSymbolicLink() || (!stat.isDirectory() && !stat.isFile())) throw new Error("Linked private Python dependency");
      const relative = path.relative(source, file).replaceAll("\\", "/");
      if (stat.isFile() && declaredFiles && path.basename(path.dirname(file)) === "__pycache__"
        && file.endsWith(".pyc") && !declaredFiles.has(relative)) return false;
      return true;
    },
  });
}
