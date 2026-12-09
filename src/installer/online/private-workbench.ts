/** Optional private installed workbench; never changes the default launcher. */
import fs from "node:fs";
import path from "node:path";
import { plainTree } from "./download.js";

export const PRIVATE_WORKBENCH_MAX_BYTES = 32 * 1024 * 1024;
const maxFile = 25 * 1024 * 1024;
const maxManifest = 256 * 1024;
type Member = { path: string; bytes: number };

/** Snapshot an explicitly selected local sidecar before the normal transaction. */
export function readPrivateWorkbenchArchive(archive: string): Buffer {
  if (!path.isAbsolute(archive)) throw Error("Private workbench archive requires an absolute path");
  plainTree(path.dirname(archive));
  const before = fs.lstatSync(archive);
  if (!before.isFile() || before.isSymbolicLink() || before.size <= 0 || before.size > PRIVATE_WORKBENCH_MAX_BYTES) {
    throw Error("Invalid private workbench archive");
  }
  const bytes = fs.readFileSync(archive), after = fs.lstatSync(archive);
  plainTree(path.dirname(archive));
  if (!after.isFile() || after.isSymbolicLink() || before.ino !== after.ino || before.size !== after.size
      || before.mtimeMs !== after.mtimeMs || bytes.length !== before.size) throw Error("Private workbench archive changed during capture");
  return bytes;
}

export function permittedWorkbenchAsset(name: unknown): name is string {
  if (typeof name !== "string" || !name || /[\\:\x00-\x1f\x7f]/.test(name)
      || name.split("/").some(part => !part || part === "." || part === ".." || part.startsWith("."))) return false;
  if (["antenna.html", "antenna.txt", "favicon.svg", "frontend-release.yaml", "models/rayban_meta.glb"].includes(name)) return true;
  return (name.startsWith("_next/") || name.startsWith("dashboard/static/"))
    && [".js", ".css", ".txt", ".json", ".svg", ".woff", ".woff2", ".ttf", ".png", ".webp"].includes(path.posix.extname(name).toLowerCase());
}

export function validatePrivateWorkbench(directory: string, expectedPackageId?: string) {
  plainTree(directory);
  const manifestPath = path.join(directory, "manifest.json");
  const stat = fs.lstatSync(manifestPath);
  if (!stat.isFile() || stat.isSymbolicLink() || stat.size > maxManifest) throw Error("Invalid private workbench manifest file");
  const manifest = JSON.parse(fs.readFileSync(manifestPath, "utf8"));
  if (!manifest || typeof manifest !== "object" || Object.keys(manifest).sort().join() !== "files,package_id,schema"
      || manifest.schema !== "metaclaw.private-workbench/1" || typeof manifest.package_id !== "string"
      || !/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(manifest.package_id)
      || !Array.isArray(manifest.files) || !manifest.files.length || manifest.files.length > 2048) throw Error("Invalid private workbench manifest");
  if (expectedPackageId !== undefined && manifest.package_id !== expectedPackageId) throw Error("Private workbench package identity mismatch");
  const names = new Set<string>(); let bytes = 0;
  for (const member of manifest.files as Member[]) {
    if (!member || typeof member !== "object" || Object.keys(member).sort().join() !== "bytes,path"
        || !permittedWorkbenchAsset(member.path) || names.has(member.path.toLowerCase())
        || !Number.isSafeInteger(member.bytes) || member.bytes < 0 || member.bytes > maxFile) throw Error("Invalid private workbench member");
    names.add(member.path.toLowerCase()); bytes += member.bytes;
    const target = path.join(directory, ...member.path.split("/"));
    plainTree(path.dirname(target));
    const info = fs.lstatSync(target);
    if (!info.isFile() || info.isSymbolicLink() || info.size !== member.bytes) throw Error("Incomplete private workbench member");
  }
  if (!names.has("antenna.html") || bytes > PRIVATE_WORKBENCH_MAX_BYTES) throw Error("Incomplete or oversized private workbench");
  let actual = 0;
  function visit(relative: string) {
    for (const name of fs.readdirSync(path.join(directory, relative))) {
      const member = relative ? `${relative}/${name}` : name;
      const target = path.join(directory, member); plainTree(path.dirname(target));
      const info = fs.lstatSync(target);
      if (info.isSymbolicLink()) throw Error("Linked private workbench member");
      if (info.isDirectory()) visit(member);
      else if (info.isFile() && (member === "manifest.json" || names.has(member.toLowerCase()))) actual++;
      else throw Error("Unlisted private workbench member");
    }
  }
  visit("");
  if (actual !== names.size + 1) throw Error("Private workbench roster mismatch");
  return { packageId: manifest.package_id as string, files: names.size, bytes,
    relativeRoot: "application/private-workbench", enabledByDefault: false };
}
