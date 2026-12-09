/** HFSS worker registration, including older hfss-runtime installations. */
import fs from "node:fs";
import os from "node:os";
import path from "node:path";
import { createHash, randomUUID } from "node:crypto";
import { dumps } from "../utils/yaml-codec.mjs";
import { ownedMetadataExists, ownedMetadataPath, readOwnedMetadata } from "./owned-metadata.js";
import { fileSha256, plainDirectoryTree } from "./managed-python.js";

const SHA = /^[a-f0-9]{64}$/;
const ROOT_KEYS = ["aedt_root", "ansys_root", "program_data_root", "program_files_root", "program_files_x86_root", "user_root", "windows_root"];
export type HfssDescriptor = {
  schema: "metaclaw.hfss-managed-runtime-descriptor/1" | "metaclaw.hfss-managed-runtime-descriptor/2";
  profile_manifest_format?: "json/1" | "yaml/2";
  license_branch: "canonical_design_solve_grpc";
  profile_root: string;
  profile_manifest_sha256: string;
  profile_manifest_byte_count: number;
  host_roots: Record<string, string>;
};

export function validateHfssDescriptor(value: unknown): HfssDescriptor {
  const d = value as HfssDescriptor;
  const keys = ["schema", "license_branch", "profile_root", "profile_manifest_sha256", "profile_manifest_byte_count", "host_roots"];
  if (d?.schema === "metaclaw.hfss-managed-runtime-descriptor/2") keys.push("profile_manifest_format");
  if (!d || Object.keys(d).sort().join() !== keys.sort().join() || !["metaclaw.hfss-managed-runtime-descriptor/1", "metaclaw.hfss-managed-runtime-descriptor/2"].includes(d.schema) ||
      (d.schema.endsWith("/2") && !["json/1", "yaml/2"].includes(d.profile_manifest_format ?? "")) ||
      d.license_branch !== "canonical_design_solve_grpc" || typeof d.profile_root !== "string" ||
      !path.win32.isAbsolute(d.profile_root) || /[\x00-\x1f]/.test(d.profile_root) || !SHA.test(d.profile_manifest_sha256) ||
      !Number.isSafeInteger(d.profile_manifest_byte_count) || d.profile_manifest_byte_count <= 0 || d.profile_manifest_byte_count > 64 * 1024 ** 2 ||
      !d.host_roots || Object.keys(d.host_roots).sort().join() !== ROOT_KEYS.join() ||
      !Object.values(d.host_roots).every((v) => typeof v === "string" && path.win32.isAbsolute(v) && !/[\x00-\x1f]/.test(v))) {
    throw new Error("Invalid canonical managed HFSS descriptor.");
  }
  return d;
}

/** Read-only legacy registration verifier. Matches Python json.dumps(sort_keys=True,separators=(',',':'),ensure_ascii=True). */
export function canonicalDescriptorJson(value: HfssDescriptor): string {
  const d = validateHfssDescriptor(value);
  if (!d.schema.endsWith("/1")) throw new Error("Legacy descriptor encoding only accepts version 1.");
  const sorted = Object.fromEntries(Object.keys(d).sort().map((key) => [key, key === "host_roots"
    ? Object.fromEntries(Object.entries(d.host_roots).sort(([a], [b]) => a < b ? -1 : a > b ? 1 : 0))
    : d[key as keyof HfssDescriptor]]));
  return JSON.stringify(sorted).replace(/[\u007f-\uffff]/g, (c) => `\\u${c.charCodeAt(0).toString(16).padStart(4, "0")}`);
}

export const DESCRIPTOR_ENCODING = "metaclaw.yaml-data/1;sorted-keys;indent=2";
export function canonicalDescriptorYaml(value: HfssDescriptor): string {
  const descriptor = validateHfssDescriptor(value);
  if (!descriptor.schema.endsWith("/2")) throw new Error("New registration requires descriptor version 2.");
  return dumps(descriptor, { sortKeys: true, indent: 2 });
}
export function profileManifestPath(descriptor: HfssDescriptor): string {
  validateHfssDescriptor(descriptor);
  return path.join(descriptor.profile_root, descriptor.profile_manifest_format === "yaml/2"
    ? "metaclaw-hfss-profile.yaml" : "metaclaw-hfss-profile.json");
}
function validateRegistration(filename: string): void {
  const record = readOwnedMetadata(filename);
  const yaml = filename.endsWith(".yaml");
  const keys = yaml ? "descriptor,descriptorEncoding,descriptorSha256,schema" : "descriptor,descriptorSha256,schema";
  if (Object.keys(record).sort().join() !== keys || record.schema !== `metaclaw.hfss-runtime-registration/${yaml ? 2 : 1}` ||
      (yaml && record.descriptorEncoding !== DESCRIPTOR_ENCODING) ||
      createHash("sha256").update(yaml ? canonicalDescriptorYaml(record.descriptor as HfssDescriptor)
        : canonicalDescriptorJson(record.descriptor as HfssDescriptor)).digest("hex") !== record.descriptorSha256) {
    throw new Error("Existing HFSS registration failed integrity; refusing to overwrite it.");
  }
}
export function registerManagedHfss(installation: string, descriptor: HfssDescriptor): string {
  validateHfssDescriptor(descriptor);
  const owners = ["python-runtime", "hfss-runtime"].map(name => path.join(path.resolve(installation), name));
  if (!owners.includes(path.dirname(path.resolve(descriptor.profile_root))) || !/^[a-f0-9]{16}$/.test(path.basename(descriptor.profile_root))) {
    throw new Error("HFSS dependencies must belong to this installation's Python directory.");
  }
  plainDirectoryTree(descriptor.profile_root);
  const profileManifest = profileManifestPath(descriptor);
  if (fs.lstatSync(profileManifest).size !== descriptor.profile_manifest_byte_count || fileSha256(profileManifest) !== descriptor.profile_manifest_sha256) {
    throw new Error("Qualified HFSS profile manifest changed before registration.");
  }
  const directory = path.join(path.resolve(installation), ".metaclaw", "hfss");
  plainDirectoryTree(directory); fs.mkdirSync(directory, { recursive: true });
  const target = path.join(directory, "runtime-registration.yaml");
  const previous = ownedMetadataPath(directory, "runtime-registration");
  let previousHash: string | null = null;
  if (ownedMetadataExists(previous)) {
    validateRegistration(previous);
    previousHash = fileSha256(previous);
  }
  // A retained v1 descriptor is a read-only input. A new envelope explicitly
  // versions its unchanged profile identity without rewriting that profile.
  const current: HfssDescriptor = descriptor.schema.endsWith("/1")
    ? { ...descriptor, schema: "metaclaw.hfss-managed-runtime-descriptor/2", profile_manifest_format: "json/1" } : descriptor;
  const record = { schema: "metaclaw.hfss-runtime-registration/2", descriptor: current,
    descriptorEncoding: DESCRIPTOR_ENCODING,
    descriptorSha256: createHash("sha256").update(canonicalDescriptorYaml(current)).digest("hex") };
  const temporary = path.join(directory, `.registration-${randomUUID()}.yaml`);
  const fd = fs.openSync(temporary, "wx", 0o600);
  try { fs.writeFileSync(fd, dumps(record)); fs.fsyncSync(fd); } finally { fs.closeSync(fd); }
  try {
    plainDirectoryTree(directory);
    if (previousHash === null ? ownedMetadataExists(previous) : !ownedMetadataExists(previous) || fileSha256(previous) !== previousHash) {
      throw new Error("HFSS registration changed concurrently.");
    }
    if (previous !== target && ownedMetadataExists(target)) throw new Error("HFSS registration changed concurrently.");
    fs.renameSync(temporary, target);
  } finally { if (fs.existsSync(temporary)) fs.unlinkSync(temporary); }
  return target;
}

export function defaultHfssHostRoots(aedtRoot?: string, env: NodeJS.ProcessEnv = process.env): Record<string, string> {
  const windows = env.SYSTEMROOT || env.WINDIR || "C:\\Windows";
  const programFiles = env.ProgramW6432 || env.ProgramFiles || "C:\\Program Files";
  const roots = { windows_root: windows, user_root: env.USERPROFILE || os.homedir(),
    program_data_root: env.ProgramData || "C:\\ProgramData", program_files_root: programFiles,
    program_files_x86_root: env["ProgramFiles(x86)"] || "C:\\Program Files (x86)",
    aedt_root: aedtRoot ?? path.join(programFiles, "AnsysEM", "v242", "Win64"), ansys_root: path.join(programFiles, "ANSYS Inc", "v242") };
  return roots;
}
