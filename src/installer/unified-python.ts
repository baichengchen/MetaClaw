/** One application Python also supplies the HFSS worker's dependencies. */
import fs from "node:fs";
import { dumps, loads } from "../utils/yaml-codec.mjs";
import { ownedMetadataExists, ownedMetadataPath, readOwnedMetadata } from "./owned-metadata.js";
import path from "node:path";
import { spawnSync } from "node:child_process";
import { fileSha256, plainDirectoryTree } from "./managed-python.js";
import { defaultHfssHostRoots, validateHfssDescriptor, type HfssDescriptor } from "./managed-hfss.js";

export const UNIFIED_PYTHON_PATH = "python311.zip\n.\nLib/site-packages\nLib/site-packages/win32\nLib/site-packages/win32/lib\nLib/site-packages/Pythonwin\n../../python\n../../python/simulation\n";

/** Run after dependency installation is complete; no Ansys installation is needed. */
export function prepareUnifiedPython(installation: string, python: string, aedtRoot?: string, selectedLock?: string, mode: "full" | "wheel-records" = "full"): HfssDescriptor {
  const root = path.dirname(path.resolve(python));
  if (path.dirname(root) !== path.join(path.resolve(installation), "python-runtime")) {
    throw new Error("Unified Python must belong to this installation.");
  }
  plainDirectoryTree(root);
  const hostRoots = defaultHfssHostRoots(aedtRoot);
  const locks = path.resolve(installation, "python/simulation/locks");
  const lock = selectedLock ? path.resolve(selectedLock) : path.join(locks, "requirements-win-py311.lock");
  if (path.dirname(lock) !== locks || !/^requirements-win-py311(?:-cu(?:126|128|130))?\.lock$/.test(path.basename(lock))) {
    throw new Error("Unified dependencies must use an installed package lock.");
  }
  const boundLock = path.join(root, "requirements-win-py311.lock");
  if (!fs.existsSync(boundLock)) fs.copyFileSync(lock, boundLock, fs.constants.COPYFILE_EXCL);
  if (fileSha256(lock) !== fileSha256(boundLock)) throw new Error("Unified Python dependency lock differs from installed source.");
  const manifest = ownedMetadataPath(root, "metaclaw-hfss-profile");
  let descriptor: HfssDescriptor;
  if (ownedMetadataExists(manifest)) {
    const profile = readOwnedMetadata(manifest, 64 * 1024 * 1024);
    const format = manifest.endsWith(".yaml") ? "yaml/2" : "json/1";
    if (profile.schema !== `metaclaw.hfss-managed-python-profile/${format === "yaml/2" ? 2 : 1}`) throw new Error("Reused profile format/version differs.");
    descriptor = { schema: "metaclaw.hfss-managed-runtime-descriptor/2", profile_manifest_format: format, license_branch: "canonical_design_solve_grpc",
      profile_root: root, profile_manifest_sha256: fileSha256(manifest),
      profile_manifest_byte_count: fs.statSync(manifest).size, host_roots: hostRoots };
  } else {
    const source = path.join(installation, "python/metaclaw_hfss/runtime/managed_runtime.py");
    const script = [
      "import importlib.util,pathlib,sys",
      "source,root,roots=sys.argv[1:]",
      "sys.stdout.reconfigure(encoding='utf-8')",
      "spec=importlib.util.spec_from_file_location('metaclaw_installer_unified_profile',source)",
      "module=importlib.util.module_from_spec(spec)",
      "sys.modules[spec.name]=module",
      "spec.loader.exec_module(module)",
      `result=module.${mode === "wheel-records" ? "prepare_unified_profile_manifest" : "qualify_unified_profile"}(pathlib.Path(root),host_roots=module.yaml_loads(roots))`,
      "print(module.yaml_dumps(result.to_mapping(),sort_keys=True),end='')",
    ].join("\n");
    const env: NodeJS.ProcessEnv = { ...process.env, PYTHONDONTWRITEBYTECODE: "1" };
    for (const key of Object.keys(env)) if (/^(PYTHONHOME|PYTHONPATH|NODE_OPTIONS)$/i.test(key)) delete env[key];
    const result = spawnSync(python, ["-I", "-S", "-B", "-c", script, source, root, dumps(hostRoots)],
      { env, windowsHide: true, encoding: "utf8", timeout: 600_000, maxBuffer: 1024 * 1024 });
    if (result.error || result.status !== 0) throw new Error(`Unified Python setup failed: ${result.error?.message ?? result.stderr}`);
    descriptor = loads(result.stdout) as HfssDescriptor;
  }
  return validateHfssDescriptor(descriptor);
}
