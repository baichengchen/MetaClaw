/**
 * Build the deterministic, text-only Python runtime embedded in the installer.
 *
 * The selection is intentionally fail closed: only reviewed runtime roots and
 * text formats are eligible. Tests, generated evidence, exports, caches, and
 * developer-local paper records are never copied into a release.
 */
import crypto from "node:crypto";
import { sourceLiteral } from "../src/utils/source-literal.mjs";
import { dumps as dumpYaml } from "../src/utils/yaml-codec.mjs";
import fs from "node:fs";
import path from "node:path";
import { TextDecoder } from "node:util";
import { fileURLToPath } from "node:url";

import {
  AGENT_SKILL_RUNTIME_POLICY,
  PYTHON_RUNTIME_POLICY,
  REPOSITORY_CONTRACT_RUNTIME_POLICY,
} from "./python-runtime-policy.js";

const scriptPath = fileURLToPath(import.meta.url);
const defaultRoot = path.dirname(path.dirname(scriptPath));
const utf8Decoder = new TextDecoder("utf-8", { fatal: true });
const WINDOWS_USER_PATH =
  /(?:[A-Za-z]:[\\/]+|\\\\[^\\/\s"']+[\\/]+(?:[^\\/\s"']+[\\/]+)?)Users[\\/]+[^\\/\s"']+/i;
const POSIX_USER_PATH = /\/(?:(?:Users|home)\/[^/\s"']+|root(?:\/[^/\s"']+)?)/i;
const FORBIDDEN_CONTROL_BYTES = /[\u0000-\u0008\u000b\u000c\u000e-\u001f]/;

function sha256Bytes(value) {
  return crypto.createHash("sha256").update(value).digest("hex");
}

function isPathInside(root, candidate) {
  const relative = path.relative(root, candidate);
  return relative === "" || (!relative.startsWith("..") && !path.isAbsolute(relative));
}

function isTestAsset(relativePath) {
  const base = path.posix.basename(relativePath).toLowerCase();
  return base.startsWith("test_") || /_test\.[^.]+$/.test(base);
}

function assertSafeRelativePath(relativePath) {
  if (
    typeof relativePath !== "string" ||
    relativePath.length === 0 ||
    path.posix.isAbsolute(relativePath) ||
    path.win32.isAbsolute(relativePath) ||
    /^[A-Za-z]:/.test(relativePath) ||
    relativePath.includes("\\") ||
    relativePath.split("/").some((part) => part === "" || part === "." || part === "..")
  ) {
    throw new Error(`Unsafe Python runtime asset path: ${String(relativePath)}`);
  }
}

export function validatePythonTextAsset(relativePath, bytes, policy = PYTHON_RUNTIME_POLICY) {
  assertSafeRelativePath(relativePath);
  if (!Buffer.isBuffer(bytes)) {
    throw new TypeError(`Python runtime asset ${relativePath} was not read as bytes.`);
  }
  const maxFileBytes = policy.fileByteLimits?.[relativePath] ?? policy.maxFileBytes;
  if (bytes.length > maxFileBytes) {
    throw new Error(
      `Python runtime asset ${relativePath} is ${bytes.length} bytes; maximum is ${maxFileBytes}.`,
    );
  }

  const extension = path.posix.extname(relativePath).toLowerCase();
  if (!policy.allowedExtensions.includes(extension)) {
    throw new Error(`Unexpected Python runtime asset type ${extension || "<none>"}: ${relativePath}`);
  }

  let content;
  try {
    content = utf8Decoder.decode(bytes);
  } catch (error) {
    throw new Error(`Python runtime asset is not valid UTF-8 text: ${relativePath}`, {
      cause: error,
    });
  }
  if (content.includes("\ufffd") || FORBIDDEN_CONTROL_BYTES.test(content)) {
    throw new Error(`Python runtime asset appears to contain binary/control data: ${relativePath}`);
  }
  if (
    extension === ".sha256" &&
    !/^[0-9a-f]{64}(?:  [A-Za-z0-9][A-Za-z0-9_.-]{0,127})?\r?\n?$/.test(content)
  ) {
    throw new Error(`Python runtime SHA-256 sidecar is malformed: ${relativePath}`);
  }
  if (WINDOWS_USER_PATH.test(content) || POSIX_USER_PATH.test(content)) {
    throw new Error(`Python runtime asset contains a machine-local user path: ${relativePath}`);
  }
  if (/-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----/.test(content)) {
    throw new Error(`Python runtime asset appears to contain a private key: ${relativePath}`);
  }
  return content;
}

export function classifyExcluded(relativePath, policy) {
  if (policy.excludedFiles.includes(relativePath) || isTestAsset(relativePath)) {
    return true;
  }
  if (
    relativePath
      .split("/")
      .some((part) => policy.excludedDirectoryNames.includes(part))
  ) {
    return true;
  }
  if ((policy.includedFiles ?? []).includes(relativePath)) {
    return false;
  }
  if ((policy.excludedFileNames ?? []).includes(path.posix.basename(relativePath))) {
    return true;
  }
  return false;
}

function readCandidate(pythonDir, relativePath, policy) {
  assertSafeRelativePath(relativePath);
  const absolutePath = path.resolve(pythonDir, ...relativePath.split("/"));
  if (!isPathInside(path.resolve(pythonDir), absolutePath)) {
    throw new Error(`Python runtime asset escaped its source root: ${relativePath}`);
  }
  const metadata = fs.lstatSync(absolutePath);
  if (metadata.isSymbolicLink() || !metadata.isFile()) {
    throw new Error(`Python runtime asset must be a regular non-link file: ${relativePath}`);
  }
  const bytes = fs.readFileSync(absolutePath);
  return {
    content: validatePythonTextAsset(relativePath, bytes, policy),
    bytes,
  };
}

function walkRuntimeDirectory(pythonDir, relativeDirectory, policy, selected) {
  const absoluteDirectory = path.resolve(pythonDir, ...relativeDirectory.split("/"));
  if (!isPathInside(path.resolve(pythonDir), absoluteDirectory)) {
    throw new Error(`Python runtime directory escaped its source root: ${relativeDirectory}`);
  }
  const directoryMetadata = fs.lstatSync(absoluteDirectory);
  if (directoryMetadata.isSymbolicLink() || !directoryMetadata.isDirectory()) {
    throw new Error(`Python runtime component must be a regular directory: ${relativeDirectory}`);
  }

  const entries = fs.readdirSync(absoluteDirectory, { withFileTypes: true });
  entries.sort((left, right) => left.name.localeCompare(right.name, "en"));
  for (const entry of entries) {
    const relativePath = `${relativeDirectory}/${entry.name}`;
    if (classifyExcluded(relativePath, policy)) {
      continue;
    }
    if (entry.isSymbolicLink()) {
      throw new Error(`Links are forbidden in Python runtime components: ${relativePath}`);
    }
    if (entry.isDirectory()) {
      walkRuntimeDirectory(pythonDir, relativePath, policy, selected);
      continue;
    }
    if (!entry.isFile()) {
      throw new Error(`Unsupported filesystem entry in Python runtime: ${relativePath}`);
    }
    selected.push(relativePath);
  }
}

export function collectPythonRuntimeAssets(options = {}) {
  const root = path.resolve(options.root ?? defaultRoot);
  const pythonDir = path.resolve(options.pythonDir ?? path.join(root, "python"));
  const policy = options.policy ?? PYTHON_RUNTIME_POLICY;
  return collectReviewedTextAssets({
    sourceRoot: pythonDir,
    policy,
    manifestSchema: "metaclaw.embedded-python-assets.v2",
    aggregateDomain: "metaclaw-python-assets-v2\0",
    componentLabel: "Python runtime",
  });
}

/**
 * Collect the exact repository-owned agent skill required by an advertised
 * installed backend. Skill assets have a separate manifest/domain and retain
 * repository-relative paths so the installer can place them at
 * `<install>/skills/...` without weakening Python's extraction boundary.
 */
export function collectAgentSkillRuntimeAssets(options = {}) {
  const root = path.resolve(options.root ?? defaultRoot);
  const policy = options.policy ?? AGENT_SKILL_RUNTIME_POLICY;
  return collectReviewedTextAssets({
    sourceRoot: root,
    policy,
    manifestSchema: "metaclaw.embedded-agent-skill-assets.v2",
    aggregateDomain: "metaclaw-agent-skill-assets-v2\0",
    componentLabel: "agent skill runtime",
  });
}

export function collectRepositoryContractRuntimeAssets(options = {}) {
  return collectReviewedTextAssets({
    sourceRoot: path.resolve(options.root ?? defaultRoot),
    policy: options.contractPolicy ?? REPOSITORY_CONTRACT_RUNTIME_POLICY,
    manifestSchema: "metaclaw.embedded-repository-contracts.v2",
    aggregateDomain: "metaclaw-repository-contracts-v2\0",
    componentLabel: "repository contract runtime",
  });
}

export function renderRepositoryContractAssetsModule(options = {}) {
  const collected = collectRepositoryContractRuntimeAssets(options);
  return "// Auto-generated by scripts/embed-python.js; do not edit manually.\n" +
    `export const REPOSITORY_CONTRACT_MANIFEST = ${sourceLiteral(collected.manifest)} as const;\n` +
    `export const REPOSITORY_CONTRACT_ASSETS: Record<string, string> = ${sourceLiteral(collected.assets)};\n`;
}

function collectReviewedTextAssets({
  sourceRoot,
  policy,
  manifestSchema,
  aggregateDomain,
  componentLabel,
}) {
  const sourceMetadata = fs.lstatSync(sourceRoot);
  if (sourceMetadata.isSymbolicLink() || !sourceMetadata.isDirectory()) {
    throw new Error(`${componentLabel} source root must be a regular directory: ${sourceRoot}`);
  }

  const discovered = [];
  for (const rootFile of policy.rootFiles) {
    discovered.push(rootFile);
  }
  for (const component of policy.rootDirectories) {
    walkRuntimeDirectory(sourceRoot, component, policy, discovered);
  }
  discovered.sort((left, right) => left.localeCompare(right, "en"));

  if (!Array.isArray(policy.files) || policy.files.length === 0) {
    throw new Error(`${componentLabel} policy has no reviewed per-file allowlist.`);
  }
  const reviewed = [...policy.files];
  for (const relativePath of reviewed) assertSafeRelativePath(relativePath);
  const reviewedSet = new Set(reviewed);
  if (reviewedSet.size !== reviewed.length) {
    throw new Error(`${componentLabel} per-file allowlist contains duplicate paths.`);
  }
  const discoveredSet = new Set(discovered);
  const unexpected = discovered.filter((relativePath) => !reviewedSet.has(relativePath));
  const missing = reviewed.filter((relativePath) => !discoveredSet.has(relativePath));
  if (unexpected.length > 0 || missing.length > 0) {
    const details = [];
    if (unexpected.length > 0) {
      details.push(`not allowlisted: ${unexpected.join(", ")}`);
    }
    if (missing.length > 0) {
      details.push(`allowlisted but missing/excluded: ${missing.join(", ")}`);
    }
    throw new Error(`Python runtime file manifest mismatch (${details.join("; ")}).`);
  }
  const selected = reviewed.sort((left, right) => left.localeCompare(right, "en"));

  const assets = {};
  const records = [];
  for (const relativePath of selected) {
    if (Object.hasOwn(assets, relativePath)) {
      throw new Error(`Duplicate ${componentLabel} asset: ${relativePath}`);
    }
    const { bytes, content } = readCandidate(sourceRoot, relativePath, policy);
    assets[relativePath] = content;
    records.push({
      path: relativePath,
      bytes: bytes.length,
      sha256: sha256Bytes(bytes),
    });
  }
  if (records.length === 0) {
    throw new Error(`${componentLabel} policy selected no files.`);
  }

  const policySha256 = sha256Bytes(Buffer.from("metaclaw.runtime-policy/yaml/2\n" + dumpYaml(policy, { sortKeys: true }), "utf8"));
  const aggregate = crypto.createHash("sha256");
  aggregate.update(aggregateDomain, "utf8");
  for (const record of records) {
    aggregate.update(record.path, "utf8");
    aggregate.update("\0", "utf8");
    aggregate.update(record.sha256, "ascii");
    aggregate.update("\0", "utf8");
  }
  return {
    assets,
    manifest: {
      schema: manifestSchema,
      policyEncoding: "yaml-v2",
      policySha256,
      aggregateSha256: aggregate.digest("hex"),
      fileCount: records.length,
      files: records,
    },
  };
}

export function renderPythonAssetsModule(options = {}) {
  const collected = collectPythonRuntimeAssets(options);
  const agentSkills = collectAgentSkillRuntimeAssets(options);
  const entries = Object.entries(collected.assets)
    .map(([key, value]) => `  ${sourceLiteral(key)}: ${sourceLiteral(value)}`)
    .join(",\n");
  const manifest = sourceLiteral(collected.manifest);
  const skillEntries = Object.entries(agentSkills.assets)
    .map(([key, value]) => `  ${sourceLiteral(key)}: ${sourceLiteral(value)}`)
    .join(",\n");
  const skillManifest = sourceLiteral(agentSkills.manifest);
  return `// Auto-generated by scripts/embed-python.js; do not edit manually.\n` +
    `// Contains only reviewed text runtime and required agent-skill assets.\n` +
    `export const PYTHON_ASSET_MANIFEST = ${manifest} as const;\n` +
    `export const PYTHON_ASSETS: Record<string, string> = {\n${entries}\n};\n` +
    `export const AGENT_SKILL_ASSET_MANIFEST = ${skillManifest} as const;\n` +
    `export const AGENT_SKILL_ASSETS: Record<string, string> = {\n${skillEntries}\n};\n`;
}

function atomicReplaceFile(target, content) {
  fs.mkdirSync(path.dirname(target), { recursive: true });
  const nonce = `${process.pid}-${crypto.randomUUID()}`;
  const temporary = `${target}.tmp-${nonce}`;
  const backup = `${target}.bak-${nonce}`;
  fs.writeFileSync(temporary, content, { encoding: "utf8", flag: "wx" });
  let backedUp = false;
  try {
    if (fs.existsSync(target)) {
      fs.renameSync(target, backup);
      backedUp = true;
    }
    fs.renameSync(temporary, target);
    if (backedUp) {
      fs.unlinkSync(backup);
    }
  } catch (error) {
    try {
      if (fs.existsSync(temporary)) fs.unlinkSync(temporary);
      if (backedUp && !fs.existsSync(target)) fs.renameSync(backup, target);
    } catch {
      // Preserve the primary error; backup remains recoverable if rollback fails.
    }
    throw error;
  }
}

export function writePythonAssets(options = {}) {
  const root = path.resolve(options.root ?? defaultRoot);
  const outFile = path.resolve(
    options.outFile ?? path.join(root, "src", "installer", "python-assets.ts"),
  );
  const rendered = renderPythonAssetsModule({ ...options, root });
  const contracts = renderRepositoryContractAssetsModule({ ...options, root });
  atomicReplaceFile(outFile, rendered);
  atomicReplaceFile(path.join(root, "src/installer/repository-contract-assets.ts"), contracts);
  return { outFile, rendered };
}

export function verifyPythonAssetsParity(options = {}) {
  const root = path.resolve(options.root ?? defaultRoot);
  const outFile = path.resolve(
    options.outFile ?? path.join(root, "src", "installer", "python-assets.ts"),
  );
  if (!fs.existsSync(outFile) || !fs.lstatSync(outFile).isFile()) {
    throw new Error(`Embedded Python asset module is missing: ${outFile}`);
  }
  const expected = renderPythonAssetsModule({ ...options, root });
  const actual = fs.readFileSync(outFile, "utf8");
  if (actual !== expected) {
    throw new Error(
      "Embedded Python assets are stale or do not match the runtime policy; run npm run embed:python.",
    );
  }
  const contractFile = path.join(root, "src/installer/repository-contract-assets.ts");
  if (!fs.existsSync(contractFile) || fs.readFileSync(contractFile, "utf8") !== renderRepositoryContractAssetsModule({ ...options, root })) {
    throw new Error("Embedded repository contract assets are stale; run npm run embed:python.");
  }
  return { outFile, bytes: Buffer.byteLength(actual, "utf8") };
}

function runCli() {
  const args = process.argv.slice(2);
  if (args.length > 1 || (args.length === 1 && args[0] !== "--check")) {
    throw new Error("Usage: node scripts/embed-python.js [--check]");
  }
  if (args[0] === "--check") {
    const result = verifyPythonAssetsParity();
    console.log(`Verified embedded Python asset parity (${result.bytes} bytes).`);
    return;
  }
  const result = writePythonAssets();
  const collected = collectPythonRuntimeAssets();
  const agentSkills = collectAgentSkillRuntimeAssets();
  console.log(
    `Generated ${result.outFile} with ${collected.manifest.fileCount} Python files and ` +
      `${agentSkills.manifest.fileCount} required agent-skill files ` +
      `(${(Buffer.byteLength(result.rendered, "utf8") / 1024).toFixed(0)} KB).`,
  );
}

if (process.argv[1] && path.resolve(process.argv[1]) === scriptPath) {
  try {
    runCli();
  } catch (error) {
    console.error(error instanceof Error ? error.message : String(error));
    process.exitCode = 1;
  }
}
