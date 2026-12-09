/** Compile exactly the Python modules selected by the installer policy. */
import path from "node:path";
import { dumps } from "../src/utils/yaml-codec.mjs";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";

import { collectPythonRuntimeAssets } from "./embed-python.js";

const scriptPath = fileURLToPath(import.meta.url);
const root = path.dirname(path.dirname(scriptPath));
if (process.argv.length !== 2) {
  throw new Error("Usage: node scripts/verify-python-runtime.js");
}
const selected = collectPythonRuntimeAssets({ root });
const modules = selected.manifest.files
  .map((record) => record.path)
  .filter((relativePath) => relativePath.endsWith(".py"));

if (modules.length === 0) {
  throw new Error("Embedded Python runtime contains no Python modules to compile.");
}

const compiler = [
  "import pathlib, runpy, sys, tokenize",
  "codec = runpy.run_path(sys.argv[1])",
  "request = codec['loads'](sys.stdin.buffer.read(16777217))",
  "root = pathlib.Path(request['root']).resolve(strict=True)",
  "for relative in request['modules']:",
  "    target = (root / 'python' / pathlib.PurePosixPath(relative)).resolve(strict=True)",
  "    if root not in target.parents:",
  "        raise RuntimeError(f'compile target escaped repository: {relative}')",
  "    with tokenize.open(target) as handle:",
  "        source = handle.read()",
  "    compile(source, str(target), 'exec', dont_inherit=True)",
].join("\n");

const python = process.env.METACLAW_BUILD_PYTHON || "python";
const result = spawnSync(python, ["-I", "-B", "-S", "-c", compiler, path.join(root, "python/metaclaw_core/yaml_io.py")], {
  cwd: root,
  env: { ...process.env, PYTHONDONTWRITEBYTECODE: "1" },
  input: dumps({ root, modules }),
  encoding: "utf8",
  shell: false,
  timeout: 120_000,
  maxBuffer: 4 * 1024 * 1024,
});
if (result.error) {
  throw new Error(`Could not run embedded Python syntax verification: ${result.error.message}`, {
    cause: result.error,
  });
}
if (result.status !== 0) {
  const detail = (result.stderr || result.stdout || "unknown compiler error").trim();
  throw new Error(`Embedded Python syntax verification failed: ${detail}`);
}

console.log(`Compiled ${modules.length} embedded Python modules without writing bytecode.`);
