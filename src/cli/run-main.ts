import { config as loadDotEnv } from "dotenv";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { buildProgram } from "./build-program.js";
import { captureRuntimeProviderEnvironment } from "../metaclaw/provider-environment.js";

const ENV_FILE_NAMES = [".env", ".env.local"];

function addEnvFilesForDir(paths: string[], dir: string | null | undefined): void {
  if (!dir) return;
  for (const fileName of ENV_FILE_NAMES) {
    paths.push(path.join(dir, fileName));
  }
}

function uniquePaths(paths: string[]): string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  // dotenv is loaded with override:true. Preserve the final occurrence so an
  // explicit config also found under an automatic directory keeps precedence.
  for (const p of [...paths].reverse()) {
    const resolved = path.resolve(p);
    const key = process.platform === "win32" ? resolved.toLowerCase() : resolved;
    if (seen.has(key)) continue;
    seen.add(key);
    out.push(resolved);
  }
  return out.reverse();
}

// Resolve .env path - handles both normal ESM execution and standalone pkg .exe
function resolveEnvPaths(): string[] {
  const paths: string[] = [];
  const explicitConfig = process.env.METACLAW_CONFIG_FILE || process.env.METACLAW_ENV_FILE;
  if (explicitConfig) {
    // An explicitly selected installation must not inherit optional solver or
    // provider settings from another installation's automatically found files.
    addEnvFilesForDir(paths, path.dirname(path.resolve(explicitConfig)));
    paths.push(explicitConfig); // Explicit values win over same-directory locals.
    return uniquePaths(paths);
  }
  try {
    // Normal Node.js ESM: resolve relative to dist/cli/ -> two levels up = MetaClaw root
    const dir = path.dirname(fileURLToPath(import.meta.url));
    addEnvFilesForDir(paths, path.resolve(dir, "../.."));
  } catch {
    // Standalone exe (built with pkg): .env lives next to metaclaw.exe
    addEnvFilesForDir(paths, path.dirname(process.execPath));
  }

  // Packaged launchers can still resolve import.meta.url in some runtimes,
  // so always include the executable directory as the installed-app location.
  addEnvFilesForDir(paths, path.dirname(process.execPath));

  // Also check METACLAW_INSTALL_DIR (set after `metaclaw install`)
  const installDir = process.env.METACLAW_INSTALL_DIR;
  if (installDir) {
    addEnvFilesForDir(paths, installDir);
  }
  // Check %LOCALAPPDATA%\MetaClaw\.env as final fallback
  const localAppData = process.env.LOCALAPPDATA;
  if (localAppData) {
    addEnvFilesForDir(paths, path.join(localAppData, "MetaClaw"));
  }

  return uniquePaths(paths);
}

function loadEnv(): void {
  const runtimeProviderEnvironment = captureRuntimeProviderEnvironment(process.env);
  for (const envPath of resolveEnvPaths()) {
    if (fs.existsSync(envPath)) {
      loadDotEnv({ path: envPath, override: true });
    }
  }
  Object.assign(process.env, runtimeProviderEnvironment);
}

export async function runCli(argv: string[] = process.argv): Promise<void> {
  // Load .env lazily — not at import time — so that entry points can set
  // METACLAW_INSTALL_DIR and METACLAW_CONFIG_FILE before dotenv reads them.
  loadEnv();

  // Normalize common typos: -help → --help, -version → --version
  const normalized = argv.map((arg) => {
    if (arg === "-help") return "--help";
    if (arg === "-version") return "--version";
    return arg;
  });

  const program = buildProgram();
  await program.parseAsync(normalized);
}
