#!/usr/bin/env node

import { spawnSync } from "node:child_process";
import path from "node:path";
import { fileURLToPath } from "node:url";


const scriptDir = path.dirname(fileURLToPath(import.meta.url));
const projectRoot = path.resolve(scriptDir, "..");
const pythonExecutable =
  process.env.METACLAW_PYTHON ||
  process.env.PYTHON ||
  (process.platform === "win32" ? "python" : "python3");
const validator = path.join(projectRoot, "python", "simulation", "validation", "design_iteration_app_refresh.py");

const result = spawnSync(
  pythonExecutable,
  [validator, ...process.argv.slice(2)],
  {
    cwd: projectRoot,
    env: process.env,
    stdio: "inherit",
  },
);

if (result.error) {
  console.error(`Failed to start MetaClaw design-loop refresh validator with ${pythonExecutable}: ${result.error.message}`);
  process.exit(1);
}

if (result.signal) {
  console.error(`MetaClaw design-loop refresh validator terminated by signal ${result.signal}.`);
  process.exit(1);
}

process.exit(typeof result.status === "number" ? result.status : 1);
