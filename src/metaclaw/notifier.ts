/**
 * MetaClaw notification dispatcher.
 * Sends completion notifications via WeChat Windows desktop app.
 * Calls the self-contained python/simulation/wechat_notify.py when present,
 * otherwise falls back to the legacy in-repo Code/wechat_notify.py layout.
 */

import { spawn } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import {
  buildPythonChildEnvironment,
  resolveCondaInvocation,
  resolvePythonRuntime,
  type PythonRuntimeSelection,
} from "./python-runtime.js";

export type NotifierConfig = {
  enabled: boolean;
  projectRoot: string;
  condaEnv?: string;
  pythonCommand?: string;
  /** Already-resolved engine selection. Prefer this over resolving a second time. */
  runtimeSelection?: PythonRuntimeSelection;
  wechatContact?: string; // null = first recent contact
};

export function resolveNotifierRuntime(
  config: Pick<NotifierConfig, "condaEnv" | "pythonCommand" | "runtimeSelection">,
): PythonRuntimeSelection {
  return config.runtimeSelection ?? resolvePythonRuntime({
    condaEnv: config.condaEnv,
    pythonCommand: config.pythonCommand,
  });
}

export type NotificationResult = {
  sent: boolean;
  error?: string;
};

export function buildNotifyCommand(
  scriptPath: string,
  message: string,
  contact: string | undefined,
  condaEnv: string,
  python: string,
): { command: string; args: string[] } {
  const args = [message];
  if (contact?.trim()) args.push("--contact", contact.trim());

  if (condaEnv.trim()) {
    const conda = resolveCondaInvocation(python);
    return {
      command: conda.command,
      args: [
        ...conda.prefixArgs,
        "run",
        "-n",
        condaEnv,
        "--no-capture-output",
        python,
        "-B",
        scriptPath,
        ...args,
      ],
    };
  }
  return { command: python, args: ["-B", scriptPath, ...args] };
}

function resolveNotifyScriptPath(projectRoot: string): string | null {
  const localScript = path.join(projectRoot, "python", "simulation", "wechat_notify.py");
  if (fs.existsSync(localScript)) {
    return localScript;
  }

  const legacyScript = path.join(projectRoot, "Code", "wechat_notify.py");
  if (fs.existsSync(legacyScript)) {
    return legacyScript;
  }

  return null;
}

export async function sendWeChatNotification(
  message: string,
  config: NotifierConfig,
): Promise<NotificationResult> {
  if (!config.enabled) {
    return { sent: false };
  }

  const scriptPath = resolveNotifyScriptPath(config.projectRoot);
  if (!scriptPath) {
    return {
      sent: false,
      error:
        "WeChat notifier script not found. Checked python/simulation/wechat_notify.py and the legacy Code/wechat_notify.py layout.",
    };
  }
  const runtime = resolveNotifierRuntime(config);
  const { condaEnv, pythonCommand: python } = runtime;

  const { command, args } = buildNotifyCommand(
    scriptPath,
    message,
    config.wechatContact,
    condaEnv,
    python,
  );

  return new Promise((resolve) => {
    const child = spawn(command, args, {
      cwd: config.projectRoot,
      stdio: ["ignore", "pipe", "pipe"],
      windowsHide: true,
      shell: false,
      env: buildPythonChildEnvironment(process.env),
    });

    let stdout = "";
    let stderr = "";
    child.stdout?.on("data", (d: Buffer) => { stdout += d.toString(); });
    child.stderr?.on("data", (d: Buffer) => { stderr += d.toString(); });

    child.on("close", (code) => {
      if (code === 0) {
        resolve({ sent: true });
      } else {
        const errorText = (stderr.trim() || stdout.trim() || `exit code ${String(code)}`);
        resolve({
          sent: false,
          error: errorText,
        });
      }
    });

    child.on("error", (err) => {
      resolve({
        sent: false,
        error: `Failed to spawn notifier: ${err.message}`,
      });
    });
  });
}
